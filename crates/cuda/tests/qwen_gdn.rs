#![cfg(feature = "native")]

use ampweave_cuda::native::{
    Gpu,
    qwen_gdn::{Inputs, RewindRows, Scratch, Shape, State, Weights},
};
use anyhow::{Result, ensure};
use half::{bf16, f16};

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[test]
#[ignore = "needs one Meshify-admitted CUDA device"]
fn matches_gated_delta_reference_and_restores_state() -> Result<()> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "one admitted UUID required"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    let (rows, kh, vh, dk, dv, taps) = (5, 2, 6, 128, 64, 4);
    let shape = Shape {
        key_heads: kh,
        value_heads: vh,
        key_dim: dk,
        value_dim: dv,
        conv_taps: taps,
    };
    let qk = 2 * kh * dk;
    let v = vh * dv;
    let width = qk + v;
    let qkv: Vec<_> = (0..rows * width)
        .map(|i| f16::from_f32((i as f32 * 0.317).sin()).to_bits())
        .collect();
    let z: Vec<_> = (0..rows * v)
        .map(|i| f16::from_f32((i as f32 * 0.142).cos()).to_bits())
        .collect();
    let conv: Vec<_> = (0..width * taps)
        .map(|i| bf16::from_f32((i as f32 * 0.281).cos() * 0.6).to_bits())
        .collect();
    let log: Vec<_> = (0..vh).map(|i| i as f32 * 0.1 - 0.25).collect();
    let dt: Vec<_> = (0..vh).map(|i| i as f32 * 0.2 - 0.8).collect();
    let a: Vec<_> = (0..rows * vh).map(|i| (i as f32 * 0.321).sin()).collect();
    let b: Vec<_> = (0..rows * vh).map(|i| (i as f32 * 0.576).cos()).collect();
    let norm: Vec<_> = (0..dv).map(|i| i as f32 * 0.01 + 0.75).collect();
    let eps = 1e-6;

    let (xg, zg, ag, bg) = (
        gpu.upload(&qkv)?,
        gpu.upload(&z)?,
        gpu.upload(&a)?,
        gpu.upload(&b)?,
    );
    let inputs = || Inputs {
        qkv: &xg,
        z: &zg,
        a: &ag,
        b: &bg,
    };
    let coefficients = Weights::upload(&gpu, shape, &conv, &log, &dt, &norm, eps)?;
    let mut state = State::new(&gpu, shape, 6)?;
    let mut scratch = Scratch::new(&gpu, shape, rows)?;
    let mut result = gpu.zeros(rows * v)?;
    scratch.forward(
        &gpu,
        &coefficients,
        &mut state,
        0,
        0..rows,
        inputs(),
        &mut result,
        None,
    )?;
    let full = gpu.download(&result)?;
    scratch.forward(
        &gpu,
        &coefficients,
        &mut state,
        1,
        0..2,
        inputs(),
        &mut result,
        None,
    )?;
    state.copy_slot(&gpu, 1, 2)?;
    scratch.forward(
        &gpu,
        &coefficients,
        &mut state,
        1,
        2..rows,
        inputs(),
        &mut result,
        None,
    )?;
    assert_eq!(full, gpu.download(&result)?);
    scratch.forward(
        &gpu,
        &coefficients,
        &mut state,
        2,
        2..rows,
        inputs(),
        &mut result,
        None,
    )?;
    assert_eq!(full, gpu.download(&result)?);
    state.reset(&gpu, 2)?;
    scratch.forward(
        &gpu,
        &coefficients,
        &mut state,
        2,
        0..rows,
        inputs(),
        &mut result,
        None,
    )?;
    assert_eq!(full, gpu.download(&result)?);

    state.reset(&gpu, 2)?;
    for (span, checkpoint) in [(0..1, None), (1..rows, Some(3))] {
        scratch.forward(
            &gpu,
            &coefficients,
            &mut state,
            2,
            span,
            inputs(),
            &mut result,
            checkpoint,
        )?;
    }
    assert_eq!(full, gpu.download(&result)?);
    for (checkpoint, next) in (3..6).zip(2..rows) {
        state.copy_slot(&gpu, checkpoint, 2)?;
        scratch.forward(
            &gpu,
            &coefficients,
            &mut state,
            2,
            next..rows,
            inputs(),
            &mut result,
            None,
        )?;
        assert_eq!(full, gpu.download(&result)?);
    }

    // Capture two mixed verification spans, then rewind every partial
    // acceptance on each slot before comparing the next forward.
    let mut rewind = RewindRows::new(&gpu, shape, 3, 2)?;
    for (slot, start, checkpoint) in [(2, 1, 3), (1, 2, 4)] {
        state.reset(&gpu, slot)?;
        scratch.forward(
            &gpu,
            &coefficients,
            &mut state,
            slot,
            0..start,
            inputs(),
            &mut result,
            None,
        )?;
        scratch.forward_rewind(
            &gpu,
            &coefficients,
            &mut state,
            slot,
            start..rows,
            inputs(),
            &mut result,
            checkpoint,
            Some(&mut rewind),
        )?;
        assert_eq!(full, gpu.download(&result)?);
    }
    for (slot, start, checkpoint) in [(2, 1, 3), (1, 2, 4)] {
        for accepted in 0..rows - start - 1 {
            state.copy_slot(&gpu, checkpoint, slot)?;
            if accepted > 0 {
                rewind.advance(
                    &gpu,
                    &mut scratch,
                    &coefficients,
                    &mut state,
                    slot,
                    accepted,
                )?;
            }
            scratch.forward(
                &gpu,
                &coefficients,
                &mut state,
                slot,
                start + 1 + accepted..rows,
                inputs(),
                &mut result,
                None,
            )?;
            assert_eq!(full, gpu.download(&result)?);
        }
    }
    assert!(
        rewind
            .advance(&gpu, &mut scratch, &coefficients, &mut state, 1, 2)
            .is_err()
    );

    for invalid in [1, 4, usize::MAX] {
        assert!(
            scratch
                .forward(
                    &gpu,
                    &coefficients,
                    &mut state,
                    2,
                    1..rows,
                    inputs(),
                    &mut result,
                    Some(invalid)
                )
                .is_err()
        );
    }

    // Sequential CPU reference with an independent convolution and state layout.
    let mut memory = vec![0.0f32; vh * dk * dv];
    let mut expected = Vec::new();
    let mut expected_sigmoid = Vec::new();
    for row in 0..rows {
        let cooked = (0..width)
            .map(|col| {
                let dot = (0..taps)
                    .filter_map(|tap| {
                        let src_row = (row + tap + 1).checked_sub(taps)?;
                        let input_half = f16::from_bits(qkv[src_row * width + col]).to_f32();
                        Some(
                            bf16::from_f32(input_half).to_f32()
                                * bf16::from_bits(conv[col * taps + tap]).to_f32(),
                        )
                    })
                    .sum::<f32>();
                bf16::from_f32(silu(dot)).to_f32()
            })
            .collect::<Vec<_>>();
        for head in 0..vh {
            let q_head = head / (vh / kh);
            let normalized = |i: usize, scale: f32| {
                let vec = &cooked[i * dk..(i + 1) * dk];
                let den = (vec.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
                vec.iter().map(|x| x * scale / den).collect::<Vec<_>>()
            };
            let q = normalized(q_head, 1.0 / (dk as f32).sqrt());
            let k = normalized(kh + q_head, 1.0);
            let gate = row * vh + head;
            let decay = (-log[head].exp() * (a[gate] + dt[head]).exp().ln_1p()).exp();
            let beta = bf16::from_f32(1.0 / (1.0 + (-b[gate]).exp())).to_f32();
            let m = &mut memory[head * dk * dv..(head + 1) * dk * dv];
            let mut y = vec![0.0f32; dv];
            for (j, out) in y.iter_mut().enumerate() {
                let mut known = 0.0;
                for i in 0..dk {
                    let s = &mut m[i * dv + j];
                    *s *= decay;
                    known += *s * k[i];
                }
                let delta = (cooked[qk + head * dv + j] - known) * beta;
                for i in 0..dk {
                    let s = &mut m[i * dv + j];
                    *s += k[i] * delta;
                    *out += *s * q[i];
                }
                *out = bf16::from_f32(*out).to_f32();
            }
            let den = (y.iter().map(|x| x * x).sum::<f32>() / dv as f32 + eps).sqrt();
            for j in 0..dv {
                let z = f16::from_bits(z[row * v + head * dv + j]).to_f32();
                let silu_gate = silu(z);
                expected.push(y[j] * norm[j] * silu_gate / den);
                expected_sigmoid.push(y[j] * norm[j] / (den * (1.0 + (-z).exp())));
            }
        }
    }
    let worst = full
        .iter()
        .zip(expected)
        .map(|(x, want)| (f16::from_bits(*x).to_f32() - want).abs())
        .fold(0.0, f32::max);
    assert!(worst < 0.008, "gated delta max error {worst}");
    state.reset(&gpu, 0)?;
    scratch.forward(
        &gpu,
        &coefficients.with_sigmoid_output(),
        &mut state,
        0,
        0..rows,
        inputs(),
        &mut result,
        None,
    )?;
    let worst = gpu
        .download(&result)?
        .iter()
        .zip(expected_sigmoid)
        .map(|(x, want)| (f16::from_bits(*x).to_f32() - want).abs())
        .fold(0.0, f32::max);
    assert!(worst < 0.008, "sigmoid gated delta max error {worst}");
    Ok(())
}
