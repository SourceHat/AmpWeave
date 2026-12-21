use crate::native::{
    Gpu,
    qwen_gdn::{Inputs, RewindRows, Scratch, Shape, State, Weights},
};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{env, fs::OpenOptions, io::Write};

fn run() -> Result<usize> {
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some() && uuid.starts_with("GPU-") && !uuid.contains(',')
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    let shape = Shape {
        key_heads: 16,
        value_heads: 32,
        key_dim: 128,
        value_dim: 128,
        conv_taps: 4,
    };
    const V: usize = 4096;
    const W: usize = 8192;
    const N: usize = 72;
    let f = |i: usize| ((i * 271 % 509) as f32 - 254.) / 1024.;
    let h = |i: usize| 0x2400 + ((i * 193 % 1537) as u16) | if i % 2 == 0 { 0x8000 } else { 0 };
    let conv = (0..W * 4)
        .map(|i| 0x3b00 + ((i * 31 % 247) as u16) | if i % 7 == 0 { 0x8000 } else { 0 })
        .collect::<Vec<_>>();
    let coeff = Weights::upload(
        &gpu,
        shape,
        &conv,
        &[-0.5; 32],
        &[0.1; 32],
        &[1.; 128],
        1e-6,
    )?;
    let qkv = gpu.upload(&(0..N * W).map(h).collect::<Vec<_>>())?;
    let z = gpu.upload(&(12..N * V + 12).map(h).collect::<Vec<_>>())?;
    let a = gpu.upload(&(0..N * 32).map(f).collect::<Vec<_>>())?;
    let b = gpu.upload(&(19..N * 32 + 19).map(f).collect::<Vec<_>>())?;
    let input = Inputs {
        qkv: &qkv,
        z: &z,
        a: &a,
        b: &b,
    };
    let mut scratch = Scratch::new(&gpu, shape, N)?;
    let mut out_ref = gpu.zeros::<u16>(N * V)?;
    let mut out_got = gpu.zeros::<u16>(N * V)?;
    let mut exact = 0;
    for accepted in 0..64 {
        let mut reference = State::new(&gpu, shape, 2)?;
        let mut trial = State::new(&gpu, shape, 2)?;
        let mut rows = RewindRows::new(&gpu, shape, 1, 63)?;
        scratch.forward(
            &gpu,
            &coeff,
            &mut reference,
            0,
            0..3,
            input,
            &mut out_ref,
            None,
        )?;
        scratch.forward(&gpu, &coeff, &mut trial, 0, 0..3, input, &mut out_got, None)?;
        scratch.forward(
            &gpu,
            &coeff,
            &mut reference,
            0,
            3..4 + accepted,
            input,
            &mut out_ref,
            None,
        )?;
        scratch.forward_rewind(
            &gpu,
            &coeff,
            &mut trial,
            0,
            3..68,
            input,
            &mut out_got,
            1,
            Some(&mut rows),
        )?;
        trial.copy_slot(&gpu, 1, 0)?;
        if accepted != 0 {
            rows.advance(&gpu, &mut scratch, &coeff, &mut trial, 0, accepted)?;
        }
        // Continue with four different rows after discarding the rejected suffix.
        scratch.forward(
            &gpu,
            &coeff,
            &mut reference,
            0,
            68..72,
            input,
            &mut out_ref,
            None,
        )?;
        scratch.forward(
            &gpu,
            &coeff,
            &mut trial,
            0,
            68..72,
            input,
            &mut out_got,
            None,
        )?;
        let x = gpu.download(&out_ref)?;
        let y = gpu.download(&out_got)?;
        let x = &x[68 * V..];
        let y = &y[68 * V..];
        ensure!(
            x == y && x.iter().any(|&w| w & 0x7fff != 0) && x.iter().all(|&w| w & 0x7c00 != 0x7c00),
            "rewind parity after {accepted} proposals"
        );
        exact += x.len();
    }
    Ok(exact)
}

#[test]
#[ignore = "requires one Meshify-admitted GPU"]
fn wide_copy_rejection_keeps_the_next_recurrent_rows_exact() -> Result<()> {
    let path = env::var_os("AMPWEAVE_REWIND_TEST_REPORT").context("report path")?;
    let words = run()?;
    let mut out = OpenOptions::new().create_new(true).write(true).open(path)?;
    serde_json::to_writer_pretty(
        &mut out,
        &json!({"passed":true,"counts":64,"checked_words":words}),
    )?;
    writeln!(out)?;
    Ok(())
}
