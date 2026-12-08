#![cfg(feature = "native")]

use ampweave_core::gguf::WeightType;
use ampweave_cuda::native::{
    Gpu,
    gguf::{PackedLinear, Q8Tile},
};
use anyhow::{Result, ensure};
use half::f16;

#[test]
#[ignore = "needs one Meshify-admitted CUDA device"]
fn gguf_q8_dots_and_prefill_match_the_packed_values() -> Result<()> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "one admitted UUID required"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    let (k, n) = (160, 97);
    let mut packed = Vec::new();
    let mut expected = Vec::new();
    for block in 0..(k * n / 32) {
        let scale = f16::from_f32(((block % 31) as f32 + 1.) * 0.00123);
        packed.extend(scale.to_bits().to_le_bytes());
        for lane in 0..32 {
            let code = ((71 * lane + 61 * block) % 256) as i8;
            packed.push(code as u8);
            expected.push(f16::from_f32(scale.to_f32() * code as f32).to_bits());
        }
    }
    let weight = PackedLinear::upload(&gpu, WeightType::Q8_0, k, n, &packed)?;
    let mut dense = gpu.zeros(k * n)?;
    weight.dequant(&gpu, &mut dense)?;
    assert_eq!(expected, gpu.download(&dense)?);
    let x: Vec<_> = (0..3 * k)
        .map(|i| f16::from_f32((i as f32 * 0.041).sin()).to_bits())
        .collect();
    let input = gpu.upload(&x)?;
    let mut output = gpu.zeros(3 * n)?;
    for rows in [1, 3] {
        weight.apply(&gpu, &input, &mut output, rows, &mut dense)?;
        for (row, got) in gpu.download(&output)?[..rows * n]
            .chunks_exact(n)
            .enumerate()
        {
            for (values, &actual) in expected.chunks_exact(k).zip(got) {
                let want = x[row * k..(row + 1) * k]
                    .iter()
                    .zip(values)
                    .map(|(&a, &w)| f16::from_bits(a).to_f32() * f16::from_bits(w).to_f32())
                    .sum::<f32>();
                assert!((want - actual).abs() < 0.001);
            }
        }
    }
    assert!(
        PackedLinear::upload(&gpu, WeightType::Q8_0, k, n, &packed[..packed.len() - 1]).is_err()
    );
    Ok(())
}

#[test]
#[ignore = "needs one Meshify-admitted CUDA device"]
fn gguf_q8_tensor_projection_matches_blockwise_integer_reference() -> Result<()> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "one admitted UUID required"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    // Exercise tails of both the row and column tiles, with several K blocks.
    let (rows, k, n) = (19, 160, 35);
    let groups = k / 32;
    let mut state = 0xed17f783_u32;
    let mut random = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state >> 16
    };
    let mut packed = Vec::new();
    for _ in 0..n * groups {
        packed.extend(f16::from_f32(0.0003 * (random() % 19 + 1) as f32).to_le_bytes());
        packed.extend((0..32).map(|_| random() as u8));
    }
    let input: Vec<_> = (0..rows * k)
        .map(|i| {
            let v = if i < 32 {
                0.0
            } else {
                (random() as f32 - 32_768.0) / 16_384.0
            };
            f16::from_f32(v).to_bits()
        })
        .collect();
    let w = PackedLinear::upload(&gpu, WeightType::Q8_0, k, n, &packed)?;
    let x = gpu.upload(&input)?;
    let mut out = gpu.zeros::<u16>(rows * n)?;
    let mut scratch = gpu.zeros(PackedLinear::q8_tensor_scratch_bytes(rows, k)?)?;
    w.apply_q8_tensor(&gpu, &x, &mut out, &mut scratch, rows)?;
    let actual = gpu.download(&out)?;
    for tile in [
        Q8Tile::R16C16,
        Q8Tile::R32C16,
        Q8Tile::R16C32,
        Q8Tile::R32C32,
    ] {
        w.apply_q8_tensor_tile(&gpu, &x, &mut out, &mut scratch, rows, tile)?;
        ensure!(
            actual == gpu.download(&out)?,
            "Q8 tensor output differs for {tile:?}"
        );
    }
    w.repack_q8_tensor(&gpu)?
        .apply(&gpu, &x, &mut out, &mut scratch, rows)?;
    ensure!(
        actual == gpu.download(&out)?,
        "aligned Q8 tensor output differs"
    );
    for (r, input) in input.chunks_exact(k).enumerate() {
        for (c, column) in packed.chunks_exact(groups * 34).enumerate() {
            let mut want = 0.0_f32;
            for (a, b) in input.chunks_exact(32).zip(column.chunks_exact(34)) {
                let x = a.iter().map(|&v| f16::from_bits(v).to_f32());
                let peak = x.clone().map(f32::abs).fold(0.0, f32::max);
                if peak == 0.0 {
                    continue;
                }
                let inv = 127.0 / peak;
                let sum = x
                    .zip(&b[2..])
                    .map(|(v, &q)| (v * inv).round() as i32 * i32::from(q as i8))
                    .sum::<i32>();
                let scale = f16::from_le_bytes([b[0], b[1]]).to_f32() / inv;
                want = scale.mul_add(sum as f32, want);
            }
            let want = f16::from_f32(want).to_f32();
            let got = f16::from_bits(actual[r * n + c]).to_f32();
            ensure!(
                (want - got).abs() <= 0.001 * want.abs().max(1.0),
                "incorrect Q8 tensor projection at row {r}, column {c}"
            );
        }
    }
    Ok(())
}
