//! Compare the saved HY4 vocabulary projection across decode row counts.
use ampweave_core::hy4::Checkpoint;
use ampweave_cuda::native::{Gpu, hy4::Head};
use anyhow::{Result, ensure};
use half::bf16;
use serde_json::json;
use std::{env, path::Path};

fn fixture(n: usize, seed: u32) -> Vec<u16> {
    (0..n)
        .map(|i| {
            let x = (i as u32).wrapping_mul(0xa511e9b3) ^ seed;
            let x = (x ^ (x >> 16)).wrapping_mul(0x7feb352d);
            let x = (x ^ (x >> 15)).wrapping_mul(0x846ca68b);
            bf16::from_f32(((x & 0xffff) as i32 - 32768) as f32 / 16384.).to_bits()
        })
        .collect()
}

fn winner(row: &[u16]) -> Result<usize> {
    let mut best = (0, f32::NEG_INFINITY);
    for (idx, bits) in row.iter().enumerate() {
        let x = bf16::from_bits(*bits).to_f32();
        ensure!(x.is_finite(), "nonfinite HY4 vocabulary result");
        if x > best.1 {
            best = (idx, x);
        }
    }
    Ok(best.0)
}

fn main() -> Result<()> {
    let arg = env::args_os().skip(1).collect::<Vec<_>>();
    ensure!(arg.len() == 3, "expected FIXED EXPERTS ENGRAM_MANIFEST");
    ensure!(
        !env::var("MESHIFY_JOB_ID")?.is_empty(),
        "requires Meshify admission"
    );
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one GPU UUID"
    );
    let pack = Checkpoint::open(Path::new(&arg[0]), Path::new(&arg[1]), Path::new(&arg[2]))?;
    let width = pack.text.hidden_size;
    let vocab = pack.text.vocab_size;
    let mut gpu = Gpu::open_ampweave(&uuid)?;
    gpu.full_precision_reduction(true)?;
    gpu.set_small_matmul_width(16)?;
    let head = Head::load(&gpu, &pack)?;
    let logits = |input: &[u16]| -> Result<Vec<u16>> {
        gpu.download(&head.logits(&gpu, &gpu.upload(input)?)?)
    };
    let mut cases = Vec::new();
    for rows in [2, 5, 6, 12, 16] {
        let (mut raw, mut padded, mut picks) = (0usize, 0usize, 0usize);
        for seed in [315, 4835, 41702, 900899] {
            let mut input = fixture(rows * width, seed);
            let group = logits(&input)?;
            input.resize(16 * width, 0);
            let padded_group = logits(&input)?;
            for row in 0..rows {
                let x = &input[row * width..(row + 1) * width];
                let single = logits(x)?;
                let mut padded_single = vec![0; 16 * width];
                padded_single[..width].copy_from_slice(x);
                let fixed = logits(&padded_single)?;
                let group = &group[row * vocab..(row + 1) * vocab];
                let padded_group = &padded_group[row * vocab..(row + 1) * vocab];
                raw += single.iter().zip(group).filter(|(a, b)| a != b).count();
                padded += fixed[..vocab]
                    .iter()
                    .zip(padded_group)
                    .filter(|(a, b)| a != b)
                    .count();
                picks += usize::from(winner(&single)? != winner(group)?);
            }
        }
        cases.push(json!({"rows":rows, "different_unpadded":raw,
                          "different_padded":padded, "different_unpadded_winners":picks}));
    }
    println!("{}", json!({"measured":true, "vocab":vocab, "cases":cases}));
    Ok(())
}
