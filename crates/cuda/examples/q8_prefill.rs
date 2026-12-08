//! Numeric operator timing for the two 256-wide paged Q8 prefill implementations.

use ampweave_cuda::native::{
    Gpu,
    inkling_q8::{AttentionScratch, PageTable, Q8},
};
use anyhow::{Result, ensure};
use half::bf16;
use std::time::Instant;

fn main() -> Result<()> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "one admitted UUID required"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    let (d, qh, kh, rows) = (256, 24usize, 4, 2048);
    let (qw, kw) = (qh * d, kh * d);
    let fixture = |n, seed| {
        (0..n)
            .map(|i: usize| {
                let v = (i as u32).wrapping_mul(29943829).wrapping_add(seed);
                bf16::from_f32(((v >> 16) as f32 / 32768.0 - 1.0) * 1.5).to_bits()
            })
            .collect::<Vec<_>>()
    };
    let q = gpu.upload(&fixture(rows * qw, 4976))?;
    let k = gpu.upload(&fixture(rows * kw, 1459))?;
    let v = gpu.upload(&fixture(rows * kw, 7412))?;
    let mut output = gpu.zeros(rows * qw)?;
    let fixed = 6 * rows * qw + 8 * (rows * qh).next_multiple_of(32);
    let mut tile = gpu.zeros((fixed + 4 * 8192 * kw) / 2)?;
    let mut scratch = AttentionScratch::with_head_dim(&gpu, qh, kh, d, rows)?;
    for base in [16_384, 65_536] {
        let capacity = base + rows;
        let mapping: Vec<_> = (0..u32::try_from(capacity / 256)?).rev().collect();
        let pages = PageTable::new(&gpu, &mapping, capacity)?;
        let mut cache = Q8::with_head_dim(&gpu, kh, d, capacity)?;
        for offset in (0..base).step_by(rows) {
            scratch.append_paged(&gpu, &mut cache, &k, &v, 0..rows, offset, &pages)?;
        }
        let mut run = |flash| -> Result<f64> {
            gpu.synchronize()?;
            let start = Instant::now();
            if flash {
                ensure!(
                    scratch.try_flash_prefill(
                        &gpu,
                        &mut cache,
                        &q,
                        &k,
                        &v,
                        &mut output,
                        0..rows,
                        base,
                        qh,
                        &pages,
                        &mut tile
                    )?,
                    "flash prefill did not run"
                );
            } else {
                scratch.forward_paged(
                    &gpu,
                    &mut cache,
                    &q,
                    &k,
                    &v,
                    &mut output,
                    0..rows,
                    base,
                    qh,
                    &pages,
                )?;
            }
            gpu.synchronize()?;
            Ok(start.elapsed().as_secs_f64() * 1000.)
        };
        run(false)?;
        run(true)?;
        for flash in [false, true, false] {
            let mut ms = (0..6).map(|_| run(flash)).collect::<Result<Vec<_>>>()?;
            ms.sort_by(f64::total_cmp);
            let median = (ms[2] + ms[3]) / 2.;
            println!(
                "{{\"prefix_tokens\":{base},\"query_rows\":{rows},\"flash\":{flash},\"median_ms\":{median},\"samples_ms\":{ms:?}}}"
            );
        }
    }
    Ok(())
}
