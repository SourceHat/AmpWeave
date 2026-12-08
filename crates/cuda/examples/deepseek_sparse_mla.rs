use ampweave_core::deepseek::{AttentionLayout, Fp8MlaPages, Rotary};
use ampweave_cuda::native::{
    Gpu,
    deepseek::{CacheWrite, LatentPages, SparseKey},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::json;
use std::{io, path::PathBuf};

const WIDTH: usize = Fp8MlaPages::HEAD;
const WINDOW: usize = 128;
const SHARED: usize = 512;

fn samples(n: usize, salt: usize) -> Vec<u16> {
    let mut state = salt as u64;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = (state >> 48) as i32 - 32768;
            bf16::from_f32(bits as f32 / 16384.).to_bits()
        })
        .collect()
}

fn floats(x: &[u16]) -> Vec<f64> {
    x.iter()
        .map(|&w| f64::from(bf16::from_bits(w).to_f32()))
        .collect()
}

fn populate(
    g: &Gpu,
    rotary: &Rotary,
    count: usize,
    page: usize,
    pooled: bool,
) -> Result<LatentPages> {
    let mut cache = LatentPages::new(
        g,
        Fp8MlaPages::new(count.div_ceil(page), page)?,
        rotary,
        pooled,
    )?;
    let x = samples(count * WIDTH, 112 + usize::from(pooled));
    let positions = (0..count)
        .map(|slot| {
            Some(CacheWrite {
                slot,
                position: if pooled {
                    rotary.context() - 2 * (count - slot)
                } else {
                    slot
                },
            })
        })
        .collect::<Vec<_>>();
    cache.insert(g, &g.upload(&x)?, &positions)?;
    Ok(cache)
}

fn main() -> Result<()> {
    let root = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .context("missing DeepSeek model directory")?,
    );
    let gpu = Gpu::open_ampweave(&std::env::var("CUDA_VISIBLE_DEVICES")?)?;
    gpu.full_precision_reduction(true)?;
    let rotary = Rotary::open(&root)?;
    let config = AttentionLayout::open(&root)?;
    ensure!(
        config.window >= WINDOW && config.index_top >= SHARED,
        "checkpoint has smaller attention limits"
    );
    let window = populate(&gpu, &rotary, WINDOW, 64, false)?;
    let compressed = populate(&gpu, &rotary, SHARED, 32, true)?;
    let window_ref =
        floats(&gpu.download(&window.gather(&gpu, &(0..WINDOW).collect::<Vec<_>>())?)?);
    let compressed_ref =
        floats(&gpu.download(&compressed.gather(&gpu, &(0..SHARED).collect::<Vec<_>>())?)?);
    let scale = (WIDTH as f32).sqrt().recip();
    let mut results = Vec::new();
    for (rows, heads, sizes) in [
        (1, config.query_heads / 4, &[WINDOW + SHARED][..]),
        (
            4,
            config.query_heads / 4,
            &[0, 1, 8, WINDOW + SHARED - 1][..],
        ),
        (33, 4, &[24, 65, 131, 175][..]),
        (2, 8, &[1, 128][..]),
    ] {
        let window_only = rows == 2;
        let plan = (0..rows)
            .map(|r| {
                let n = sizes[r % sizes.len()];
                (0..n)
                    .map(|i| {
                        if !window_only && (i + r) % 5 != 0 {
                            SparseKey::Compressed((i * 197 + 31 * r) % SHARED)
                        } else {
                            SparseKey::Window((i * 43 + r * 15) % WINDOW)
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let selection = plan.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let x = samples(rows * heads * WIDTH, 412 + rows);
        let qs = floats(&x);
        let x = gpu.upload(&x)?;
        let sinks = (0..heads)
            .map(|h| match h % 4 {
                0 => -90.,
                1 => 4.,
                2 => 25.,
                _ => (h as f32 - 8.) / 3.,
            })
            .collect::<Vec<_>>();
        let sink_dev = gpu.upload(&sinks)?;
        let long = (!window_only).then_some(&compressed);
        let forward = || window.attend(&gpu, long, &x, &selection, &sink_dev, scale);
        let raw = gpu.download(&forward()?)?;
        ensure!(
            gpu.download(&forward()?)? == raw,
            "sparse MLA repeated call differs"
        );
        let mut sum_error = 0.;
        let mut sum_ref = 0.;
        let mut max = 0_f64;
        for (r, keys) in selection.iter().enumerate() {
            let kv = keys
                .iter()
                .map(|key| {
                    let (source, k) = match *key {
                        SparseKey::Window(k) => (&window_ref, k),
                        SparseKey::Compressed(k) => (&compressed_ref, k),
                    };
                    &source[k * WIDTH..(k + 1) * WIDTH]
                })
                .collect::<Vec<_>>();
            for (h, &sink) in sinks.iter().enumerate() {
                let at = (r * heads + h) * WIDTH;
                let q = &qs[at..at + WIDTH];
                let mut logits = kv
                    .iter()
                    .map(|row| {
                        q.iter().zip(*row).map(|(a, b)| a * b).sum::<f64>() * f64::from(scale)
                    })
                    .collect::<Vec<_>>();
                let top = logits.iter().copied().fold(f64::from(sink), f64::max);
                for l in &mut logits {
                    *l = (*l - top).exp();
                }
                let denom = (f64::from(sink) - top).exp() + logits.iter().sum::<f64>();
                let mut expect = [0.; WIDTH];
                for (v, p) in kv.iter().zip(logits) {
                    for (o, y) in expect.iter_mut().zip(*v) {
                        *o += p * y;
                    }
                }
                for (&y, z) in raw[at..at + WIDTH].iter().zip(expect) {
                    let z = z / denom;
                    let diff = f64::from(bf16::from_bits(y).to_f32()) - z;
                    ensure!(diff.is_finite(), "nonfinite DeepSeek attention output");
                    sum_error += diff * diff;
                    sum_ref += z * z;
                    max = max.max(diff.abs());
                }
                if kv.is_empty() {
                    ensure!(
                        raw[at..at + WIDTH].iter().all(|x| x & 0x7fff == 0),
                        "masked row is nonzero"
                    );
                }
            }
        }
        let rel = (sum_error / sum_ref.max(1e-30)).sqrt();
        results.push(json!({
            "rows": rows, "heads": heads, "selected_max": sizes.iter().max(),
            "output_values": raw.len(), "repeat_exact": true, "window_only": window_only,
            "rel_rms": rel, "max_abs": max, "passed": rel < 0.005,
        }));
    }
    let q = gpu.upload(&samples(WIDTH, 33))?;
    let sink = gpu.upload(&[0.0])?;
    let bad = &[SparseKey::Compressed(0)][..];
    ensure!(
        window.attend(&gpu, None, &q, &[bad], &sink, scale).is_err(),
        "accepted missing pool"
    );
    let passed = results.iter().all(|x| x["passed"] == true);
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({"passed":passed, "cases":results}),
    )?;
    ensure!(passed, "DeepSeek sparse MLA exceeded error tolerance");
    Ok(())
}
