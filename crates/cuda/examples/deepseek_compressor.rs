use ampweave_core::{
    deepseek::{AttentionLayout, Compression},
    model::WeightArchive,
};
use ampweave_cuda::native::{Gpu, deepseek::Compressor};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{io, ops::Range, path::PathBuf};

const W: usize = 512;
const N: usize = 13;

fn main() -> Result<()> {
    let root = PathBuf::from(std::env::args_os().nth(1).context("DeepSeek model dir")?);
    let layout = AttentionLayout::open(&root)?;
    let weights = WeightArchive::open(&root)?;
    let gpu = Gpu::open_ampweave(&std::env::var("CUDA_VISIBLE_DEVICES")?)?;
    let kv = (0..N * W)
        .map(|i| ((i * 137 % 1601) as f32 - 800.) / 64.)
        .collect::<Vec<_>>();
    let gate = (0..N * W)
        .map(|i| ((i * 281 % 2347) as f32 - 1173.) / 64.)
        .collect::<Vec<_>>();
    let mut checks = Vec::new();
    for owner in layout.layers.iter().filter(|l| l.writes_kv()) {
        let compressor = Compressor::load(&gpu, &weights, &layout, owner.layer)?;
        let mode = compressor.compression();
        let run = |chunks: &[Range<usize>]| -> Result<Vec<u16>> {
            let start = chunks.first().context("empty compression fixture")?.start;
            let mut cursor = compressor.cursor(&gpu, start)?;
            let mut out = Vec::new();
            for chunk in chunks {
                let start = chunk.start * W;
                let end = chunk.end * W;
                let k = gpu.upload(&kv[start..end])?;
                let g = if mode == Compression::GatedPair {
                    Some(gpu.upload(&gate[start..end])?)
                } else {
                    None
                };
                let mut y = gpu.zeros(chunk.len() * W)?;
                let emitted = compressor.append(&gpu, &mut cursor, &k, g.as_ref(), &mut y)?;
                let expected = chunk.start / mode.stride()..chunk.end / mode.stride();
                ensure!(
                    emitted.rows == expected,
                    "misaddressed DeepSeek compressor output"
                );
                out.extend_from_slice(&gpu.download(&y)?[..expected.len() * W]);
            }
            Ok(out)
        };
        let full = run(std::slice::from_ref(&(0..N)))?;
        for cut in 1..N {
            ensure!(
                run(&[0..cut, cut..N])? == full,
                "DeepSeek chunk split changed output"
            );
        }
        let singles = (0..N).map(|i| i..i + 1).collect::<Vec<_>>();
        ensure!(
            run(&singles)? == full,
            "DeepSeek one-token append changed output"
        );
        ensure!(
            run(std::slice::from_ref(&(4..N)))? == full[4 / mode.stride() * W..],
            "DeepSeek aligned resume changed output"
        );
        checks.push(
            json!({"layer": owner.layer, "ratio": mode.stride(), "split_checks": N - 1,
            "one_at_a_time_exact": true, "aligned_resume_exact": true, "bf16": full}),
        );
    }
    serde_json::to_writer(io::stdout().lock(), &checks)?;
    Ok(())
}
