use ampweave_core::{deepseek::AttentionLayout, model::WeightArchive};
use ampweave_cuda::native::{Gpu, deepseek::PackedIndexLayer};
use anyhow::{Context, Result};
use half::bf16;
use serde_json::json;
use std::{io, path::PathBuf};

fn sample(rows: usize, dim: usize, seed: usize) -> Vec<u16> {
    (0..rows * dim)
        .map(|i| {
            let v = (i * 37 + (i / dim) * 127 + (i / 29) * seed) % 271;
            bf16::from_f32((v as f32 - 135.) / 128.).to_bits()
        })
        .collect()
}

fn main() -> Result<()> {
    let root = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .context("missing DeepSeek model directory")?,
    );
    let weights = WeightArchive::open(&root)?;
    let config = AttentionLayout::open(&root)?;
    let gpu = Gpu::open_ampweave(&std::env::var("CUDA_VISIBLE_DEVICES")?)?;
    gpu.full_precision_reduction(true)?;
    let mut results = Vec::new();
    for plan in config.layers.iter().filter(|p| p.selects_rows()) {
        let layer = PackedIndexLayer::load(&gpu, &weights, &config, plan.layer)?;
        let mut work = layer.scratch(&gpu, 19)?;
        for n in [1, 2, 19] {
            let normalized = gpu.upload(&sample(n, config.query_rank, 19))?;
            let hidden = gpu.upload(&sample(n, config.hidden, 43))?;
            let (queries, folded) = layer.project_queries(&gpu, &mut work, &normalized, &hidden)?;
            let key = if layer.owners().writes_kv() {
                let latent = gpu.upload(&sample(n, config.head_dim, 17))?;
                Some(gpu.download(&layer.project_keys(&gpu, &mut work, &latent)?)?)
            } else {
                None
            };
            results.push(json!({
                "layer": plan.layer, "rows": n, "query": gpu.download(&queries)?,
                "reduction": gpu.download(&folded)?, "key": key,
            }));
        }
    }
    serde_json::to_writer(io::stdout().lock(), &results)?;
    Ok(())
}
