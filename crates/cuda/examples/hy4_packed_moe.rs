//! Verify a resident HY4 layer using its unmodified routed expert payload.
use ampweave_core::{
    hy4::{Checkpoint, Mlp},
    sha256,
};
use ampweave_cuda::native::{
    Gpu,
    hy4::{Experts, LatentMlp},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::json;
use std::{collections::BTreeMap, env, io, path::Path, time::Instant};

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    ensure!(args.len() == 3, "expected FIXED EXPERTS ENGRAM_MANIFEST");
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one admitted GPU UUID"
    );
    let g = Gpu::open_ampweave(&uuid)?;
    g.full_precision_reduction(true)?;
    let started = Instant::now();
    let checkpoint = Checkpoint::open(
        Path::new(&args[0]),
        Path::new(&args[1]),
        Path::new(&args[2]),
    )?;
    let text = &checkpoint.text;
    let layer = text
        .mlp_layer_types
        .iter()
        .position(|&x| x == Mlp::Sparse)
        .context("missing sparse layer")?;
    let pack = &checkpoint.experts.layers[&layer];
    let rates = pack
        .groups
        .iter()
        .flat_map(|group| group.sizes.iter().map(|p| p[0].tile_words / 16))
        .collect::<Vec<_>>();
    let mlp = LatentMlp::load(&g, &checkpoint.weights, text, layer)?;
    let experts = Experts::load(&g, &checkpoint, layer)?;
    g.synchronize()?;
    let load_s = started.elapsed().as_secs_f64();
    let mut cases = Vec::new();
    for rows in [1, 2, 4, 19, 65] {
        // Match the fixed-weight screen; keep all vectors in the comparison pipe.
        let host = (0..rows * text.hidden_size)
            .map(|i| {
                let sample = (i * 73 + (i / 11) * 37 + 31) % 513;
                bf16::from_f32((sample as f32 - 256.) / 256.).to_bits()
            })
            .collect::<Vec<_>>();
        let input = g.upload(&host)?;
        let mut ffn = mlp.workspace(&g, rows)?;
        let mut scratch = experts.workspace(&g, rows)?;
        let mut record = None;
        let output = mlp.forward(&g, &mut ffn, &input, rows, |route, dest| {
            let ids = g.download(route.indices)?;
            let probs = g.download(route.scores)?;
            experts.forward(&g, &mut scratch, route, dest)?;
            record = Some((ids, probs, g.download(dest)?));
            Ok(())
        })?;
        let first = g.download(output)?;
        let output = mlp.forward(&g, &mut ffn, &input, rows, |route, dest| {
            experts.forward(&g, &mut scratch, route, dest)
        })?;
        let repeat_exact = first == g.download(output)?;
        let mut sample_ms = Vec::new();
        for _ in 0..6 {
            let sample = g.elapsed_ms(|| {
                mlp.forward(&g, &mut ffn, &input, rows, |route, dest| {
                    experts.forward(&g, &mut scratch, route, dest)
                })?;
                Ok(())
            })?;
            sample_ms.push(sample);
        }
        let (ids, weights, combined) = record.context("missing HY4 expert output")?;
        let mut bit_counts = BTreeMap::new();
        for &id in &ids {
            let rate = rates.get(id as usize).context("unexpected HY4 expert ID")?;
            *bit_counts.entry(rate).or_insert(0) += 1;
        }
        let digest = sha256(
            &first
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        cases.push(json!({
            "rows":rows,"ids":ids,"weights":weights,"combined":combined,"output":first,
            "repeat_exact":repeat_exact,"sample_ms":sample_ms,"bit_counts":bit_counts,
            "digest":digest,
        }));
    }
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({
            "variant": checkpoint.experts.variant, "layer": layer, "load_s":load_s,
            "expert_payload_bytes":pack.bytes, "cases":cases,
        }),
    )?;
    Ok(())
}
