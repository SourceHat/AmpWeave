//! Paired numeric checks against reference vision and text conditioning.
use ampweave_core::{
    minimax_h3::{Prompt, VisionInput},
    model::WeightArchive,
};
use ampweave_cuda::native::{Gpu, minimax_h3::Conditioner, qwen3vl::VisionEncoder};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::json;
use std::{collections::BTreeMap, env, io, path::Path, time::Instant};

#[derive(Deserialize)]
struct Input {
    tokens: Vec<i32>,
    positions: Vec<[i32; 3]>,
    vision_rows: Vec<i32>,
    references: Vec<Reference>,
}

#[derive(Deserialize)]
struct Reference {
    grid: [usize; 3],
    patches: Vec<f32>,
}

fn vision_trace(gpu: &Gpu, weights: &WeightArchive) -> Result<()> {
    let vision = VisionEncoder::load_minimax_h3(gpu, weights)?;
    let cases: Vec<Reference> = serde_json::from_reader(io::BufReader::new(io::stdin().lock()))?;
    let mut reports = Vec::new();
    for case in cases {
        let patches = gpu.upload(&case.patches)?;
        let rows = case.patches.len() / vision.layout().patch_width();
        ensure!(rows > 0, "empty vision case");
        let probes = [0, rows / 3, rows / 2, rows - 1];
        let mut trace = BTreeMap::new();
        let output = vision.encode_minimax_h3_observed(
            gpu,
            &patches,
            &[case.grid],
            |layer, name, values, width| {
                if name == "block" && !matches!(layer, Some(0 | 8 | 16 | 24 | 26)) {
                    return Ok(());
                }
                let plane = gpu.download(values)?;
                let sampled = probes
                    .iter()
                    .flat_map(|&i| plane[i * width..(i + 1) * width].iter().copied())
                    .collect::<Vec<_>>();
                let label = if name == "block" {
                    format!("block{}", layer.context("missing layer")?)
                } else {
                    name.to_owned()
                };
                trace.insert(label, sampled);
                Ok(())
            },
        )?;
        reports.push(json!({
            "trace": trace,
            "vision": std::iter::once(output.embeddings).chain(output.deepstack)
                .map(|plane| gpu.download(&plane)).collect::<Result<Vec<_>>>()?,
        }));
    }
    serde_json::to_writer(io::stdout().lock(), &reports)?;
    Ok(())
}

fn main() -> Result<()> {
    let model = env::args_os().nth(1).context("expected H3 checkpoint")?;
    let model = Path::new(&model);
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some()
            && device.starts_with("GPU-")
            && !device.contains(','),
        "expected one managed GPU"
    );
    let gpu = Gpu::open_ampweave(&device)?;
    gpu.full_precision_reduction(true)?;
    let weights = WeightArchive::open_shard(
        model.parent().context("missing checkpoint directory")?,
        model
            .file_name()
            .and_then(|name| name.to_str())
            .context("invalid checkpoint filename")?,
    )?;
    if env::args_os().nth(2).is_some_and(|a| a == "--vision-trace") {
        return vision_trace(&gpu, &weights);
    }
    let available = gpu.memory()?.0;
    let t = Instant::now();
    let encoder = Conditioner::load(&gpu, &weights)?;
    gpu.synchronize()?;
    let load_s = t.elapsed().as_secs_f64();
    let resident_bytes = available.saturating_sub(gpu.memory()?.0);
    let inputs: Vec<Input> = serde_json::from_reader(io::BufReader::new(io::stdin().lock()))?;
    let mut cases = Vec::new();
    for input in inputs {
        let prompt = Prompt {
            tokens: input.tokens,
            positions: input.positions,
            vision_rows: input.vision_rows,
            tags: Vec::new(),
        };
        let references = input
            .references
            .into_iter()
            .map(|r| VisionInput {
                grid: r.grid,
                patches: r.patches,
            })
            .collect::<Vec<_>>();
        let run = || -> Result<_> {
            let mut images = Vec::new();
            let out = encoder.encode_observed(&gpu, &prompt, &references, |vision| {
                images.push(gpu.download(&vision.embeddings)?);
                for feature in &vision.deepstack {
                    images.push(gpu.download(feature)?);
                }
                Ok(())
            })?;
            Ok((gpu.download(&out)?, images))
        };
        let t = Instant::now();
        let (words, images) = run()?;
        let seconds = t.elapsed().as_secs_f64();
        let repeat = run()?;
        cases.push(json!({
            "repeat_exact": words == repeat.0 && images == repeat.1,
            "words": words, "images": images, "elapsed_s": seconds,
        }));
    }
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({
            "load_s": load_s, "resident_bytes": resident_bytes, "cases": cases,
        }),
    )?;
    Ok(())
}
