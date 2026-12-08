//! Compare HY4's original dense feed-forward weights through the native path.
use ampweave_core::{
    hy4::{Mlp, Text},
    model::WeightArchive,
};
use ampweave_cuda::native::{Gpu, hy4::DenseMlp};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::{Value, json};
use std::{env, fs, io, path::Path};

fn main() -> Result<()> {
    let arg = env::args_os().nth(1).context("expected HY4 fixed assets")?;
    let root = Path::new(&arg);
    let cfg: Value = serde_json::from_reader(fs::File::open(root.join("config.json"))?)?;
    let text: Text = serde_json::from_value(cfg["text_config"].clone())?;
    let layer = text
        .mlp_layer_types
        .iter()
        .position(|x| *x == Mlp::Dense)
        .context("no HY4 dense layer")?;
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one admitted GPU UUID"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    gpu.full_precision_reduction(true)?;
    let mlp = DenseMlp::load(&gpu, &WeightArchive::open(root)?, &text, layer)?;
    let mut work = mlp.workspace(&gpu, 65)?;
    let mut runs = Vec::new();
    // Fill all workspace rows before exercising the shorter batches.
    for rows in [65, 19, 2, 1] {
        let input = (0..rows * text.hidden_size)
            .map(|i| {
                let sample = (i * 73 + (i / 11) * 37 + 31) % 513;
                bf16::from_f32((sample as f32 - 256.) / 256.).to_bits()
            })
            .collect::<Vec<_>>();
        let input = gpu.upload(&input)?;
        let first = mlp.forward(&gpu, &mut work, &input, rows)?;
        let span = rows * text.hidden_size;
        let first = gpu
            .download(first)?
            .into_iter()
            .take(span)
            .collect::<Vec<_>>();
        let again = mlp.forward(&gpu, &mut work, &input, rows)?;
        let repeat = gpu.download(again)?;
        runs.push(json!({"rows":rows,"repeat_exact":first == repeat[..span],"output":first}));
    }
    serde_json::to_writer(io::stdout().lock(), &json!({"layer":layer, "cases":runs}))?;
    Ok(())
}
