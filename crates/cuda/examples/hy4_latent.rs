//! Compare HY4's native router and the BF16 layers around its latent experts.
use ampweave_core::{
    hy4::{Mlp, Text},
    model::WeightArchive,
};
use ampweave_cuda::native::{Gpu, hy4::LatentMlp};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::{Value, json};
use std::{env, fs, io, path::Path};

fn main() -> Result<()> {
    let arg = env::args_os()
        .nth(1)
        .context("expected HY4 fixed asset directory")?;
    let root = Path::new(&arg);
    let config: Value = serde_json::from_reader(fs::File::open(root.join("config.json"))?)?;
    let text: Text = serde_json::from_value(config["text_config"].clone())?;
    let layer = text
        .mlp_layer_types
        .iter()
        .position(|x| *x == Mlp::Sparse)
        .context("no HY4 sparse layer")?;
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one admitted GPU UUID"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    gpu.full_precision_reduction(true)?;
    let weights = WeightArchive::open(root)?;
    let mlp = LatentMlp::load(&gpu, &weights, &text, layer)?;
    let mut cases = Vec::new();
    for rows in [1, 2, 19, 65] {
        let host = (0..rows * text.hidden_size)
            .map(|i| {
                let sample = (i * 73 + (i / 11) * 37 + 31) % 513;
                bf16::from_f32((sample as f32 - 256.) / 256.).to_bits()
            })
            .collect::<Vec<_>>();
        let input = gpu.upload(&host)?;
        let mut workspace = mlp.workspace(&gpu, rows)?;
        let mut record = None;
        let out = mlp.forward(&gpu, &mut workspace, &input, rows, |route, dest| {
            let ids = gpu.download(route.indices)?;
            let scores = gpu.download(route.scores)?;
            let latent = gpu.download(route.input)?;
            // Identity experts isolate the fixed branch from differences in pack decoding.
            *dest = gpu.upload(&latent)?;
            record = Some((ids, scores, latent));
            Ok(())
        })?;
        let out = gpu.download(out)?;
        let repeat = mlp.forward(&gpu, &mut workspace, &input, rows, |route, dest| {
            *dest = gpu.upload(&gpu.download(route.input)?)?;
            Ok(())
        })?;
        let (ids, scores, latent) = record.context("missing expert inputs")?;
        cases.push(json!({
            "rows":rows, "selected":ids, "probabilities":scores,
            "latent":latent, "output":out, "repeat_exact":out == gpu.download(repeat)?,
        }));
    }
    serde_json::to_writer(io::stdout().lock(), &json!({"layer":layer, "cases":cases}))?;
    Ok(())
}
