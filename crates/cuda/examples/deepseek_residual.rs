use ampweave_core::{deepseek::ResidualLayout, model::WeightArchive};
use ampweave_cuda::native::{
    Gpu,
    deepseek::{ResidualBatch, ResidualMixer, ResidualNorm, ResidualSite, ResidualWorkspace},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::{env, io, path::Path};

fn sample(i: usize, seed: usize) -> f32 {
    ((i * 53 + i / 41 * 13 + seed * 37) % 257) as f32 / 128. - 1.
}

fn main() -> Result<()> {
    let (model, rows) = {
        let args = env::args().skip(1).collect::<Vec<_>>();
        ensure!(args.len() == 2, "expected MODEL ROWS");
        (args[0].clone(), args[1].parse::<usize>()?)
    };
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        device.starts_with("GPU-") && !device.contains(','),
        "expected one managed GPU"
    );
    let model = Path::new(&model);
    let layout = ResidualLayout::open(model)?;
    let h = layout.hidden();
    let weights = WeightArchive::open(model)?;
    let gpu = Gpu::open_ampweave(&device)?;
    let mut work = ResidualWorkspace::new(&gpu, layout, rows)?;
    let initial = (0..rows * layout.stream_width())
        .map(|i| bf16::from_f32(sample(i, 19)).to_bits())
        .collect::<Vec<_>>();
    let mut data = ResidualBatch::new(layout, rows, gpu.upload(&initial)?, None)?;
    let mut trace = Vec::new();
    for (step, site) in [
        ResidualSite::Attention(0),
        ResidualSite::FeedForward(0),
        ResidualSite::Attention(1),
    ]
    .into_iter()
    .enumerate()
    {
        let mixer = ResidualMixer::load(&gpu, &weights, layout, site)?;
        let mixed = mixer.prepare(&gpu, &mut work, &mut data)?;
        let input = gpu.download(mixed.input())?;
        let branch = (0..rows * h)
            .map(|i| sample(i, 23 + step))
            .collect::<Vec<_>>();
        if step == 1 {
            mixed.commit_float(&gpu, &gpu.upload(&branch)?)?;
        } else {
            let bf16 = branch
                .iter()
                .map(|&v| bf16::from_f32(v).to_bits())
                .collect::<Vec<_>>();
            mixed.commit(&gpu, &gpu.upload(&bf16)?)?;
        }
        let (residual, pre) = data.parts();
        trace.push(serde_json::json!({
            "input": input,
            "streams": gpu.download(residual)?,
            "pre": gpu.download(pre.context("mix did not carry coefficients")?)?,
        }));
    }
    let norm = ResidualNorm::load(&gpu, &weights, layout)?;
    let mut output = gpu.zeros(rows * h)?;
    norm.forward(&gpu, &data, &mut output)?;
    serde_json::to_writer(
        io::stdout().lock(),
        &serde_json::json!({
            "trace": trace, "output": gpu.download(&output)?,
        }),
    )?;
    Ok(())
}
