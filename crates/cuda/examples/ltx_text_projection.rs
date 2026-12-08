use ampweave_core::ltx::{Checkpoint, TextCheckpoint};
use ampweave_cuda::native::{Gpu, ltx::TextProjection};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::json;
use std::{env, path::Path};

fn samples(values: &[u16], width: usize) -> Vec<u16> {
    values
        .chunks_exact(width)
        .flat_map(|row| {
            [0, width / 2 - 2, width - 4]
                .into_iter()
                .flat_map(move |first| row[first..first + 4].iter().copied())
        })
        .collect()
}

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    let [dit, video, audio, encoder] = args.as_slice() else {
        anyhow::bail!("expected DENOISER VIDEO_VAE AUDIO_VAE TEXT_ENCODER");
    };
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some(),
        "use a managed GPU job"
    );
    let device = env::var("CUDA_VISIBLE_DEVICES").context("select the admitted device")?;
    ensure!(
        device.starts_with("GPU-") && !device.contains(','),
        "select one GPU UUID"
    );
    let pack = Checkpoint::open(Path::new(dit), Path::new(video), Path::new(audio))?;
    let text = TextCheckpoint::open(Path::new(encoder), &pack)?;
    let g = Gpu::open_ampweave(&device)?;
    let head = TextProjection::load(&g, &text)?;
    let rows = 7;
    let width = text.text.hidden_size;
    let words = (0..rows * text.projection_columns)
        .map(|i| {
            let value = if i / (rows * width) == 2 {
                0.
            } else {
                (((i * 31 + i / 13 + 17) % 127) as f32 - 63.) / 64.
            };
            bf16::from_f32(value).to_bits()
        })
        .collect::<Vec<_>>();
    let input = g.upload(&words)?;
    let [v, a] = text.projection_outputs;
    let mut cases = Vec::new();
    for tile in [2, 8] {
        let result = head.forward(&g, &input, 2..rows, &mut head.workspace(&g, tile)?)?;
        cases.push(json!({
            "tile_rows":tile, "video":samples(&g.download(&result.video)?, v),
            "audio":samples(&g.download(&result.audio)?, a),
        }));
    }
    println!("{}", json!({"cases":cases}));
    Ok(())
}
