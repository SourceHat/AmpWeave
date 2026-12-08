use ampweave_core::ltx::{Checkpoint, TextCheckpoint, TextPrompt};
use ampweave_cuda::native::{Gpu, ltx::probe_text_layer};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::json;
use std::{env, io, path::Path, time::Instant};

#[derive(Deserialize)]
struct Fixture {
    layer: usize,
    ids: Vec<u32>,
    first_position: usize,
    visible_keys: usize,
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
    let fixtures: Vec<Fixture> = serde_json::from_reader(io::stdin().lock())?;
    let pack = Checkpoint::open(Path::new(dit), Path::new(video), Path::new(audio))?;
    let text = TextCheckpoint::open(Path::new(encoder), &pack)?;
    let g = Gpu::open_ampweave(&device)?;
    let mut cases = Vec::new();
    for f in fixtures {
        let prompt = TextPrompt {
            ids: f.ids,
            first_position: f.first_position,
            visible_keys: f.visible_keys,
        };
        let start = Instant::now();
        let values = g.download(&probe_text_layer(&g, &text, f.layer, &prompt)?)?;
        cases.push(json!({"layer": f.layer, "milliseconds": start.elapsed().as_secs_f64() * 1000., "values": values}));
    }
    serde_json::to_writer(io::stdout().lock(), &cases)?;
    Ok(())
}
