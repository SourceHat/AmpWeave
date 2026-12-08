use ampweave_core::ltx::{Checkpoint, TimeRole};
use ampweave_cuda::native::{
    Gpu,
    ltx::AvFeedForward,
    ltx_modulation::BlockTables,
    ltx_time::{AvTime, ConditionedTime, TimeIndex},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::json;
use std::{env, path::Path};

fn fixture(n: usize, seed: usize) -> Vec<u16> {
    (0..n)
        .map(|i| bf16::from_f32((((i * 37 + i / 13 + seed) % 251) as f32 - 125.) / 128.).to_bits())
        .collect()
}

fn main() -> Result<()> {
    let device = env::var("CUDA_VISIBLE_DEVICES").context("select the admitted device")?;
    ensure!(
        device.starts_with("GPU-") && !device.contains(','),
        "select one GPU UUID"
    );
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [dit, video, audio] = args.as_slice() else {
        anyhow::bail!("expected denoiser, video VAE and audio VAE paths");
    };
    let p = Checkpoint::open(Path::new(dit), Path::new(video), Path::new(audio))?;
    let g = Gpu::open_ampweave(&device)?;
    let video = TimeIndex {
        slots: Some(g.upload(&[0, 1, 0])?),
        stride: 4,
        rows: 12,
    };
    let audio = TimeIndex {
        slots: Some(g.upload(&[1, 0, 0, 1, 0, 1, 1])?),
        stride: 1,
        rows: 7,
    };
    let clocks = p
        .timestep_blocks()?
        .iter()
        .map(|spec| -> Result<_> {
            let slots = if matches!(spec.role, TimeRole::VideoSelf | TimeRole::AudioSelf) {
                2
            } else {
                1
            };
            Ok(ConditionedTime {
                role: spec.role,
                embedded: None,
                modulation: g.upload(&fixture(spec.width * spec.parts * slots, 9))?,
            })
        })
        .collect::<Result<_>>()?;
    let time = AvTime {
        video,
        audio,
        clocks,
    };
    let mut blocks = Vec::new();
    for layer in [0, p.layers - 1] {
        let block = AvFeedForward::load(&g, &p, layer)?;
        let weights = BlockTables::load(&g, &p, layer)?;
        let mods = weights.prepare(&g, &time)?;
        let mut results = Vec::new();
        for tiles in [5, time.video.rows] {
            let mut v = g.upload(&fixture(p.video.width * time.video.rows, 13))?;
            let mut a = g.upload(&fixture(p.audio.width * time.audio.rows, 17))?;
            let mut work = block.workspace(&g, tiles)?;
            block.apply(&g, &mut v, &mut a, &mods, &mut work)?;
            results.push(
                json!({"tile_rows": tiles, "video": g.download(&v)?, "audio": g.download(&a)?}),
            );
        }
        blocks.push(json!({"layer": layer, "tiles": results}));
    }
    println!("{}", json!({"blocks": blocks}));
    Ok(())
}
