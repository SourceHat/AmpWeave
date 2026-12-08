use ampweave_core::ltx::{Checkpoint, Geometry, TimeRole};
use ampweave_cuda::native::{
    Gpu,
    ltx::{HiddenLatents, LatentEgress},
    ltx_time::{AvTime, ConditionedTime, TimeIndex},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::json;
use std::{env, path::Path};

const AUDIO_PREFIX: usize = 3;

fn fixture(rows: usize, width: usize, seed: usize, range: f32, offset: f32) -> Vec<u16> {
    (0..rows * width)
        .map(|i| {
            let signal = (((i * 37 + i / 13 + seed) % 251) as f32 - 125.) * range;
            bf16::from_f32(offset + if i / width == 2 { 0. } else { signal }).to_bits()
        })
        .collect()
}

fn main() -> Result<()> {
    let device = env::var("CUDA_VISIBLE_DEVICES").context("select the admitted device")?;
    ensure!(
        device.starts_with("GPU-") && !device.contains(','),
        "select one GPU UUID"
    );
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [dit, video_vae, audio_vae] = args.as_slice() else {
        anyhow::bail!("expected denoiser, video VAE and audio VAE paths");
    };
    let p = Checkpoint::open(Path::new(dit), Path::new(video_vae), Path::new(audio_vae))?;
    let g = Gpu::open_ampweave(&device)?;
    let head = LatentEgress::load(&g, &p)?;
    let video = Geometry::new(64, 64, 17)?;
    let audio = p.audio_layout.geometry(17, 24)?;
    let na = audio.shape[1] + AUDIO_PREFIX;
    let vw = p.video.width;
    let aw = p.audio.width;
    let hidden = HiddenLatents {
        video: g.upload(&fixture(video.video_tokens, vw, 11, 1. / 128., 3.))?,
        audio: g.upload(&fixture(na, aw, 17, 1. / 128., -2.))?,
    };
    let times = AvTime {
        video: TimeIndex {
            slots: Some(g.upload(&[0, 1, 0])?),
            stride: 4,
            rows: video.video_tokens,
        },
        audio: TimeIndex {
            slots: Some(g.upload(&(0..na as u32).map(|r| r % 3).collect::<Vec<_>>())?),
            stride: 1,
            rows: na,
        },
        clocks: [
            (TimeRole::VideoSelf, vw, 2, 5),
            (TimeRole::AudioSelf, aw, 3, 19),
        ]
        .into_iter()
        .map(|(role, width, rows, seed)| -> Result<_> {
            Ok(ConditionedTime {
                role,
                modulation: g.upload(&[0u16])?,
                embedded: Some(g.upload(&fixture(rows, width, seed, 1. / 1024., 0.))?),
            })
        })
        .collect::<Result<_>>()?,
    };
    let mut cases = Vec::new();
    for tiles in [5, 32] {
        let mut work = head.workspace(&g, tiles)?;
        let out = head.forward(&g, &hidden, &times, video, audio, AUDIO_PREFIX, &mut work)?;
        cases.push(json!({"tile_rows": tiles, "video": g.download(&out.video)?,
                         "audio": g.download(&out.audio)?}));
    }
    println!(
        "{}",
        json!({"video_rows": video.video_tokens, "audio_shape": audio.shape,
        "audio_reference_rows": AUDIO_PREFIX, "cases": cases})
    );
    Ok(())
}
