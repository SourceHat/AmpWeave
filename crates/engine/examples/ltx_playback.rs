//! Exercise the streaming MP4 writer without keeping a media file.
use ampweave::{
    ltx_playback::{ClipChunk, LtxPlayback},
    video_mp4::Mp4,
};
use ampweave_core::{
    ltx::{AudioDecoderLayout, Geometry, VideoTileSettings},
    model::WeightArchive,
};
use ampweave_cuda::native::{Gpu, ltx::SampledLatents};
use anyhow::{Context, Result, ensure};
use std::{
    env,
    io::{self, Write},
    path::Path,
};

fn open(name: &str) -> Result<WeightArchive> {
    let path = Path::new(name);
    WeightArchive::open_shard(
        path.parent().context("VAE directory")?,
        path.file_name()
            .and_then(|s| s.to_str())
            .context("VAE file")?,
    )
}

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    if let [mode, ffmpeg] = args.as_slice() {
        ensure!(mode == "--mux-only", "expected --mux-only FFMPEG");
        let mut writer = Mp4::with_stereo(Path::new(ffmpeg), 90, 60, 24, 48_000)?;
        for frames in [17, 8] {
            let pcm = (0..frames * 2000)
                .flat_map(|i| {
                    [
                        (i as f32 * 0.051).sin() * 0.2,
                        (i as f32 * 0.061).sin() * 0.3,
                    ]
                })
                .collect();
            writer.write_stereo(pcm)?;
            for frame in 0..frames {
                let rgb = (0..90 * 60 * 3)
                    .map(|i| ((i + frame * 31) % 251) as u8)
                    .collect::<Vec<_>>();
                writer.write(&rgb)?;
            }
        }
        io::stdout().lock().write_all(&writer.finish()?)?;
        return Ok(());
    }
    let [ffmpeg, video, audio] = args.as_slice() else {
        anyhow::bail!("expected FFMPEG VIDEO_VAE AUDIO_VAE");
    };
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some()
            && device.starts_with("GPU-")
            && !device.contains(','),
        "expected one managed GPU"
    );
    let g = Gpu::open_ampweave(&device)?;
    let audio = open(audio)?;
    let playback = LtxPlayback::load(&g, &open(video)?, &audio)?;
    let layout = AudioDecoderLayout::open(&audio)?.latent;
    let video = Geometry::new(90, 60, 17)?;
    let audio = layout.geometry(17, 24)?;
    let mut writer = playback.writer(Path::new(ffmpeg), [90, 60], 24)?;
    let tiles = VideoTileSettings {
        shape: [2, 2, 2],
        overlap: [1, 1, 1],
    };
    for (i, overlap) in [0, 9].into_iter().enumerate() {
        let sample = |words: usize, seed| {
            g.upload(
                &(0..words)
                    .map(|j| (((j * 37 + j / 13 + seed) % 211) as f32 - 105.) / 256.)
                    .collect::<Vec<_>>(),
            )
        };
        let l = SampledLatents {
            video: sample(video.video_tokens * 128, 11 + 21 * i)?,
            audio: sample(audio.shape.into_iter().product(), 37 + 13 * i)?,
        };
        playback.append(
            &g,
            &mut writer,
            ClipChunk {
                latents: &l,
                video,
                audio,
                overlap,
                tiles,
            },
            || false,
        )?;
    }
    io::stdout().lock().write_all(&writer.finish()?)?;
    Ok(())
}
