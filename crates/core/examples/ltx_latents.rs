use ampweave_core::{
    ltx::{Checkpoint, Geometry},
    sha256,
};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::path::Path;
use zerocopy::IntoBytes;

fn fixture(len: usize) -> Vec<u16> {
    (0..len).map(|i| (i * 31 + i / 7) as u16).collect()
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [denoiser, video, audio] = args.as_slice() else {
        anyhow::bail!("expected denoiser, video VAE and audio VAE paths");
    };
    ensure!(
        cfg!(target_endian = "little"),
        "fixture uses little-endian words"
    );
    let checkpoint = Checkpoint::open(Path::new(denoiser), Path::new(video), Path::new(audio))?;
    let fps = 24;
    let layout = checkpoint.audio_layout;
    let mut cases = Vec::new();
    for [width, height, frames] in [
        [64, 32, 1],
        [1920, 1088, 121],
        [1920, 1088, 241],
        [720, 1280, 121],
    ] {
        let video = Geometry::new(width, height, frames)?;
        let audio = layout.geometry(frames, fps)?;
        let channels = checkpoint.video.latent_features;
        let video_latent = fixture(
            video
                .video_tokens
                .checked_mul(channels)
                .context("fixture size")?,
        );
        let audio_latent = fixture(audio.shape.iter().product());
        let video_patches = video.patchify(&video_latent, channels)?;
        let audio_patches = audio.patchify(&audio_latent)?;
        ensure!(video.unpatchify(&video_patches, channels)? == video_latent);
        ensure!(audio.unpatchify(&audio_patches)? == audio_latent);
        let video_positions = (0..video.video_tokens)
            .map(|i| video.token_bounds(i, fps, checkpoint.causal_video_positions))
            .collect::<Result<Vec<_>>>()?;
        let audio_positions: Vec<_> = (0..audio.shape[1])
            .map(|i| layout.token_bounds(i))
            .collect();
        cases.push(json!({
            "size": [width, height], "frames": frames, "fps": fps,
            "video_shape": video.latent, "audio": audio,
            "video_patches": sha256(video_patches.as_bytes()),
            "audio_patches": sha256(audio_patches.as_bytes()),
            "video_positions": sha256(video_positions.as_bytes()),
            "audio_positions": sha256(audio_positions.as_bytes()),
        }));
    }
    println!(
        "{}",
        json!({
            "layers": checkpoint.layers, "video": checkpoint.video, "audio": checkpoint.audio,
            "audio_layout": layout, "causal_video": checkpoint.causal_video_positions, "cases": cases,
        })
    );
    Ok(())
}
