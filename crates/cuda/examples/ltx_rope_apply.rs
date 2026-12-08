//! Verify the compact device rotation for saved LTX grids and row subviews.
use ampweave_core::ltx::{Checkpoint, Geometry, SplitRope};
use ampweave_cuda::native::{
    Gpu,
    split_rope::{DeviceAvRope, DeviceSplitRope},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::{Value, json};
use std::{env, path::Path};

fn rotation(g: &Gpu, table: &SplitRope, device: &DeviceSplitRope, name: &str) -> Result<Value> {
    let l = table.layout();
    let half_width = l.half_width as usize;
    let pairs = l.head_pairs as usize;
    let width = 2 * half_width;
    let mut starts = vec![0, l.strides[0].saturating_sub(2), l.rows.saturating_sub(35)];
    starts.sort_unstable();
    starts.dedup();
    let mut checked = 0usize;
    let mut changed = 0usize;
    for first in starts {
        let rows = (l.rows - first).min(35) as usize;
        let original: Vec<_> = (0..rows * width + width)
            .map(|i| bf16::from_f32((((i * 37 + i / 41) % 247) as f32 - 123.) / 64.).to_bits())
            .collect();
        let mut d = g.upload(&original)?;
        // Leave a sentinel row at the start of the allocation.
        device.apply(g, first, &mut d.slice_mut(width..))?;
        let got = g.download(&d)?;
        ensure!(
            got[..width] == original[..width],
            "LTX rotation wrote outside its span"
        );
        for row in 0..rows {
            for lane in 0..half_width {
                let x = (row + 1) * width + 2 * pairs * (lane / pairs) + lane % pairs;
                let y = x + pairs;
                let expected = if lane < l.pad as usize {
                    [original[x], original[y]]
                } else {
                    let p = table
                        .pair(first + row as u32, lane as u32)
                        .context("LTX phase")?;
                    let value = |word| f64::from(bf16::from_bits(word).to_f32());
                    let (a, b, c, s) = (
                        value(original[x]),
                        value(original[y]),
                        value(p as u16),
                        value((p >> 16) as u16),
                    );
                    [(a * c - b * s) as f32, (a * s + b * c) as f32]
                        .map(|z| bf16::from_f32(z).to_bits())
                };
                checked += 2;
                changed += usize::from(expected[0] != got[x]) + usize::from(expected[1] != got[y]);
            }
        }
    }
    Ok(json!({"mode":name,"checked":checked,"changed":changed,"passed":changed==0}))
}

fn main() -> Result<()> {
    let uuid = env::var("CUDA_VISIBLE_DEVICES").context("select the admitted device")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "select one GPU UUID"
    );
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [dit, video_vae, audio_vae] = args.as_slice() else {
        anyhow::bail!("expected denoiser, video VAE and audio VAE paths");
    };
    let checkpoint = Checkpoint::open(Path::new(dit), Path::new(video_vae), Path::new(audio_vae))?;
    let g = Gpu::open_ampweave(&uuid)?;
    let mut clips = Vec::new();
    for shape in [
        [16, 16, 1],
        [1920, 1088, 121],
        [1920, 1088, 241],
        [720, 1280, 121],
    ] {
        let [w, h, frames] = shape;
        let video = Geometry::new(w, h, frames)?;
        let audio = checkpoint.audio_layout.geometry(frames, 24)?;
        let host = checkpoint.rotary_tables(video, audio, 24)?;
        let device = DeviceAvRope::upload(&g, &host)?;
        let checks = [
            rotation(&g, &host.video, &device.video, "video")?,
            rotation(&g, &host.audio, &device.audio, "audio")?,
            rotation(&g, &host.video_cross, &device.video_cross, "video_cross")?,
            rotation(&g, host.audio_cross(), device.audio_cross(), "audio_cross")?,
        ];
        clips.push(
            json!({"shape":shape,"passed":checks.iter().all(|v|v["passed"]==true),"checks":checks}),
        );
    }
    let passed = clips.iter().all(|case| case["passed"] == true);
    println!("{}", json!({"passed":passed,"clips":clips}));
    ensure!(
        passed,
        "LTX device split rotation differs from the scalar reference"
    );
    Ok(())
}
