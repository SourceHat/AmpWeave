use ampweave_core::qwen_image::{Checkpoint, JointLayout, LatentShape};
use ampweave_cuda::native::{
    Gpu,
    qwen_image::{Denoiser, euler_step},
};
use anyhow::{Context, Result};
use half::bf16;
use serde_json::json;
use std::{io, path::PathBuf, time::Instant};

fn values(words: usize, mul: usize, modulus: usize, scale: f32) -> Vec<u16> {
    (0..words)
        .map(|i| {
            bf16::from_f32(((i * mul % modulus) as f32 - (modulus / 2) as f32) / scale).to_bits()
        })
        .collect()
}

fn main() -> Result<()> {
    let root = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .context("Qwen Image model directory")?,
    );
    let checkpoint = Checkpoint::open(&root)?;
    let gpu = Gpu::open_ampweave(&std::env::var("CUDA_VISIBLE_DEVICES")?)?;
    gpu.full_precision_reduction(true)?;
    let schedule = checkpoint.schedule.sigmas(256, 6)?;
    let mut sample = gpu.upload(&values(8193, 109, 617, 256.))?;
    let velocity = gpu.upload(&values(8193, 173, 1237, 384.))?;
    for s in schedule.windows(2) {
        euler_step(&gpu, &mut sample, &velocity, s[0], s[1])?;
    }
    let euler = gpu.download(&sample)?;

    let started = Instant::now();
    let denoiser = Denoiser::load(&gpu, &checkpoint)?;
    let load_s = started.elapsed().as_secs_f64();
    let mut cases = Vec::new();
    for (refs, target, slots, valid, steps) in [
        (
            vec![],
            LatentShape::new(8, 8)?,
            vec![false; 5],
            vec![true, true, true, true, false],
            6,
        ),
        (
            vec![LatentShape::new(4, 8)?, LatentShape::new(6, 4)?],
            LatentShape::new(16, 16)?,
            vec![false, false]
                .into_iter()
                .chain([true; 14])
                .chain([false, false])
                .collect(),
            vec![true; 17].into_iter().chain([false]).collect(),
            40,
        ),
    ] {
        let layout = JointLayout::new(&slots, Some(&valid), &refs, target)?;
        let text = gpu.upload(&values(
            slots.len() * checkpoint.geometry.context_in_dim,
            127,
            1009,
            384.,
        ))?;
        let images = gpu.upload(&values(
            layout.image_tokens() * checkpoint.geometry.in_channels,
            149,
            499,
            256.,
        ))?;
        let input = denoiser.prepare(&gpu, &layout, &text)?;
        let mut snapshots = Vec::new();
        let started = Instant::now();
        let final_sample = denoiser.diffuse(
            &gpu,
            &checkpoint.schedule,
            &input,
            &images,
            steps,
            |i, sample| {
                if i == 0 || i + 1 == steps / 2 || i + 1 == steps {
                    snapshots.push(json!({"step": i + 1, "bf16": gpu.download(sample)?}));
                }
                Ok(())
            },
        )?;
        drop(final_sample);
        cases.push(
            json!({"references":refs.len(), "target_rows":target.tokens(), "steps":steps,
            "native_s": started.elapsed().as_secs_f64(), "snapshots":snapshots,
            "sigmas":checkpoint.schedule.sigmas(target.tokens(), steps)?}),
        );
    }
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({"load_s":load_s, "euler":euler, "euler_schedule":schedule,
        "cases":cases}),
    )?;
    Ok(())
}
