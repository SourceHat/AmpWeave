use ampweave_core::qwen_image::{Checkpoint, JointLayout, LatentShape};
use ampweave_cuda::native::{Gpu, qwen_image::Denoiser};
use anyhow::{Context, Result, ensure};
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
    let started = Instant::now();
    let denoiser = Denoiser::load(&gpu, &checkpoint)?;
    let load_s = started.elapsed().as_secs_f64();
    let mut cases = Vec::new();
    for (refs, target, slots, valid) in [
        (
            vec![],
            LatentShape::new(4, 6)?,
            vec![false; 5],
            vec![true, true, true, true, false],
        ),
        (
            vec![LatentShape::new(2, 4)?, LatentShape::new(2, 2)?],
            LatentShape::new(4, 6)?,
            vec![false, false, true, true, true, false, false],
            vec![true, true, true, true, true, false, true],
        ),
    ] {
        let layout = JointLayout::new(&slots, Some(&valid), &refs, target)?;
        let text = gpu.upload(&values(
            slots.len() * checkpoint.geometry.context_in_dim,
            127,
            1009,
            384.,
        ))?;
        let image_values = values(
            layout.image_tokens() * checkpoint.geometry.in_channels,
            149,
            499,
            256.,
        );
        let images = gpu.upload(&image_values)?;
        let target_words = target.tokens() * checkpoint.geometry.in_channels;
        let at = image_values.len() - target_words;
        let target_device = gpu.upload(&image_values[at..])?;
        let input = denoiser.prepare(&gpu, &layout, &text)?;
        let (prefill, prefix) = denoiser.prefill(&gpu, &input, &images, 932.125)?;
        let prefill = gpu.download(&prefill)?;
        let mut checks = Vec::new();
        for t in [932.125, 247.375] {
            let output = denoiser.velocity_joint(&gpu, &input, &images, t)?;
            let velocity = gpu.download(&output)?;
            ensure!(
                t != 932.125 || velocity == prefill,
                "saving the prefix changed the first step"
            );
            let cached = prefix.velocity(&gpu, &target_device, t)?;
            checks
                .push(json!({"timestep":t, "velocity":velocity, "cached":gpu.download(&cached)?}));
        }
        let changed = values(target_words, 113, 617, 256.);
        let mut edited = image_values;
        edited[at..].copy_from_slice(&changed);
        let expected = denoiser.velocity_joint(&gpu, &input, &gpu.upload(&edited)?, 475.)?;
        let cached = prefix.velocity(&gpu, &gpu.upload(&changed)?, 475.)?;
        cases.push(
            json!({"references":refs.len(), "target_rows":target.tokens(), "steps":checks,
            "changed_joint":gpu.download(&expected)?, "changed_cached":gpu.download(&cached)?}),
        );
    }
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({"load_s":load_s, "cases":cases}),
    )?;
    Ok(())
}
