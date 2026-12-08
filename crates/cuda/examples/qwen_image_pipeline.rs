//! Compare rendered images without writing the input or output pixels to disk.
use ampweave_cuda::native::{
    Gpu,
    qwen_image::{ImageRequest, Noise, Pipeline, ReferenceImage, StageSample, seeded_noise},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::json;
use std::{env, io, path::PathBuf, time::Instant};

fn reference(width: usize, height: usize, shift: usize, opaque: bool) -> Vec<u8> {
    (0..height)
        .flat_map(|y| {
            (0..width).flat_map(move |x| {
                [
                    (3 * x + y + shift) as u8,
                    (x + 5 * y + 2 * shift) as u8,
                    (2 * x + y + 3 * shift) as u8,
                    if opaque || (x / 19 + y / 23).is_multiple_of(2) {
                        255
                    } else {
                        167
                    },
                ]
            })
        })
        .collect()
}

fn noise(count: usize) -> Vec<u16> {
    let mut seed = 0x9e3779b97f4a7c15u64;
    (0..count)
        .map(|_| {
            // Sum twelve independent uniform draws to approximate unit normal noise.
            let sum: u32 = (0..12)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (seed >> 48) as u32
                })
                .sum();
            bf16::from_f32(sum as f32 / 65536.0 - 6.0).to_bits()
        })
        .collect()
}

fn main() -> Result<()> {
    let root = PathBuf::from(
        env::args_os()
            .nth(1)
            .context("expected a Qwen Image checkpoint")?,
    );
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        device.starts_with("GPU-") && !device.contains(','),
        "expected one managed GPU"
    );
    let flags = env::args().skip(2).collect::<Vec<_>>();
    let uses = |flag: &str| flags.iter().any(|v| v == flag);
    let api = uses("--api-geometry");
    let mut gpu = Gpu::open_ampweave(&device)?;
    gpu.full_precision_reduction(true)?;
    gpu.set_reference_image_attention(uses("--reference-flash"))?;
    let available = gpu.memory()?.0;
    let start = Instant::now();
    let pipeline = Pipeline::load(&gpu, &root)?;
    gpu.synchronize()?;
    let load_s = start.elapsed().as_secs_f64();
    let resident_bytes = available.saturating_sub(gpu.memory()?.0);
    let mut cases = Vec::new();
    let legacy = [
        (
            "A white porcelain teacup beside pink blossoms, soft afternoon light",
            256,
            256,
            6,
            vec![],
        ),
        (
            "Blend these two designs into a single stained glass window",
            256,
            256,
            40,
            vec![(320, 256, 19), (256, 320, 41)],
        ),
    ];
    let api_cases = [
        (
            "A paper lantern reflected in a garden pond",
            1024,
            1024,
            8,
            vec![],
        ),
        (
            "Merge these patterns into one blue stained-glass window",
            1024,
            1024,
            40,
            vec![(1024, 1024, 19), (1280, 832, 41)],
        ),
    ];
    for (i, (prompt, width, height, steps, fixtures)) in (if api { api_cases } else { legacy })
        .into_iter()
        .enumerate()
    {
        let pixels = fixtures
            .iter()
            .map(|&(w, h, shift)| reference(w, h, shift, api))
            .collect::<Vec<_>>();
        let references = fixtures
            .iter()
            .zip(&pixels)
            .map(|(&(width, height, _), rgba)| ReferenceImage {
                width,
                height,
                rgba,
            })
            .collect::<Vec<_>>();
        let words = pipeline.noise_words(height, width)?;
        let noise = if api {
            let rows = (width / 16) * (height / 16);
            gpu.download(&seeded_noise(&gpu, rows, words / rows, [18651, 7249][i])?)?
        } else {
            noise(words)
        };
        let request = || ImageRequest {
            prompt,
            height,
            width,
            steps,
            references: &references,
            noise: Noise::Words(&noise),
        };
        let start = Instant::now();
        let output = pipeline.generate(&gpu, request(), |_| Ok(()))?;
        let generation_s = start.elapsed().as_secs_f64();
        let mut conditioning = Vec::new();
        let mut reference_latents = Vec::new();
        let mut diffused = Vec::new();
        let repeat = pipeline.generate_observed(
            &gpu,
            request(),
            |_| Ok(()),
            |stage, values| {
                let values = gpu.download(values)?;
                match stage {
                    StageSample::Text {
                        skipped_rows,
                        width,
                    } => {
                        conditioning.extend_from_slice(&values[skipped_rows * width..]);
                    }
                    StageSample::Reference(index) => {
                        ensure!(
                            index == reference_latents.len(),
                            "unexpected reference order"
                        );
                        reference_latents.push(values);
                    }
                    StageSample::Diffused => diffused = values,
                }
                Ok(())
            },
        )?;
        cases.push(json!({
            "height":output.height, "width":output.width, "channels":output.channels,
            "steps":steps, "prompt":prompt, "references":fixtures, "noise":noise, "pixels":output.pixels,
            "reference_resolution": if api { 1024 } else { 288 }, "opaque_references": api,
            "conditioning":conditioning,"reference_latents":reference_latents,"diffused":diffused,
            "generation_s":generation_s, "repeat_exact":output.pixels == repeat.pixels,
        }));
    }
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({
            "load_s":load_s, "weight_residency_bytes":resident_bytes, "cases":cases,
        }),
    )?;
    Ok(())
}
