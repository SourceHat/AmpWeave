//! End-to-end native Wan fixture. Emit numeric summaries only.
use ampweave_core::wan::VaeCheckpoint;
use ampweave_cuda::native::{
    Gpu,
    wan::{
        ExpertFiles, VaeEncoder, VideoFiles, VideoPipeline, VideoProgress, VideoRequest,
        VideoSettings,
    },
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::json;
use std::{env, path::Path};

fn main() -> Result<()> {
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some()
            && device.starts_with("GPU-")
            && !device.contains(','),
        "expected one managed GPU"
    );
    let root = env::args_os()
        .nth(1)
        .context("expected a Wan artifact directory")?;
    let root = Path::new(&root);
    let expert = |mode, noise| {
        root.join(format!(
            "diffusion_models/wan2.2_{mode}_{noise}_noise_14B_fp16.safetensors"
        ))
    };
    let (th, tl) = (expert("t2v", "high"), expert("t2v", "low"));
    let (ih, il) = (expert("i2v", "high"), expert("i2v", "low"));
    let text = root.join("text_encoders/umt5_xxl_fp16.safetensors");
    let vae = root.join("vae/wan_2.1_vae.safetensors");
    let g = Gpu::open_ampweave(&device)?;
    g.full_precision_reduction(true)?;
    let width = 48;
    let height = 32;
    let words = width * height * 3;
    let pixels = (0..words)
        .map(|i| ((i * 37 + i / 7) % 257) as f32 / 256.)
        .collect::<Vec<_>>();
    let reference = g.upload(&pixels)?;
    {
        let checkpoint = VaeCheckpoint::open(&vae)?;
        let encoder = VaeEncoder::load(&g, &checkpoint)?;
        let mut padded = vec![0.5; 5 * words];
        padded[..words].copy_from_slice(&pixels);
        let a = encoder.encode_still(&g, Some(&reference), [5, height, width], 193)?;
        let b = encoder.encode(&g, &g.upload(&padded)?, [5, height, width], 193)?;
        ensure!(
            a.shape == b.shape && g.download(&a.latent)? == g.download(&b.latent)?,
            "Wan virtual gray padding differs from full input"
        );
    }
    let net = VideoPipeline::load(
        &g,
        VideoFiles {
            text_to_video: Some(ExpertFiles {
                high: &th,
                low: &tl,
            }),
            image_to_video: Some(ExpertFiles {
                high: &ih,
                low: &il,
            }),
            text: &text,
            vae: &vae,
        },
    )?;
    let mut cases = Vec::new();
    for (image, frames, chunks) in [(None, 13, 2), (Some(&reference), 5, 1)] {
        let req = VideoRequest {
            prompt: "A small red boat on a calm lake.",
            negative_prompt: None,
            image,
            width,
            height,
            frames,
            chunk_frames: 9,
            seed: 515,
            settings: Some(VideoSettings {
                steps: 2,
                shift: 1.,
                split: 0.75,
                guidance: [2., 1.],
            }),
            projection_rows: 32,
            vae_rows: 256,
        };
        let (mut completed, mut low_steps, mut decode_stages) = (0, 0, 0);
        let (mut frame_count, mut energy) = (0, 0.);
        net.generate(
            &g,
            &req,
            |phase| {
                match phase {
                    VideoProgress::Sampling {
                        completed: done,
                        low_noise_expert,
                        total,
                    } => {
                        ensure!(
                            done == completed + 1 && total == 2 * chunks,
                            "invalid Wan progress"
                        );
                        completed = done;
                        low_steps += usize::from(low_noise_expert);
                    }
                    VideoProgress::Decoding => decode_stages += 1,
                    VideoProgress::Encoding
                    | VideoProgress::EncodingImage
                    | VideoProgress::LoadingExpert { .. }
                    | VideoProgress::StartingSampling => {}
                }
                Ok(())
            },
            |group| {
                let [t, h, w] = group.shape;
                ensure!(
                    h == height && w == width && (1..=2).contains(&t),
                    "invalid Wan frame geometry"
                );
                let data = g.download(&group.rgb)?;
                for word in data {
                    let v = f64::from(bf16::from_bits(word).to_f32());
                    ensure!(v.is_finite(), "non-finite Wan output");
                    energy += v * v;
                }
                frame_count += t;
                Ok(())
            },
        )?;
        ensure!(
            frame_count == frames && low_steps == chunks && decode_stages == chunks && energy > 0.,
            "incomplete Wan generation"
        );
        cases.push(json!({
            "image_conditioning": image.is_some(),
            "frames": frame_count, "denoise_steps": completed,
            "low_noise_steps": low_steps, "decoded_chunks": decode_stages,
            "rgb_rms": (energy / (frame_count * words) as f64).sqrt(),
        }));
    }
    println!(
        "{}",
        json!({"passed": true, "virtual_gray_exact": true, "cases": cases})
    );
    Ok(())
}
