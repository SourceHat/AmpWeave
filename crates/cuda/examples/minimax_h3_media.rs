//! Resident media pipeline parity probe, with pixels confined to its stdout pipe.
use ampweave_core::minimax_h3::{ImageReference, PikaGeometry};
use ampweave_cuda::native::{
    Gpu,
    minimax_h3::{
        CheckpointFiles, Guide, MediaLatents, MediaPipeline, MediaRequest, MediaStage, RenderMode,
        initial_noise,
    },
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{env, io, io::Write, path::Path};

const PROMPT: &str = "A ceramic blue bowl on a wooden table in soft morning light.";
const SIZE: [usize; 2] = [128, 128];

#[derive(Deserialize)]
struct Edit {
    size: [usize; 2],
    seed: u64,
    prompt: String,
    images: Vec<Reference>,
}

#[derive(Deserialize)]
struct Reference {
    size: [u32; 2],
    rgb: Vec<u8>,
}

fn fixture(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 43 + (i / 29) * 13 + seed) % 241) as i32 - 120) as f32 / 64.)
        .collect()
}

fn main() -> Result<()> {
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some()
            && device.starts_with("GPU-")
            && !device.contains(','),
        "expected one managed GPU"
    );
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(
        matches!(args.len(), 4 | 6),
        "usage: minimax_h3_media DENOISER CONDITIONER TOKENIZER VISUAL [AUDIO ADAPTER]"
    );
    let edit = if env::var_os("AMPWEAVE_H3_EDIT_FIXTURE").is_some() {
        let edit: Edit = serde_json::from_reader(io::stdin().lock())?;
        ensure!(
            args.len() == 4
                && edit.size.iter().all(|&d| (32..=4096).contains(&d))
                && (1..=2).contains(&edit.images.len()),
            "invalid H3 editor fixture"
        );
        Some(edit)
    } else {
        None
    };
    let size = edit.as_ref().map_or(SIZE, |edit| edit.size);
    let gpu = Gpu::open_ampweave(&device)?;
    let mut gpu = gpu;
    gpu.set_reference_image_attention(true)?;
    let mut pipe = MediaPipeline::load(
        &gpu,
        CheckpointFiles {
            denoiser: Path::new(&args[0]),
            conditioner: Path::new(&args[1]),
            tokenizer: Path::new(&args[2]),
            visual_vae: Path::new(&args[3]),
            stereo_vae: args.get(4).map(Path::new),
            adapter: args.get(5).map(Path::new),
        },
    )?;
    pipe.use_reference_f32_weights(env::var_os("AMPWEAVE_H3_REFERENCE_F32_WEIGHTS").is_some());
    if edit.is_some() {
        gpu.synchronize()?;
        eprintln!("h3_free_after_load={}", gpu.memory()?.0);
    }
    let video = (args.len() == 6)
        .then(|| PikaGeometry::new(size, 5))
        .transpose()?;
    let latent = |a, b| -> Result<MediaLatents> {
        let n = 24 * (size[0] / 16) * (size[1] / 16) * video.map_or(1, |v| v.latent.frames);
        Ok(MediaLatents {
            video: gpu.upload(&fixture(n, a))?,
            audio: video
                .map(|v| gpu.upload(&fixture(64 * v.audio_frames, b)))
                .transpose()?,
        })
    };
    let mode = if video.is_some() {
        RenderMode::Pika {
            frames: 5,
            video_shift: 12.,
            audio_shift: 3.,
        }
    } else {
        RenderMode::Image { steps: 6 }
    };
    let (prompt, guides, initial) = if let Some(edit) = edit {
        let guides = edit
            .images
            .into_iter()
            .map(|r| {
                let reference = ImageReference::from_rgb8(r.size, r.rgb)?;
                Guide::image(&gpu, reference, edit.seed)
            })
            .collect::<Result<Vec<_>>>()
            .context("H3 reference upload")?;
        (
            edit.prompt,
            guides,
            initial_noise(&gpu, edit.seed, size[0] * size[1] * 24 / 256, 0)?,
        )
    } else {
        (PROMPT.to_owned(), vec![], latent(79, 91)?)
    };
    let mut out = io::BufWriter::new(io::stdout().lock());
    let trace = env::var_os("AMPWEAVE_H3_STAGE_TRACE").is_some();
    let job = pipe.generate_observed(
        &gpu,
        MediaRequest {
            prompt: &prompt,
            size,
            mode,
            guides,
            projection_rows: 2048,
        },
        initial,
        |i| latent(101 + i * 3, 111 + i * 5),
        || false,
        |stage| {
            if !trace {
                return Ok(());
            }
            let data: Vec<f32> = match stage {
                MediaStage::Condition(x) => gpu.download(x)?,
                MediaStage::Refined(x) => gpu
                    .download(x)?
                    .into_iter()
                    .map(|x| f32::from_bits(u32::from(x) << 16))
                    .collect(),
                MediaStage::Sampler(_, state) => gpu.download(&state.video)?,
            };
            out.write_all(&(data.len() as u64).to_le_bytes())?;
            for x in data {
                out.write_all(&x.to_le_bytes())?;
            }
            Ok(())
        },
    )?;
    pipe.decode_visual(
        &gpu,
        &job,
        || false,
        |part| {
            for x in part.pixels {
                out.write_all(&x.to_le_bytes())?;
            }
            Ok(())
        },
    )?;
    if let Some(wave) = pipe.decode_audio(&gpu, &job, || false)? {
        for x in wave.left.into_iter().chain(wave.right) {
            out.write_all(&x.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}
