//! Real Wan CUDA denoiser with a synthetic latent and text input.
use ampweave_core::wan::{Expert, Geometry, Task};
use ampweave_cuda::native::{Gpu, wan::Denoiser};
use anyhow::{Context, Result, ensure};
use half::f16;
use std::{env, io::Write, path::Path};

fn fixture(size: usize, seed: usize) -> impl Iterator<Item = f32> {
    (0..size).map(move |i| (((i * 43 + (i / 29) * 13 + seed) % 241) as f32 - 120.) / 64.)
}

fn main() -> Result<()> {
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some()
            && device.starts_with("GPU-")
            && !device.contains(','),
        "expected one managed GPU"
    );
    let mut args = env::args().skip(1);
    let task = match args.next().as_deref() {
        Some("t2v") => Task::TextToVideo,
        Some("i2v") => Task::ImageToVideo,
        _ => anyhow::bail!("expected t2v or i2v"),
    };
    let path = args.next().context("expected a Wan expert file")?;
    let count: usize = args.next().context("expected a layer count")?.parse()?;
    let expert = Expert::open(Path::new(&path), task)?;
    let geometry = Geometry::new(80, 48, 5)?;
    let gpu = Gpu::open_ampweave(&device)?;
    gpu.full_precision_reduction(true)?;
    let model = if count == expert.layout.layers {
        Denoiser::load(&gpu, &expert)?
    } else {
        Denoiser::load_prefix(&gpu, &expert, count)?
    };
    let words = fixture(13 * expert.layout.text_width, 51)
        .map(|v| f16::from_f32(v).to_bits())
        .collect::<Vec<_>>();
    let input = fixture(4 * geometry.rows * expert.layout.input_channels, 79).collect::<Vec<_>>();
    let latent = gpu.upload(&input)?;
    let scene = model.prepare(&gpu, &gpu.upload(&words)?, geometry, 9)?;
    let mut pipe = std::io::BufWriter::new(std::io::stdout().lock());
    for timestep in [875., 250.625] {
        let velocity = scene.predict(&gpu, &latent, timestep)?;
        for value in gpu.download(&velocity)? {
            pipe.write_all(&value.to_le_bytes())?;
        }
    }
    pipe.flush()?;
    Ok(())
}
