//! Compare original Wan patch weights with the independent 3D convolution.
use ampweave_core::wan::{Expert, Geometry, Task};
use ampweave_cuda::native::{Gpu, wan::PatchEmbedding};
use anyhow::{Result, ensure};
use std::{env, io::Write, path::Path};

fn main() -> Result<()> {
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        device.starts_with("GPU-") && !device.contains(','),
        "select one GPU UUID in CUDA_VISIBLE_DEVICES"
    );
    let args = env::args().skip(1).collect::<Vec<_>>();
    ensure!(args.len() == 2, "usage: wan_patch t2v|i2v EXPERT");
    let task = match args[0].as_str() {
        "t2v" => Task::TextToVideo,
        "i2v" => Task::ImageToVideo,
        _ => anyhow::bail!("expected text-to-video or image-to-video task"),
    };
    let expert = Expert::open(Path::new(&args[1]), task)?;
    let gpu = Gpu::open_ampweave(&device)?;
    let embedding = PatchEmbedding::load(&gpu, &expert)?;
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for (width, height, frames) in [(80, 48, 9), (64, 32, 5)] {
        let geometry = Geometry::new(width, height, frames)?;
        let count = task.input_channels() * geometry.latent.iter().product::<usize>();
        let value = (0..count)
            .map(|i| (((i * 43 + (i / 29) * 13 + 79) % 241) as i32 - 120) as f32 / 64.)
            .collect::<Vec<_>>();
        let input = gpu.upload(&value)?;
        for chunk in [13, geometry.rows] {
            let words = gpu.download(&embedding.forward(&gpu, &input, geometry, chunk)?)?;
            for word in words {
                out.write_all(&word.to_le_bytes())?;
            }
        }
    }
    out.flush()?;
    Ok(())
}
