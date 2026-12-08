//! Compare the original BF16 Wan encoder with deterministic RGB.
use ampweave_core::wan::VaeCheckpoint;
use ampweave_cuda::native::{Gpu, wan::VaeEncoder};
use anyhow::{Context, Result, ensure};
use std::{env, io::Write, path::Path};

fn main() -> Result<()> {
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some()
            && device.starts_with("GPU-")
            && !device.contains(','),
        "expected one managed GPU"
    );
    let file = env::args_os()
        .nth(1)
        .context("expected a Wan VAE checkpoint")?;
    let weights = VaeCheckpoint::open(Path::new(&file))?;
    let g = Gpu::open_ampweave(&device)?;
    g.full_precision_reduction(true)?;
    let encoder = VaeEncoder::load(&g, &weights)?;
    let mut pipe = std::io::BufWriter::new(std::io::stdout().lock());
    for shape @ [t, h, w] in [[1, 32, 48], [5, 32, 48], [9, 32, 48], [14, 35, 51]] {
        let pixels = (0..t * h * w * VaeCheckpoint::RGB)
            .map(|i| ((i * 37 + (i / 19) * 13 + 61) % 257) as f32 / 256.)
            .collect::<Vec<_>>();
        let source = g.upload(&pixels)?;
        let result = encoder.encode(&g, &source, shape, 193)?;
        ensure!(
            result.shape == VaeCheckpoint::encoded_shape(shape)?,
            "invalid Wan latent shape"
        );
        for value in g.download(&result.latent)? {
            pipe.write_all(&value.to_le_bytes())?;
        }
    }
    pipe.flush()?;
    Ok(())
}
