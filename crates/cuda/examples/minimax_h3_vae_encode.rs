//! Read reference noise from a pipe and emit normalized still latents for parity checks.
use ampweave_core::model::WeightArchive;
use ampweave_cuda::native::{Gpu, minimax_h3::VisualEncoderVae};
use anyhow::{Context, Result, ensure};
use std::{
    env,
    io::{Read, Write},
    path::Path,
};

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
        args.len() == 3,
        "usage: minimax_h3_vae_encode VAE PIXEL_H PIXEL_W"
    );
    let path = Path::new(&args[0]);
    let archive = WeightArchive::open_shard(
        path.parent().context("missing H3 VAE directory")?,
        path.file_name()
            .and_then(|s| s.to_str())
            .context("invalid H3 VAE filename")?,
    )?;
    let (h, w): (usize, usize) = (args[1].parse()?, args[2].parse()?);
    ensure!(h <= 512 && w <= 512, "oversized parity input");
    let data = (0..h * w * 3)
        .map(|i| ((i * 37 + (i / 31) * 29 + 77) % 253) as f32 / 252.)
        .collect::<Vec<_>>();
    let mut noise = Vec::new();
    let noise_len = (h / 16) * (w / 16) * 24 * size_of::<f32>();
    std::io::stdin()
        .lock()
        .take((noise_len + 1) as u64)
        .read_to_end(&mut noise)?;
    ensure!(
        noise.is_empty() || noise.len() == noise_len,
        "invalid reference posterior bytes"
    );
    let gpu = Gpu::open_ampweave(&device)?;
    let vae = VisualEncoderVae::load(&gpu, &archive)?;
    let noise = if noise.is_empty() {
        None
    } else {
        let noise = noise
            .chunks_exact(4)
            .map(|n| f32::from_le_bytes(n.try_into().unwrap()))
            .collect::<Vec<_>>();
        Some(gpu.upload(&noise)?)
    };
    let x = vae.encode_reference(&gpu, &gpu.upload(&data)?, [h, w], noise.as_ref(), || false)?;
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for x in gpu.download(&x)? {
        out.write_all(&x.to_le_bytes())?;
    }
    out.flush()?;
    Ok(())
}
