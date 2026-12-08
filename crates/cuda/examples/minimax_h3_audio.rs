//! Emit an in-memory stereo fixture for comparison with the original decoder.
use ampweave_core::model::WeightArchive;
use ampweave_cuda::native::{Gpu, minimax_h3::AudioVae};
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
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(args.len() == 2, "usage: minimax_h3_audio VAE LATENT_FRAMES");
    let path = Path::new(&args[0]);
    let archive = WeightArchive::open_shard(
        path.parent().context("missing H3 audio VAE directory")?,
        path.file_name()
            .and_then(|s| s.to_str())
            .context("invalid H3 audio VAE filename")?,
    )?;
    let frames: usize = args[1].parse()?;
    ensure!(
        (1..=1024).contains(&frames),
        "invalid H3 audio fixture length"
    );
    let gpu = Gpu::open_ampweave(&device)?;
    let vae = AudioVae::load(&gpu, &archive)?;
    let data = (0..frames * 2 * 32)
        .map(|i| (((i * 43 + (i / 29) * 13 + 91) % 241) as i32 - 120) as f32 / 256.)
        .collect::<Vec<_>>();
    let result = vae.decode(&gpu, &gpu.upload(&data)?, || false)?;
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for x in result.left.into_iter().chain(result.right) {
        out.write_all(&x.to_le_bytes())?;
    }
    out.flush()?;
    Ok(())
}
