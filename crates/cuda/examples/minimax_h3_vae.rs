//! Decode a deterministic latent fixture. RGB samples go only to the caller's pipe.
fn main() -> anyhow::Result<()> {
    use ampweave_core::{minimax_h3::LatentVideo, model::WeightArchive};
    use ampweave_cuda::native::{Gpu, minimax_h3::VisualVae};
    use anyhow::{Context, ensure};
    use std::{env, io::Write, path::Path};

    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some()
            && device.starts_with("GPU-")
            && !device.contains(','),
        "expected one managed GPU"
    );
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(
        args.len() == 4,
        "usage: minimax_h3_vae VAE FRAMES LATENT_H LATENT_W"
    );
    let path = Path::new(&args[0]);
    let a = WeightArchive::open_shard(
        path.parent().context("missing H3 VAE directory")?,
        path.file_name()
            .and_then(|s| s.to_str())
            .context("invalid H3 VAE filename")?,
    )?;
    let (t, h, w): (usize, usize, usize) = (args[1].parse()?, args[2].parse()?, args[3].parse()?);
    ensure!(
        (1..=12).contains(&t) && (1..=32).contains(&h) && (1..=32).contains(&w),
        "H3 VAE fixture geometry outside the diagnostic range"
    );
    let gpu = Gpu::open_ampweave(&device)?;
    let vae = VisualVae::load(&gpu, &a)?;
    let latent = (0..t * h * w * 24)
        .map(|i| (((43 * i + 13 * (i / 29) + 51) % 241) as i32 - 120) as f32 / 256.)
        .collect::<Vec<_>>();
    let latent = gpu.upload(&latent)?;
    let mut stdout = std::io::BufWriter::new(std::io::stdout().lock());
    vae.decode(
        &gpu,
        &latent,
        LatentVideo {
            frames: t,
            height: h,
            width: w,
        },
        || false,
        |part| {
            for word in part.pixels {
                stdout.write_all(&word.to_le_bytes())?;
            }
            Ok(())
        },
    )?;
    stdout.flush()?;
    Ok(())
}
