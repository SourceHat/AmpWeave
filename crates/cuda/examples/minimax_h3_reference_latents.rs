//! Replay the H3 reference-image encode with pixels and latents on pipes.
use ampweave_core::{minimax_h3::ImageReference, model::WeightArchive};
use ampweave_cuda::native::{
    Gpu,
    minimax_h3::{Guide, VisualEncoderVae},
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    env,
    io::{self, Write},
    path::Path,
};

#[derive(Deserialize)]
struct Reference {
    size: [u32; 2],
    rgb: Vec<u8>,
}

fn main() -> Result<()> {
    let file = env::args_os()
        .nth(1)
        .context("expected H3 visual VAE checkpoint")?;
    let file = Path::new(&file);
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some()
            && device.starts_with("GPU-")
            && !device.contains(','),
        "expected one managed GPU"
    );
    let images: Vec<Reference> = serde_json::from_reader(io::stdin().lock())?;
    ensure!((1..=2).contains(&images.len()), "invalid reference count");
    let weights = WeightArchive::open_shard(
        file.parent().context("missing H3 VAE directory")?,
        file.file_name()
            .and_then(|n| n.to_str())
            .context("invalid H3 VAE filename")?,
    )?;
    let gpu = Gpu::open_ampweave(&device)?;
    let vae = VisualEncoderVae::load(&gpu, &weights)?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for image in images {
        let image = ImageReference::from_rgb8(image.size, image.rgb)?;
        let guide = Guide::image(&gpu, image, 42)?;
        let latents = vae.encode_reference(
            &gpu,
            &guide.vae_rgb,
            guide.vae_size,
            guide.posterior_noise.as_ref(),
            || false,
        )?;
        for n in guide.vae_size {
            out.write_all(&u64::try_from(n)?.to_le_bytes())?;
        }
        for x in gpu.download(&latents)? {
            out.write_all(&x.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}
