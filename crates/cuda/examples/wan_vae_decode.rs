//! Compare the original BF16 Wan decoder with synthetic VAE-space latents.
use ampweave_core::wan::VaeCheckpoint;
use ampweave_cuda::native::{Gpu, wan::VaeDecoder};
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
    let decoder = VaeDecoder::load(&g, &weights)?;
    let mut pipe = std::io::BufWriter::new(std::io::stdout().lock());
    for [time, height, width] in [[1, 4, 6], [3, 4, 6], [4, 4, 6]] {
        let words = (0..VaeCheckpoint::LATENT * time * height * width)
            .map(|i| (((i * 23 + (i / 37) * 11 + 67) % 193) as f32 - 96.) / 96.)
            .collect::<Vec<_>>();
        let input = g.upload(&words)?;
        let dims = [time, height, width];
        let output = VaeCheckpoint::output_shape(dims)?;
        let mut seen = 0;
        decoder.decode(&g, &input, dims, 173, |frames| {
            let [t, h, w] = frames.shape;
            ensure!(
                [h, w] == output[1..] && (1..=2).contains(&t),
                "invalid Wan frame group"
            );
            seen += t;
            for word in g.download(&frames.rgb)? {
                pipe.write_all(&word.to_le_bytes())?;
            }
            Ok(())
        })?;
        ensure!(seen == output[0], "invalid Wan decoded duration");
    }
    pipe.flush()?;
    Ok(())
}
