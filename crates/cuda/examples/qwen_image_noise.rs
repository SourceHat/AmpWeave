//! Emit packed latents to an in-memory reference comparator.
use ampweave_cuda::native::{Gpu, qwen_image::seeded_noise};
use anyhow::{Result, ensure};
use std::{
    env,
    io::{self, Write},
};

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    ensure!(args.len() == 3, "expected ROWS CHANNELS SEED");
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one admitted GPU UUID"
    );
    let g = Gpu::open_ampweave(&uuid)?;
    let noise = seeded_noise(&g, args[0].parse()?, args[1].parse()?, args[2].parse()?)?;
    let words = g.download(&noise)?;
    let bytes = words
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>();
    io::stdout().lock().write_all(&bytes)?;
    Ok(())
}
