//! Real Wan conditioning weights, with synthetic input/output on the comparison pipe.
use ampweave_core::wan::{Expert, Task};
use ampweave_cuda::native::{Gpu, wan::Conditioning};
use anyhow::{Context, Result, ensure};
use half::f16;
use std::{env, io::Write, path::Path};

fn main() -> Result<()> {
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some()
            && device.starts_with("GPU-")
            && !device.contains(','),
        "expected one managed GPU"
    );
    let mut args = env::args_os().skip(1);
    let task = match args.next().as_deref().and_then(|s| s.to_str()) {
        Some("t2v") => Task::TextToVideo,
        Some("i2v") => Task::ImageToVideo,
        _ => anyhow::bail!("expected t2v or i2v"),
    };
    let path = args
        .next()
        .context("expected an original Wan expert file")?;
    let model = Expert::open(Path::new(&path), task)?;
    let gpu = Gpu::open_ampweave(&device)?;
    gpu.full_precision_reduction(true)?;
    let cond = Conditioning::load(&gpu, &model)?;
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for rows in [1, 19, 128] {
        let words = (0..rows * model.layout.text_width)
            .map(|i| {
                let value = ((i * 43 + (i / 29) * 13 + 79) % 241) as f32 - 120.;
                f16::from_f32(value / 64.).to_bits()
            })
            .collect::<Vec<_>>();
        let input = gpu.upload(&words)?;
        let output = cond.project_text(&gpu, &input)?;
        for word in gpu.download(&output)? {
            out.write_all(&word.to_le_bytes())?;
        }
    }
    let steps = gpu.upload(&[1000., 875., 250.625, 0.])?;
    let time = cond.project_time(&gpu, &steps)?;
    for value in [&time.embedding, &time.modulation] {
        for word in gpu.download(value)? {
            out.write_all(&word.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}
