//! Compare Wan attention against the reference through a private pipe.
use ampweave_core::wan::{Expert, Geometry, Task};
use ampweave_cuda::native::{
    Gpu,
    wan::{Attention, AttentionKind, VideoRope},
};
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
    let path = args.next().context("expected a Wan expert file")?;
    let model = Expert::open(Path::new(&path), task)?;
    let gpu = Gpu::open_ampweave(&device)?;
    gpu.full_precision_reduction(true)?;
    let width = model.layout.hidden;
    let geometry = Geometry::new(80, 48, 5)?;
    let input = |rows, seed| {
        let words = (0..rows * width)
            .map(|i| {
                let v = ((i * 43 + (i / 29) * 13 + seed) % 241) as f32 - 120.;
                f16::from_f32(v / 64.).to_bits()
            })
            .collect::<Vec<_>>();
        gpu.upload(&words)
    };
    let video = input(geometry.rows, 79)?;
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    let mut emit = |data| -> Result<()> {
        for word in gpu.download(&data)? {
            out.write_all(&u16::to_le_bytes(word))?;
        }
        Ok(())
    };
    {
        let a = Attention::load(&gpu, &model, 0, AttentionKind::Video)?;
        let rope = VideoRope::new(&gpu, geometry)?;
        emit(a.forward_video(&gpu, &video, &rope, 9)?)?;
    }
    let a = Attention::load(&gpu, &model, 0, AttentionKind::Text)?;
    for n in [13, 37] {
        let text = a.prepare_text(&gpu, &input(n, 51)?, 11)?;
        emit(a.forward_text(&gpu, &video, &text, 9)?)?;
    }
    out.flush()?;
    Ok(())
}
