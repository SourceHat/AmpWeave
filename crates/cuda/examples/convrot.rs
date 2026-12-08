//! Exercise original INT8 weights at both decode and prefill shapes.
use ampweave_core::model::WeightArchive;
use ampweave_cuda::native::{Gpu, convrot::Matrix};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::json;
use std::{env, io, path::Path, time::Instant};

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    ensure!(args.len() == 2, "expected SAFETENSORS WEIGHT_PREFIX");
    let file = Path::new(&args[0]);
    let prefix = args[1].to_str().context("invalid weight prefix")?;
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        device.starts_with("GPU-") && !device.contains(','),
        "expected one managed GPU"
    );
    let gpu = Gpu::open_ampweave(&device)?;
    let a = WeightArchive::open_shard(
        file.parent().context("missing checkpoint directory")?,
        file.file_name()
            .and_then(|n| n.to_str())
            .context("invalid checkpoint file name")?,
    )?;
    let start = Instant::now();
    let w = Matrix::load(&gpu, &a, prefix)?;
    gpu.synchronize()?;
    let load_s = start.elapsed().as_secs_f64();
    let (k, n) = w.dimensions();
    let mut cases = Vec::new();
    for rows in [1, 2, 19, 128] {
        let input = (0..rows * k)
            .map(|i| {
                let v = ((i * 199 + (i / 59) * 41) % 509) as f32 - 254.0;
                let scale = if rows > 2 && i / k == rows - 1 {
                    0.0
                } else {
                    1.0 / 256.0
                };
                bf16::from_f32(v * scale).to_bits()
            })
            .collect::<Vec<_>>();
        let x = gpu.upload(&input)?;
        let y = w.forward(&gpu, &x, rows)?;
        let first = gpu.download(&y)?;
        let mut samples = Vec::new();
        let mut same = true;
        for _ in 0..7 {
            let mut y = None;
            samples.push(gpu.elapsed_ms(|| {
                y = Some(w.forward(&gpu, &x, rows)?);
                Ok(())
            })?);
            same &= gpu.download(&y.unwrap())? == first;
        }
        cases.push(json!({"rows":rows,"samples_ms":samples,"repeat_exact":same,"bf16":first}));
    }
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({
            "input":k,"output":n,"load_s":load_s,"cases":cases,
        }),
    )?;
    Ok(())
}
