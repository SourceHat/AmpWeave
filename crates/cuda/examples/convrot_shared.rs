//! Measure shared activation preparation on a group of original ConvRot weights.
use ampweave_core::model::WeightArchive;
use ampweave_cuda::native::{Gpu, convrot::Matrix};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::json;
use std::{env, io, path::Path};

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    let sizes: &[usize] = match args.as_slice() {
        [_, _, _, _] => &[1, 2, 19, 128, 129, 2108],
        [_, _, _, _, flag] if flag == "--long-only" => &[2108],
        _ => anyhow::bail!("expected SAFETENSORS Q_PREFIX K_PREFIX V_PREFIX [--long-only]"),
    };
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some() && uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one managed GPU"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    let file = Path::new(&args[0]);
    let archive = WeightArchive::open_shard(
        file.parent().context("missing checkpoint directory")?,
        file.file_name()
            .and_then(|s| s.to_str())
            .context("invalid checkpoint file name")?,
    )?;
    let [q, k, v] = [1, 2, 3].map(|i| {
        Matrix::load(
            &gpu,
            &archive,
            args[i].to_str().context("invalid projection prefix")?,
        )
    });
    let (q, k, v) = (q?, k?, v?);
    let input_width = q.dimensions().0;
    let mut cases = Vec::new();
    let mut passed = true;
    for &rows in sizes {
        let x = gpu.upload(
            &(0..rows * input_width)
                .map(|i| {
                    let value = if i / input_width == rows - 1 && rows > 2 {
                        0.
                    } else {
                        ((i * 199 + (i / 59) * 41) % 509) as f32 / 256. - 1.
                    };
                    bf16::from_f32(value).to_bits()
                })
                .collect::<Vec<_>>(),
        )?;
        let separate = || {
            Ok::<_, anyhow::Error>([
                q.forward(&gpu, &x, rows)?,
                k.forward(&gpu, &x, rows)?,
                v.forward(&gpu, &x, rows)?,
            ])
        };
        let shared = || Matrix::forward_many(&gpu, &x, rows, [&q, &k, &v]);
        let first = separate()?;
        let candidate = shared()?;
        let mut mismatches = 0;
        let mut words = 0;
        for (first, candidate) in first.iter().zip(&candidate) {
            let (a, b) = (gpu.download(first)?, gpu.download(candidate)?);
            mismatches += a.iter().zip(&b).filter(|(a, b)| a != b).count();
            words += a.len();
        }
        passed &= mismatches == 0;
        // Warm up both allocation shapes before interleaving the timing samples.
        for _ in 0..3 {
            separate()?;
            shared()?;
        }
        gpu.synchronize()?;
        let mut times = [vec![], vec![], vec![]];
        for trial in 0..9 {
            let order = if trial % 2 == 0 { [0, 1, 2] } else { [2, 1, 0] };
            for arm in order {
                times[arm].push(gpu.elapsed_ms(|| {
                    let result = if arm == 1 { shared()? } else { separate()? };
                    std::hint::black_box(result);
                    Ok(())
                })?);
            }
        }
        cases.push(json!({
            "rows": rows,
            "values": words,
            "mismatches": mismatches,
            "control_a_ms": times[0],
            "shared_ms": times[1],
            "control_b_ms": times[2],
        }));
    }
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({
            "passed": passed,
            "widths": [input_width, q.dimensions().1, k.dimensions().1, v.dimensions().1],
            "cases": cases,
        }),
    )?;
    Ok(())
}
