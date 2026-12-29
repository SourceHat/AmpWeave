//! Compare complete MiMo-ViT embeddings with a reference over an in-memory pipe.
use ampweave_core::mimo::{Checkpoint, vision::Layout};
use ampweave_cuda::native::{Gpu, mimo::vision::Encoder};
use anyhow::{Context, Result, ensure};
use half::f16;
use std::{io::Read, path::Path, time::Instant};

fn main() -> Result<()> {
    let dir = std::env::args()
        .nth(1)
        .context("supply a MiMo checkpoint")?;
    let path = Path::new(&dir);
    let compare_host = std::env::args().nth(2).as_deref() == Some("--compare-host");
    let (weights, layout) = if compare_host {
        let w = ampweave_core::model::WeightArchive::open(path)?;
        let cfg: serde_json::Value =
            serde_json::from_reader(std::fs::File::open(path.join("config.json"))?)?;
        let layout = Layout::inspect_weights(
            path,
            &w,
            serde_json::from_value(cfg["hidden_size"].clone())?,
            serde_json::from_value(cfg["vocab_size"].clone())?,
        )?;
        (w, layout)
    } else {
        let pack = Checkpoint::open(path)?;
        let layout = Layout::inspect(path, &pack)?;
        (pack.weights, layout)
    };
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one admitted GPU"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    gpu.full_precision_reduction(true)?;
    let encoder = Encoder::load_weights(&gpu, &weights, &layout)?;
    let host = if compare_host {
        use ampweave_core::vision_cpu::{Encoder as Host, Mimo};
        Some(Host::new(Mimo::load(&weights, &layout)?, 4)?)
    } else {
        None
    };
    let width = layout.config.out_hidden_size;
    let mut reports = Vec::new();
    for (w, h) in [(320, 192), (192, 320)] {
        let pixels = (0..h)
            .flat_map(|y| {
                (0..w).flat_map(move |x| {
                    [
                        (13 * x + 7 * y) as u8,
                        (3 * x + 17 * y) as u8,
                        (x ^ y) as u8,
                    ]
                })
            })
            .collect();
        let pixels = layout.processor.prepare_rgb8(w, h, pixels)?;
        let image = ampweave_core::ampweave::vision::ImageInput {
            embeddings: None,
            patches: pixels.patches,
            patch_rows: pixels.grid[1],
            patch_cols: pixels.grid[2],
            tokens: pixels.text_tokens,
            first_token: 0,
            digest: [0; 32],
        };
        let length = image.tokens * width;
        let expected = if let Some(host) = &host {
            let mut copy = image.clone();
            host.encode(std::slice::from_mut(&mut copy))?;
            let words = copy.embeddings.context("missing host image embeddings")?;
            ensure!(words.len() == length);
            words
                .into_iter()
                .flat_map(|v| f16::from_bits(v).to_f32().to_le_bytes())
                .collect()
        } else {
            let mut bytes = vec![0; length * 4];
            std::io::stdin().read_exact(&mut bytes)?;
            bytes
        };
        let start = Instant::now();
        let actual = gpu.download(&encoder.encode(&gpu, &image, usize::MAX)?)?;
        let encode_ms = start.elapsed().as_secs_f64() * 1000.;
        let repeat = gpu.download(&encoder.encode(&gpu, &image, usize::MAX)?)?;
        ensure!(actual.len() == length, "invalid MiMo image embedding span");
        let (mut error, mut left, mut right, mut dot) = (0., 0., 0., 0.);
        for (&v, target) in actual.iter().zip(expected.chunks_exact(4)) {
            let a = f16::from_bits(v).to_f64();
            let b = f32::from_le_bytes(target.try_into()?) as f64;
            ensure!(
                a.is_finite() && b.is_finite(),
                "non-finite MiMo vision output"
            );
            error += (a - b).powi(2);
            left += a * a;
            right += b * b;
            dot += a * b;
        }
        ensure!(left > 0. && right > 0., "empty MiMo image embedding");
        if compare_host {
            ensure!(
                actual == repeat && (error / right).sqrt() < 0.02,
                "MiMo host/device parity failure: relative RMS {}",
                (error / right).sqrt()
            );
        }
        reports.push(format!(
            r#"{{"tokens":{},"repeat_exact":{},"relative_rms":{},"cosine":{},"encode_ms":{encode_ms}}}"#,
            image.tokens, actual == repeat, (error / right).sqrt(), dot / (left * right).sqrt()
        ));
    }
    println!(r#"{{"images":[{}],"width":{width}}}"#, reports.join(","));
    Ok(())
}
