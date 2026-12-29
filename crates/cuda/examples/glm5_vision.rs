use ampweave_core::glm5::{Checkpoint, vision::Layout};
use ampweave_cuda::native::{Gpu, glm5::vision::Encoder};
use anyhow::{Context, Result, ensure};
use half::f16;
use std::{io::Read, path::Path, time::Instant};

fn main() -> Result<()> {
    let model = std::env::args()
        .nth(1)
        .context("expected model directory")?;
    let root = Path::new(&model);
    let checkpoint = Checkpoint::open(root)?;
    let layout = Layout::inspect(root, &checkpoint)?;
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES").context("select a GPU UUID")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one GPU UUID"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    gpu.full_precision_reduction(true)?;
    let encoder = Encoder::load(&gpu, &checkpoint, &layout)?;
    // Compare against the optional host encoder without Python or external inputs.
    let host = if std::env::args().nth(2).as_deref() == Some("--compare-host") {
        use ampweave_core::vision_cpu::{Encoder as HostEncoder, Glm};
        use ampweave_cuda::native::exl3::PackedLinear;
        let tower = Glm::load(&checkpoint.weights, &layout, |name, input, output| {
            let weight = PackedLinear::load(&gpu, &checkpoint.weights, name, input, output)?;
            let mut dense = gpu.zeros(input * output)?;
            weight.reconstruct(&gpu, &mut dense, 0..output)?;
            gpu.download(&dense)
        })?;
        Some(HostEncoder::new(tower, 4)?)
    } else {
        None
    };
    let width = layout.config.out_hidden_size;
    let mut reports = Vec::new();
    for (w, h) in [(140, 112), (186, 140)] {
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
        let image = layout.processor.prepare_rgb8(w, h, pixels)?;
        let bytes = if let Some(host) = &host {
            let mut copy = image.clone();
            host.encode(std::slice::from_mut(&mut copy))?;
            let values = copy.embeddings.context("missing host embeddings")?;
            ensure!(values.len() == image.tokens * width);
            values
                .into_iter()
                .flat_map(|x| f16::from_bits(x).to_f32().to_le_bytes())
                .collect()
        } else {
            let mut bytes = vec![0; 4 * image.tokens * width];
            std::io::stdin().read_exact(&mut bytes)?;
            bytes
        };
        let start = Instant::now();
        let encoded = gpu.download(&encoder.encode(&gpu, &image, usize::MAX)?)?;
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        let second = gpu.download(&encoder.encode(&gpu, &image, usize::MAX)?)?;
        ensure!(
            encoded.len() == image.tokens * width,
            "invalid GLM5 vision output shape"
        );
        let mut deltas = [0.; 4];
        for (got, expected) in encoded.iter().zip(bytes.chunks_exact(4)) {
            let actual = f16::from_bits(*got).to_f64();
            let target = f32::from_le_bytes(expected.try_into()?) as f64;
            ensure!(
                actual.is_finite() && target.is_finite(),
                "non-finite GLM5 image output"
            );
            deltas[0] += (actual - target).powi(2);
            deltas[1] += target * target;
            deltas[2] += actual * actual;
            deltas[3] += actual * target;
        }
        ensure!(
            deltas[1] > 0. && deltas[2] > 0.,
            "empty GLM5 image embedding"
        );
        reports.push(format!(
            r#"{{"tokens":{},"repeat_exact":{},"relative_rms":{},"cosine":{},"encode_ms":{}}}"#,
            image.tokens,
            encoded == second,
            (deltas[0] / deltas[1]).sqrt(),
            deltas[3] / (deltas[1] * deltas[2]).sqrt(),
            elapsed,
        ));
    }
    println!(r#"{{"images":[{}],"width":{width}}}"#, reports.join(","));
    Ok(())
}
