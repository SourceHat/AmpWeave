//! Exercise the original vision tower using deterministic RGBA references.
use ampweave_core::qwen_hybrid::vision::Processor;
use ampweave_cuda::native::{Gpu, qwen3vl::VisionEncoder};
use anyhow::{Result, ensure};
use serde_json::json;
use std::{collections::BTreeMap, env, io, path::Path, time::Instant};

fn fixture(width: u32, height: u32, seed: u32, api: bool) -> Vec<u8> {
    (0..height)
        .flat_map(|y| {
            (0..width).flat_map(move |x| {
                if api {
                    [
                        (3 * x + y + seed) as u8,
                        (x + 5 * y + 2 * seed) as u8,
                        (2 * x + y + 3 * seed) as u8,
                        255,
                    ]
                } else {
                    [
                        (13 * x + 5 * y + seed) as u8,
                        (7 * x + 11 * y + 3 * seed) as u8,
                        (3 * x + 19 * y + 5 * seed) as u8,
                        (x + 2 * y + 7 * seed) as u8,
                    ]
                }
            })
        })
        .collect()
}

fn patches(
    encoder: &VisionEncoder,
    processor: &Processor,
    images: &[(u32, u32, u32)],
    api: bool,
) -> Result<(Vec<u16>, Vec<[usize; 3]>)> {
    let mut words = Vec::new();
    let mut grids = Vec::new();
    for &(width, height, seed) in images {
        let input = fixture(width, height, seed, api);
        let image = encoder
            .layout()
            .prepare_rgba8(processor, width, height, input)?;
        grids.push(image.grid);
        words.extend(image.patches);
    }
    Ok((words, grids))
}

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    ensure!(
        args.len() >= 2,
        "expected VISION_CHECKPOINT PROCESSOR_CONFIG [--reference-flash] [--api-geometry]"
    );
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        device.starts_with("GPU-") && !device.contains(','),
        "expected one managed GPU"
    );
    let uses = |flag: &str| args[2..].iter().any(|arg| arg == flag);
    let mut gpu = Gpu::open_ampweave(&device)?;
    gpu.full_precision_reduction(true)?;
    gpu.set_reference_image_attention(uses("--reference-flash"))?;
    let t = Instant::now();
    let encoder = VisionEncoder::load(&gpu, Path::new(&args[0]))?;
    let processor = encoder.layout().processor(Path::new(&args[1]))?;
    let loaded_s = t.elapsed().as_secs_f64();
    let mut cases = Vec::new();
    let api = uses("--api-geometry");
    let cases_to_run = if api {
        vec![vec![(1024, 1024, 19), (1280, 832, 41)]]
    } else {
        vec![vec![(256, 256, 37)], vec![(320, 256, 13), (256, 288, 29)]]
    };
    for images in cases_to_run {
        let (words, grids) = patches(&encoder, &processor, &images, api)?;
        let input = gpu.upload(&words)?;
        let raw = words
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        let features =
            |output: ampweave_cuda::native::qwen3vl::VisionOutput| -> Result<Vec<Vec<u16>>> {
                std::iter::once(output.embeddings)
                    .chain(output.deepstack)
                    .map(|p| gpu.download(&p))
                    .collect()
            };
        let t = Instant::now();
        let values = features(encoder.encode(&gpu, &input, &grids)?)?;
        let elapsed = t.elapsed().as_secs_f64();
        let repeat = features(encoder.encode(&gpu, &input, &grids)?)?;
        let mut trace = BTreeMap::new();
        let rows = grids.iter().map(|[t, h, w]| t * h * w).sum::<usize>();
        let probes = [0, 1, 2, 3, rows / 3, rows / 2, rows - 2, rows - 1];
        encoder.encode_observed(&gpu, &input, &grids, |layer, point, plane, width| {
            let all = gpu.download(plane)?;
            let sampled = probes
                .iter()
                .flat_map(|&i| all[i * width..(i + 1) * width].iter().copied())
                .collect::<Vec<_>>();
            let key = match (layer, point) {
                (Some(layer), "block") => format!("block{layer}"),
                _ => point.to_owned(),
            };
            trace.insert(key, sampled);
            Ok(())
        })?;
        let isolated = if images.len() == 2 {
            let mut changed = images.clone();
            changed[1].2 += 101;
            let (replace, updated_grids) = patches(&encoder, &processor, &changed, api)?;
            let changed =
                features(encoder.encode(&gpu, &gpu.upload(&replace)?, &updated_grids)?)?;
            let [t, h, w] = grids[0];
            let c = encoder.layout().config();
            let end = t * h * w / c.merge.pow(2) * c.out_hidden;
            values
                .iter()
                .zip(changed)
                .all(|(a, b)| a[..end] == b[..end] && a[end..] != b[end..])
        } else {
            true
        };
        cases.push(json!({
            "images": images, "grids": grids, "patch_digest": ampweave_core::sha256(&raw),
            "values":values, "repeat_exact":values==repeat, "frames_isolated":isolated,
            "elapsed_s":elapsed, "trace":trace, "trace_rows":probes,
        }));
    }
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({"loaded_s":loaded_s,"cases":cases}),
    )?;
    Ok(())
}
