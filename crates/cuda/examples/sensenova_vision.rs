use ampweave_core::{
    model::SnapshotSeal,
    qwen_hybrid::{TextPack, vision::Layout},
};
use ampweave_cuda::native::{Gpu, qwen_hybrid::vision::Encoder};
use anyhow::{Context, Result, ensure};
use half::f16;
use std::{io::Read, path::Path, time::Instant};

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    ensure!(
        args.len() == 2 || (args.len() == 3 && args[2] == "--reference-stdin"),
        "expected model directory, snapshot seal, and optional --reference-stdin"
    );
    let compare = args.len() == 3;
    let path = Path::new(&args[0]);
    let seal = SnapshotSeal::read(Path::new(&args[1]))?;
    ensure!(
        seal.sha256.contains_key("preprocessor_config.json"),
        "expected sealed processor"
    );
    let pack = TextPack::open(path, Some(&seal))?;
    let layout = Layout::inspect(&pack, path)?;
    let width = 256;
    let height = 256;
    let pixels = (0..height)
        .flat_map(|y| {
            (0..width).flat_map(move |x| {
                [
                    (13 * x + 7 * y) as u8,
                    (3 * x + 17 * y) as u8,
                    (x ^ y) as u8,
                ]
            })
        })
        .collect();
    let a = layout.processor.prepare_rgb8(width, height, pixels)?;
    let b = layout
        .processor
        .prepare_rgb8(384, 256, vec![97; 384 * 256 * 3])?;
    let output_width = pack.config.hidden_size;
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES").context("use a normally admitted GPU")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected an admitted GPU UUID"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    let encoder = Encoder::load(&gpu, &pack.weights, layout)?;
    let mut elapsed = Vec::new();
    let mut outputs = Vec::new();
    for image in [&a, &a, &b] {
        let start = Instant::now();
        let encoded = encoder.encode(&gpu, image)?;
        let words = gpu.download(&encoded)?;
        ensure!(
            words.len() == image.text_tokens * output_width
                && words.iter().all(|&w| f16::from_bits(w).is_finite())
                && words.iter().any(|&w| f16::from_bits(w).to_f32().abs() > 0.),
            "invalid encoded vision state"
        );
        elapsed.push(start.elapsed().as_secs_f64() * 1000.);
        outputs.push(words);
    }
    ensure!(outputs[0] == outputs[1], "repeated image embeddings differ");
    let mut reference = "null".to_owned();
    if compare {
        let mut bytes = vec![0u8; 4 * outputs[0].len()];
        std::io::stdin().read_exact(&mut bytes)?;
        let (mut target2, mut error2, mut got2, mut dot) = (0., 0., 0., 0.);
        for (b, &w) in bytes.chunks_exact(4).zip(&outputs[0]) {
            let target = f32::from_le_bytes(b.try_into()?) as f64;
            let got = f16::from_bits(w).to_f64();
            ensure!(target.is_finite(), "invalid reference vision embedding");
            target2 += target * target;
            error2 += (got - target).powi(2);
            got2 += got * got;
            dot += got * target;
        }
        ensure!(target2 > 0. && got2 > 0., "zero vision embedding");
        reference = format!(
            r#"{{"rms_relative":{},"cosine":{}}}"#,
            (error2 / target2).sqrt(),
            dot / (got2 * target2).sqrt()
        );
    }
    println!(
        r#"{{"text_tokens":[{},{}],"width":{},"repeat_exact":true,"encode_ms":{:?},"reference":{}}}"#,
        a.text_tokens, b.text_tokens, output_width, elapsed, reference
    );
    Ok(())
}
