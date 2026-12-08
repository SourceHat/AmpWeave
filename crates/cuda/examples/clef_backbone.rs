//! Compare FP32 reference rows supplied over stdin without retaining activations.
use ampweave_core::gguf::{Archive, clef::Layout};
use ampweave_cuda::native::{Gpu, qwen_hybrid::clef::Runner};
use anyhow::{Context, Result, ensure};
use std::{
    io::{self, Read},
    path::PathBuf,
};

const POSITIONS: [usize; 4] = [0, 16, 63, 95];
const TOKENS: usize = 96;

fn main() -> Result<()> {
    let path = PathBuf::from(std::env::args_os().nth(1).context("missing Clef GGUF")?);
    let ids = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        ids.starts_with("GPU-") && !ids.contains(','),
        "expected one admitted GPU"
    );
    let pack = Archive::open(&path)?;
    let layout = Layout::read(&pack)?;
    let width = layout.text.hidden_size;
    let blocks = layout.text.num_hidden_layers;
    let mut source = io::stdin().lock();
    let mut header = [0; 8];
    source.read_exact(&mut header)?;
    ensure!(
        u32::from_le_bytes(header[..4].try_into().unwrap()) as usize == width
            && u32::from_le_bytes(header[4..].try_into().unwrap()) as usize == blocks + 1,
        "Clef reference geometry mismatch"
    );
    let gpu = Gpu::open_ampweave(&ids)?;
    let mut runner = Runner::load(gpu, pack, layout, 262_144, 1024, Some(38 << 30))?;
    let ids = (0..TOKENS)
        .map(|i| (100 + 53 * i % 971) as u32)
        .collect::<Vec<_>>();
    let rows = runner.probe_backbone(&ids, &POSITIONS)?;
    let mut bytes = vec![0; 4 * width * POSITIONS.len()];
    let mut report = Vec::new();
    for (stage, rows) in rows.iter().enumerate() {
        source.read_exact(&mut bytes)?;
        let mut out = Vec::new();
        for (observed, reference) in rows.chunks_exact(width).zip(bytes.chunks_exact(width * 4)) {
            let (mut error, mut signal) = (0., 0.);
            let (mut dot, mut actual_norm) = (0., 0.);
            for (&a, b) in observed.iter().zip(reference.chunks_exact(4)) {
                let a = f64::from(a);
                let b = f64::from(f32::from_le_bytes(b.try_into().unwrap()));
                ensure!(
                    a.is_finite() && b.is_finite(),
                    "Clef trace has nonfinite values"
                );
                error += (a - b) * (a - b);
                signal += b * b;
                dot += a * b;
                actual_norm += a * a;
            }
            out.push(format!(
                r#"{{"relative_rms":{},"cosine":{}}}"#,
                (error / signal.max(1e-20)).sqrt(),
                dot / (signal * actual_norm).max(1e-20).sqrt(),
            ));
        }
        report.push(format!(r#"{{"stage":{stage},"rows":[{}]}}"#, out.join(",")));
    }
    ensure!(source.read(&mut [0u8; 1])? == 0, "extra Clef trace data");
    println!(
        r#"{{"rows":{POSITIONS:?},"layers":{blocks},"trace":[{}]}}"#,
        report.join(",")
    );
    Ok(())
}
