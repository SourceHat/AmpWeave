//! Original Wan UMT5 encoder, with synthetic outputs sent through a private pipe.
use ampweave_core::{
    model::Dtype,
    wan::{Compute, Umt5Xxl},
};
use ampweave_cuda::native::{Gpu, wan::TextEncoder};
use anyhow::{Context, Result, ensure};
use std::{env, io::Write, path::Path};

fn main() -> Result<()> {
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some()
            && device.starts_with("GPU-")
            && !device.contains(','),
        "expected one managed GPU"
    );
    let file = env::args_os()
        .nth(1)
        .context("expected a UMT5 checkpoint")?;
    let model = Umt5Xxl::open(Path::new(&file))?;
    let compute = if model.dtype == Dtype::Bf16 {
        Compute::Bf16
    } else {
        Compute::Fp16
    };
    let prompts = [
        String::new(),
        "A red boat, then a red boat.".into(),
        "  \u{7ea2}\u{8272}\u{5c0f}\u{8239}  caf\u{e9}\t\u{1f682}\n".repeat(8),
    ];
    let shapes = prompts
        .iter()
        .map(|text| {
            let p = model.tokenize(text)?;
            Ok((
                p.ids.len() * Umt5Xxl::HIDDEN,
                p.output_rows * Umt5Xxl::HIDDEN,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let gpu = Gpu::open_ampweave(&device)?;
    gpu.full_precision_reduction(true)?;
    let encoder = TextEncoder::load(&gpu, model)?;
    let mut pipe = std::io::BufWriter::new(std::io::stdout().lock());
    for (text, (live, all)) in prompts.iter().zip(shapes) {
        let output = gpu.download(&encoder.encode_as(&gpu, text, compute)?)?;
        ensure!(
            output.len() == all && output[live..].iter().all(|x| *x == 0),
            "invalid UMT5 padding"
        );
        for word in &output[..live] {
            pipe.write_all(&word.to_le_bytes())?;
        }
    }
    pipe.flush()?;
    Ok(())
}
