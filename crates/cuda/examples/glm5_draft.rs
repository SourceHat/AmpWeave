//! Exercise the draft block with the original weights and the real Q8 cache.
use ampweave_core::{
    ampweave::PAGE,
    glm5::{Checkpoint, draft::Pack},
};
use ampweave_cuda::native::{
    Gpu,
    glm5::{
        draft::Block,
        edge::{Embedding, Output, OutputWorkspace},
        sparse::{Batch, Precision, Sequence},
    },
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use half::f16;
use std::{path::PathBuf, time::Instant};

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .context("supply a GLM5 model directory")?;
    let edge = std::env::args_os()
        .nth(2)
        .is_some_and(|v| v == "--shared-edge");
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES").context("admitted GPU UUID is required")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one admitted GPU UUID"
    );
    let main = Checkpoint::open(&path)?;
    let draft = Pack::open(&path, &main)?;
    let h = draft.text().hidden_size;
    let rows = 18;
    let mut seed: u32 = 0x1337_8020;
    let mut samples = || -> Vec<u16> {
        (0..rows * h)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                f16::from_f32(((seed >> 16) as i16) as f32 / 65536.0).to_bits()
            })
            .collect()
    };
    let embed = samples();
    let hidden = samples();
    let device = Gpu::open_ampweave(&uuid)?;
    device.full_precision_reduction(true)?;
    let before = device.memory()?.0;
    let started = Instant::now();
    let vocab = main.text.vocab_size;
    let ids = (0..rows as u32)
        .map(|p| (123 + 17 * p) % vocab as u32)
        .collect::<Vec<_>>();
    let mut head = edge
        .then(|| -> Result<_> {
            let output = Output::load(&device, &main)?;
            let work = output.workspace(&device, rows)?;
            let scores = device.zeros(rows * vocab)?;
            Ok((output, work, scores))
        })
        .transpose()?;
    let block = Block::load(&device, &draft)?;
    let mut work = block.workspace(&device, rows)?;
    let mut cache = block.cache(&device, PAGE, 1, Precision::Q8)?;
    let (input, embed) = if edge {
        let table = Embedding::load(&device, &main)?;
        let mut input = device.zeros(rows * h)?;
        table.lookup(&device, &ids, &mut input)?;
        let values = device.download(&input)?;
        (input, values)
    } else {
        (device.upload(&embed)?, embed)
    };
    let state = device.upload(&hidden)?;
    device.synchronize()?;
    let used = before.saturating_sub(device.memory()?.0);
    let load_ms = started.elapsed().as_secs_f64() * 1000.;
    let make = |base, rows| {
        Batch::new(
            &device,
            PAGE,
            &[Sequence {
                pages: &[0],
                base,
                rows,
                slot: 0,
                reset: base == 0,
            }],
        )
    };
    let sequence = make(0, rows)?;
    let score = |head: &mut Option<(Output, OutputWorkspace, CudaSlice<f32>)>,
                 value: &CudaSlice<u16>,
                 rows|
     -> Result<Option<Vec<f32>>> {
        let Some((output, work, logits)) = head else {
            return Ok(None);
        };
        output.score_normalized(&device, work, value, logits, rows)?;
        let scores = device.download(logits)?;
        Ok(Some(scores[(rows - 1) * vocab..rows * vocab].to_vec()))
    };
    let cold = block.forward(&device, &mut work, &mut cache, &input, &state, &sequence)?;
    let cold_logits = score(&mut head, cold, rows)?;
    let cold = device.download(cold)?;
    let prefix = make(0, rows - 1)?;
    block.cache_only(&device, &mut work, &mut cache, &input, &state, &prefix)?;
    let tail = make(rows - 1, 1)?;
    let suffix = (rows - 1) * h;
    let start = Instant::now();
    let append = block.forward(
        &device,
        &mut work,
        &mut cache,
        &device.upload(&embed[suffix..])?,
        &device.upload(&hidden[suffix..])?,
        &tail,
    )?;
    let append_logits = score(&mut head, append, 1)?;
    let append = device.download(append)?;
    let step_ms = start.elapsed().as_secs_f64() * 1000.;
    let (deviation, signal) = cold[suffix..suffix + h].iter().zip(&append[..h]).fold(
        (0.0, 0.0),
        |(d, total), (&a, &b)| {
            let (a, b) = (
                f64::from(f16::from_bits(a).to_f32()),
                f64::from(f16::from_bits(b).to_f32()),
            );
            (d + (a - b).powi(2), total + a * a)
        },
    );
    let error = (deviation / signal.max(1e-25)).sqrt();
    let (logit_error, same_greedy) = match (cold_logits, append_logits) {
        (Some(a), Some(b)) => {
            let top = |x: &[f32]| {
                x.iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(k, _)| k)
            };
            let (dist, norm) = a.iter().zip(&b).fold((0., 0.), |(d, s), (&x, &y)| {
                (
                    d + (f64::from(x) - f64::from(y)).powi(2),
                    s + f64::from(x).powi(2),
                )
            });
            (Some((dist / norm.max(1e-25)).sqrt()), top(&a) == top(&b))
        }
        _ => (None, true),
    };
    let pass = error.is_finite()
        && error <= 0.01
        && signal > 0.0
        && same_greedy
        && logit_error.is_none_or(|v| v.is_finite() && v <= 0.01);
    let json_float = |x: Option<f64>| {
        x.filter(|v| v.is_finite())
            .map_or_else(|| "null".into(), |v| v.to_string())
    };
    let logits = json_float(logit_error);
    let error = json_float(Some(error));
    println!(
        "{{\"pass\":{pass},\"relative_rms\":{error},\"rows\":{rows},\"resident_bytes\":{used},\"load_ms\":{load_ms},\"step_ms\":{step_ms},\"shared_target_edge\":{edge},\"relative_logit_rms\":{logits},\"same_greedy\":{same_greedy}}}"
    );
    ensure!(
        pass,
        "GLM5 draft cache-only prefix differed from cold draft forward"
    );
    Ok(())
}
