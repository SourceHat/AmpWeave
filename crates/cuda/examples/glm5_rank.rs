//! Compare consecutive resident GLM5 layers with and without rank boundaries.
use ampweave_core::{ampweave::PAGE, glm5::Checkpoint};
use ampweave_cuda::native::{
    Gpu,
    glm5::{
        edge::{Embedding, Output},
        rank::{Limits, Rank, Sequence},
        sparse::Precision,
    },
};
use anyhow::{Context, Result, ensure};
use std::{
    collections::HashSet,
    env,
    io::{self, Read, Write},
    ops::Range,
    path::Path,
    sync::mpsc,
    thread,
    time::Instant,
};

enum Values {
    Tokens(Vec<u32>),
    Residual(Vec<f32>),
}

impl Values {
    fn slice(&self, range: Range<usize>, width: usize) -> Self {
        match self {
            Self::Tokens(ids) => Self::Tokens(ids[range].to_vec()),
            Self::Residual(x) => Self::Residual(x[range.start * width..range.end * width].to_vec()),
        }
    }
}

struct Batch {
    value: Values,
    base: usize,
    rows: usize,
    trace: bool,
}

type Trace = Vec<(usize, Vec<f32>)>;
type Reply = Result<(Vec<f32>, Trace)>;

fn relative_rms(a: &[f32], b: &[f32]) -> Result<f64> {
    ensure!(a.len() == b.len(), "mismatched GLM5 trace lengths");
    let (sum, signal) = a.iter().zip(b).fold((0., 0.), |(err, sig), (&a, &b)| {
        (
            err + (f64::from(a) - f64::from(b)).powi(2),
            sig + f64::from(b).powi(2),
        )
    });
    Ok((sum / signal.max(1e-30)).sqrt())
}

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let [model, first, layers, rows, stages, options @ ..] = args.as_slice() else {
        anyhow::bail!("expected MODEL FIRST_LAYER LAYERS ROWS STAGES [OPTIONS]");
    };
    let (first, layers, rows, stages): (usize, usize, usize, usize) = (
        first.parse()?,
        layers.parse()?,
        rows.parse()?,
        stages.parse()?,
    );
    let mut tokens = false;
    let mut kv = PAGE;
    let mut slots = 1;
    let mut batch_rows = rows;
    let mut trace = false;
    let mut packed_projections = true;
    let mut full_reduction = false;
    let mut cache_precision = Precision::Q8;
    for option in options {
        if option == "--tokens" {
            tokens = true;
        } else if let Some(s) = option.strip_prefix("--kv-tokens=") {
            kv = s.parse()?;
        } else if let Some(s) = option.strip_prefix("--slots=") {
            slots = s.parse()?;
        } else if let Some(s) = option.strip_prefix("--batch-rows=") {
            batch_rows = s.parse()?;
        } else if option == "--trace-layers" {
            trace = true;
        } else if option == "--eager-projections" {
            packed_projections = false;
        } else if option == "--full-fp32-reduction" {
            full_reduction = true;
        } else if option == "--fp16-kv" {
            cache_precision = Precision::Fp16;
        } else {
            anyhow::bail!("unrecognized GLM5 rank probe option");
        }
    }
    let pack = Checkpoint::open(Path::new(model))?;
    ensure!(
        (4..=64).contains(&rows)
            && (1..=8).contains(&stages)
            && layers >= stages
            && batch_rows >= rows
            && first
                .checked_add(layers)
                .is_some_and(|e| e <= pack.text.num_hidden_layers),
        "invalid GLM5 rank probe dimensions"
    );
    let visible = env::var("CUDA_VISIBLE_DEVICES").context("Meshify GPU UUIDs are required")?;
    let uuids = visible.split(',').collect::<Vec<_>>();
    ensure!(
        stages <= uuids.len()
            && uuids.iter().all(|s| s.starts_with("GPU-"))
            && uuids.iter().collect::<HashSet<_>>().len() == uuids.len(),
        "invalid GLM5 rank UUIDs"
    );
    let width = pack.text.hidden_size * pack.text.hc_mult;
    let vocab = pack.text.vocab_size;
    let mut input = vec![0; (if tokens { rows } else { width * rows }) * 4];
    io::stdin().read_exact(&mut input)?;
    ensure!(io::stdin().read(&mut [0])? == 0, "excess GLM5 rank input");
    let input = if tokens {
        Values::Tokens(
            input
                .chunks_exact(4)
                .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
                .collect(),
        )
    } else {
        Values::Residual(
            input
                .chunks_exact(4)
                .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                .collect(),
        )
    };
    let limits = Limits {
        batch_rows,
        recurrent_slots: slots,
        page_tokens: kv,
        cache_precision,
        packed_projections,
    };
    let start = Instant::now();
    let (whole, split, scratch, residency, prefill_ms, append_ms, load_ms, deviations) =
        thread::scope(|scope| -> Result<_> {
            let mut workers = Vec::new();
            for (i, uuid) in uuids.iter().take(stages).enumerate() {
                let (tx, rx) = mpsc::sync_channel::<Batch>(1);
                let (done, next) = mpsc::sync_channel::<Reply>(1);
                let (ready, status) = mpsc::sync_channel(1);
                let range = (first + i * layers / stages)..(first + (i + 1) * layers / stages);
                let pack = &pack;
                scope.spawn(move || {
                    let loaded = (|| -> Result<_> {
                        let gpu = Gpu::open_ampweave(uuid)?;
                        gpu.full_precision_reduction(full_reduction)?;
                        let before = gpu.memory()?.0;
                        let input = if tokens && i == 0 {
                            Some(Embedding::load(&gpu, pack)?)
                        } else {
                            None
                        };
                        let output = if tokens && i == stages - 1 {
                            let head = Output::load(&gpu, pack)?;
                            let tmp = head.workspace(&gpu, 1)?;
                            Some((head, tmp, gpu.zeros(vocab)?))
                        } else {
                            None
                        };
                        let rank = Rank::load(&gpu, pack, range, limits)?;
                        gpu.synchronize()?;
                        let after = gpu.memory()?.0;
                        Ok((gpu, rank, input, output, before.saturating_sub(after)))
                    })();
                    let (gpu, mut rank, input, mut output, residency) = match loaded {
                        Ok(loaded) => loaded,
                        Err(e) => {
                            let _ = ready.send(Err(e));
                            return;
                        }
                    };
                    if ready.send(Ok((rank.workspace_count(), residency))).is_err() {
                        return;
                    }
                    for batch in rx {
                        let result = (|| -> Result<_> {
                            let mut value = match batch.value {
                                Values::Tokens(ids) => {
                                    let table = input
                                        .as_ref()
                                        .context("token data reached a non-input rank")?;
                                    let mut x = gpu.zeros(ids.len() * width)?;
                                    table.expand(&gpu, &ids, &mut x)?;
                                    x
                                }
                                Values::Residual(data) => gpu.upload(&data)?,
                            };
                            let plan = [Sequence {
                                pages: &[0],
                                base: batch.base,
                                rows: batch.rows,
                                slot: 0,
                                reset: batch.base == 0,
                                checkpoints: None,
                            }];
                            let states = if batch.trace {
                                rank.trace_last_row(&gpu, &mut value, &plan)?
                            } else {
                                rank.forward(&gpu, &mut value, &plan)?;
                                Vec::new()
                            };
                            let out = if let Some((head, work, logits)) = &mut output {
                                head.score(&gpu, work, &value, &[(batch.rows - 1) as u32], logits)?;
                                gpu.download(logits)?
                            } else {
                                gpu.download(&value)?
                            };
                            Ok((out, states))
                        })();
                        let failed = result.is_err();
                        if done.send(result).is_err() || failed {
                            return;
                        }
                    }
                });
                workers.push((tx, next, status));
            }
            let mut scratch = Vec::new();
            let mut residency = Vec::new();
            for (_, _, status) in &workers {
                let (arenas, bytes) = status.recv().context("rank exited during load")??;
                scratch.push(arenas);
                residency.push(bytes);
            }
            let load_ms = start.elapsed().as_secs_f64() * 1000.;
            let drive = |mut value: Values, base, rows, trace| -> Result<_> {
                let mut history = Vec::new();
                for (rank, (tx, next, _)) in workers.iter().enumerate() {
                    tx.send(Batch {
                        value,
                        base,
                        rows,
                        trace,
                    })
                    .ok()
                    .with_context(|| format!("rank {rank} is closed"))?;
                    let (next_value, states) = next
                        .recv()
                        .with_context(|| format!("rank {rank} exited"))??;
                    history.extend(states);
                    value = Values::Residual(next_value);
                }
                match value {
                    Values::Residual(x) => Ok((x, history)),
                    Values::Tokens(_) => anyhow::bail!("no GLM5 output rank"),
                }
            };
            let begin = Instant::now();
            let (whole, cold_states) = drive(input.slice(0..rows, width), 0, rows, trace)?;
            let prefill = begin.elapsed().as_secs_f64() * 1000.;
            let before = rows - 1;
            let (mut prefix, _) = drive(input.slice(0..before, width), 0, before, false)?;
            let begin = Instant::now();
            let (append_hidden, append_states) =
                drive(input.slice(before..rows, width), before, 1, trace)?;
            if tokens {
                prefix = append_hidden;
            } else {
                prefix.extend(append_hidden);
            }
            let append = begin.elapsed().as_secs_f64() * 1000.;
            let deviations = cold_states
                .into_iter()
                .zip(append_states)
                .map(|((i, cold), (j, appended))| {
                    ensure!(i == j, "mismatched GLM5 trace indices");
                    Ok((i, relative_rms(&cold, &appended)?))
                })
                .collect::<Result<Vec<_>>>()?;
            Ok((
                whole, prefix, scratch, residency, prefill, append, load_ms, deviations,
            ))
        })?;
    ensure!(
        whole.iter().chain(&split).all(|x| x.is_finite()),
        "non-finite rank output"
    );
    let mut out = io::stdout().lock();
    writeln!(out, "{load_ms} {prefill_ms} {append_ms}")?;
    for (arenas, bytes) in scratch.into_iter().zip(residency) {
        writeln!(out, "{arenas} {bytes}")?;
    }
    for (layer, deviation) in deviations {
        writeln!(out, "{layer} {deviation}")?;
    }
    for v in whole.into_iter().chain(split) {
        out.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}
