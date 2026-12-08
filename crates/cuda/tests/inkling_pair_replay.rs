#![cfg(feature = "native")]

use ampweave_core::{
    ampweave::{Checkpoint, PAGE},
    gguf::Archive,
    model::SnapshotSeal,
    scheduler::{Batch, RequestId, ScoreRow, Work},
};
use ampweave_cuda::native::{Gpu, inkling::InklingRunner};
use anyhow::{Context, Result, ensure};
use std::{path::PathBuf, time::Instant};

#[derive(Clone, Copy)]
struct Pair {
    ids: [RequestId; 2],
    lengths: [usize; 2],
    first_pages: [u32; 2],
}

impl Pair {
    fn work(&self, lane: usize, start: usize, count: usize, prefill: bool) -> Work {
        let end = start + count;
        let first = self.first_pages[lane];
        Work {
            id: self.ids[lane],
            start_pos: start,
            tokens: (start..end)
                .map(|i| 17 + (i % 29) as u32 + 31 * lane as u32)
                .collect(),
            pages: (first..first + end.div_ceil(PAGE) as u32).collect(),
            logits: !prefill,
            prefill,
            save_state: false,
        }
    }

    fn prepare(&self, runner: &mut InklingRunner, replay: bool) -> Result<()> {
        runner.set_pair_decode_replay(replay)?;
        runner.schedule(&[], &[], &[])?;
        runner.schedule(&self.ids, &[], &[])?;
        for (lane, n) in self.lengths.into_iter().enumerate() {
            for base in (0..n).step_by(PAGE) {
                let batch = Batch {
                    epoch: 0,
                    items: vec![self.work(lane, base, PAGE.min(n - base), true)],
                };
                ensure!(runner.forward(&batch)?.is_empty());
            }
        }
        Ok(())
    }

    fn decode(&self, offset: usize, reverse: bool) -> Batch {
        let lanes = if reverse { [1, 0] } else { [0, 1] };
        Batch {
            epoch: offset as u64,
            items: lanes
                .into_iter()
                .map(|lane| self.work(lane, self.lengths[lane] + offset, 1, false))
                .collect(),
        }
    }
}

fn timed_pair(
    runner: &mut InklingRunner,
    pair: Pair,
    replay: bool,
) -> Result<(f64, f64, Vec<u32>)> {
    const STEPS: usize = 12;
    pair.prepare(runner, replay)?;
    let warm = Instant::now();
    for i in 0..2 {
        ensure!(runner.score(&pair.decode(i, false), true)?.len() == 2);
    }
    let warm_ms = warm.elapsed().as_secs_f64() * 1000.;
    ensure!(runner.has_pair_decode_replay() == replay);
    let mut tokens = Vec::with_capacity(2 * STEPS);
    let start = Instant::now();
    for i in 2..2 + STEPS {
        let batch = pair.decode(i, false);
        let picks = runner.score(&batch, true)?;
        ensure!(picks.len() == 2);
        for ((id, pick), work) in picks.into_iter().zip(&batch.items) {
            ensure!(id == work.id);
            let ScoreRow::Greedy(token) = pick else {
                anyhow::bail!("expected a device greedy token");
            };
            tokens.push(token);
        }
    }
    let ms_per_step = start.elapsed().as_secs_f64() * 1000. / STEPS as f64;
    Ok((ms_per_step, warm_ms, tokens))
}

#[test]
#[ignore = "requires an admitted CUDA GPU and a complete Inkling checkpoint"]
fn pair_replay_matches_eager_through_wrap_and_slot_reuse() -> Result<()> {
    let gpu = Gpu::open_ampweave(&std::env::var("CUDA_VISIBLE_DEVICES")?)?;
    let (mut runner, eos) = if let Some(file) = std::env::var_os("AMPWEAVE_GGUF_CHECKPOINT") {
        let archive = Archive::open(&PathBuf::from(file))?;
        let config = archive.inkling_config()?;
        let eos = config.eos_token_id;
        (
            InklingRunner::load_gguf(
                gpu,
                archive,
                config,
                2048,
                4096,
                2,
                256,
                Some(40_u64 << 30),
                true,
            )?,
            eos,
        )
    } else {
        let root =
            PathBuf::from(std::env::var_os("AMPWEAVE_CHECKPOINT").context("checkpoint path")?);
        let seal = SnapshotSeal::read(&root.join("snapshot.lock.json"))?;
        let model = Checkpoint::open(&root, &seal)?;
        let eos = model.config.eos_token_id;
        (
            InklingRunner::load(gpu, model, 2048, 4096, 2, 256, Some(32_u64 << 30))?,
            eos,
        )
    };
    runner.warmup(eos)?;
    let control = Pair {
        ids: [1, 2],
        lengths: [254, 1022],
        first_pages: [0, 2],
    };
    let candidate = Pair {
        ids: [3, 4],
        first_pages: [8, 10],
        ..control
    };
    control.prepare(&mut runner, false)?;
    let references = (0..8)
        .map(|i| runner.forward(&control.decode(i, i >= 4)))
        .collect::<Result<Vec<_>>>()?;
    candidate.prepare(&mut runner, true)?;
    for (i, reference) in references.into_iter().enumerate() {
        let trial = runner.forward(&candidate.decode(i, i >= 4))?;
        ensure!(runner.has_pair_decode_replay(), "no captured pair graph");
        ensure!(reference.len() == 2 && trial.len() == 2);
        for ((expected_id, reference), (actual_id, trial)) in reference.into_iter().zip(trial) {
            ensure!(
                actual_id == expected_id + 2
                    && reference.len() == trial.len()
                    && reference
                        .iter()
                        .zip(trial)
                        .all(|(a, b)| { a.is_finite() && a.to_bits() == b.to_bits() }),
                "paired graph changed a logit at step {i}"
            );
        }
    }

    if let Some(path) = std::env::var_os("AMPWEAVE_PAIR_REPORT") {
        runner.enable_gpu_greedy()?;
        let control = Pair {
            lengths: [548, 1556],
            first_pages: [0, 4],
            ids: control.ids,
        };
        let candidate = Pair {
            first_pages: [12, 2],
            ids: candidate.ids,
            ..control
        };
        let mut step_ms = Vec::new();
        let mut warm_ms = Vec::new();
        for _ in 0..6 {
            let before = timed_pair(&mut runner, control, false)?;
            let trial = timed_pair(&mut runner, candidate, true)?;
            let after = timed_pair(&mut runner, control, false)?;
            ensure!(
                before.2 == trial.2 && after.2 == trial.2,
                "paired greedy output mismatch"
            );
            step_ms.push([before.0, trial.0, after.0]);
            warm_ms.push([before.1, trial.1, after.1]);
        }
        let receipt = format!(
            "{{\"passed\":true,\"exact_logit_steps\":8,\"decode_width\":2,\"step_ms\":{step_ms:?},\"warm_ms\":{warm_ms:?}}}\n",
        );
        use std::io::Write;
        std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(path)?
            .write_all(receipt.as_bytes())?;
    }
    Ok(())
}
