//! Compare a native generated prefix restore against an equally shaped live continuation.
use ampweave_core::{
    ampweave::{Checkpoint, PAGE},
    model::SnapshotSeal,
    scheduler::{Admission, Pending, RequestId, Scheduler, ScoreRow, SnapshotKey},
};
use ampweave_cuda::native::{Gpu, inkling::InklingRunner};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, path::Path, time::Instant};

const PROMPT: usize = 1024;
const BOUNDARY: usize = PROMPT + PAGE;
const CONTEXT: usize = 2048;
const POOL: usize = 2 * CONTEXT;

fn submit(
    scheduler: &mut Scheduler,
    id: RequestId,
    prompt: Vec<u32>,
    scope: u8,
    output: u32,
) -> Result<()> {
    scheduler
        .submit(Pending {
            id,
            prompt: prompt.into(),
            max_output: output,
            scope: [scope; 32],
            received: Instant::now(),
        })
        .map_err(|e| anyhow::anyhow!("fixture admission: {e:?}"))
}

fn step(
    runner: &mut InklingRunner,
    scheduler: &mut Scheduler,
    paused: &[RequestId],
    want_logits: bool,
    as_single_prefill: bool,
) -> Result<(Vec<Admission>, Option<Vec<f32>>)> {
    let turn = scheduler.next_turn_except(paused)?;
    let (live, retained) = scheduler.state_owners();
    let restore = turn
        .admitted
        .iter()
        .filter_map(|a| a.restore_state.map(|key| (a.id, key)))
        .collect::<Vec<_>>();
    runner.schedule(&live, &restore, &retained)?;
    let mut batch = turn.batch.context("fixture did not schedule work")?;
    ensure!(turn.kv_exhausted.is_none() && batch.items.len() == 1);
    if as_single_prefill {
        ensure!(!batch.items[0].prefill && batch.items[0].tokens.len() == 1);
        batch.items[0].prefill = true;
    }
    let mut scores = runner.score(&batch, !want_logits)?;
    if as_single_prefill {
        batch.items[0].prefill = false;
    }
    if let Some(key) = batch.items[0].snapshot_key() {
        runner.snapshot(key)?;
    }
    let score = match scores.pop() {
        Some((id, ScoreRow::Logits(row))) => {
            ensure!(id == batch.items[0].id && want_logits);
            Some(row)
        }
        Some((id, ScoreRow::Greedy(_))) => {
            ensure!(id == batch.items[0].id && !want_logits);
            None
        }
        Some((_, ScoreRow::Invalid)) => anyhow::bail!("nonfinite Inkling device logits"),
        None => {
            ensure!(!batch.items[0].logits);
            None
        }
    };
    ensure!(scores.is_empty());
    scheduler.completed(batch)?;
    Ok((turn.admitted, score))
}

fn comparison(a: &[f32], b: &[f32]) -> Result<Value> {
    ensure!(!a.is_empty() && a.len() == b.len());
    let mut differences = 0;
    let mut max_abs = 0_f32;
    let mut squares = 0_f64;
    for (&x, &y) in a.iter().zip(b) {
        ensure!(x.is_finite() && y.is_finite());
        differences += usize::from(x.to_bits() != y.to_bits());
        max_abs = max_abs.max((x - y).abs());
        squares += (f64::from(x) - f64::from(y)).powi(2);
    }
    let top = |row: &[f32]| {
        row.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap()
            .0
    };
    Ok(json!({
        "logits": a.len(),
        "different_bits": differences,
        "max_abs": max_abs,
        "rms": (squares / a.len() as f64).sqrt(),
        "same_top_one": top(a) == top(b),
    }))
}

fn run(model_dir: &Path, phase: &mut &'static str) -> Result<Value> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    *phase = "checkpoint_open";
    let seal = SnapshotSeal::read(&model_dir.join("snapshot.lock.json"))?;
    let checkpoint = Checkpoint::prepare_streaming(model_dir, &seal)?;
    let eos = checkpoint.config.eos_token_id;
    *phase = "gpu_load";
    let gpu = Gpu::open_ampweave(&uuid)?;
    let mut runner = InklingRunner::load(gpu, checkpoint, CONTEXT, POOL, 2, PAGE, Some(40 << 30))?;
    let ordered = std::env::var_os("AMPWEAVE_ORDERED_MATH").is_some_and(|on| on == "1");
    runner.set_ordered_math(ordered);
    runner.enable_gpu_greedy()?;
    runner.warmup(eos)?;

    let mut scheduler = Scheduler::new_inkling(POOL, 2, CONTEXT, CONTEXT)?;
    scheduler.set_chunks(PAGE, PAGE)?;
    scheduler.set_generated_prefixes(true);
    let mut history: Vec<_> = (0..BOUNDARY).map(|i| 40 + (i % 131) as u32).collect();
    *phase = "initial_prefill";
    submit(
        &mut scheduler,
        1,
        history[..PROMPT].to_vec(),
        1,
        (PAGE + 2) as u32,
    )?;
    for _ in 0..PROMPT.div_ceil(PAGE) {
        step(&mut runner, &mut scheduler, &[], false, false)?;
    }

    *phase = "complete_decode_page";
    let mut captures = 0;
    for &token in &history[PROMPT..] {
        scheduler.next_token(1, token)?;
        step(&mut runner, &mut scheduler, &[], false, false)?;
        scheduler.cache_decoded_prefix(1, |key, live, retained| {
            ensure!(key.tokens == BOUNDARY);
            captures += 1;
            runner.schedule(live, &[], retained)?;
            runner.snapshot(key)
        })?;
    }
    ensure!(captures == 1);

    *phase = "restore_into_second_slot";
    let sentinel = 371;
    history.push(sentinel);
    scheduler.next_token(1, sentinel)?;
    submit(&mut scheduler, 2, history.clone(), 1, 1)?;
    let (admitted, restored) = step(&mut runner, &mut scheduler, &[1], true, false)?;
    ensure!(
        admitted.len() == 1
            && admitted[0].cached_tokens == BOUNDARY
            && admitted[0].restore_state
                == Some(SnapshotKey {
                    request: 1,
                    tokens: BOUNDARY
                })
    );
    let restored = restored.context("missing restored scores")?;
    scheduler.finish(2);

    *phase = "reference_same_shape";
    let (_, uninterrupted) = step(&mut runner, &mut scheduler, &[], true, true)?;
    let uninterrupted = uninterrupted.context("missing uninterrupted scores")?;
    scheduler.finish(1);

    *phase = "cold_replay";
    submit(&mut scheduler, 3, history, 2, 1)?;
    let (cold_admit, mut cold) = step(&mut runner, &mut scheduler, &[], true, false)?;
    ensure!(cold_admit.len() == 1 && cold_admit[0].cached_tokens == 0);
    for _ in 0..BOUNDARY.div_ceil(PAGE) {
        if cold.is_some() {
            break;
        }
        let (_, scores) = step(&mut runner, &mut scheduler, &[], true, false)?;
        cold = scores;
    }
    let cold = cold.context("missing cold replay scores")?;
    scheduler.finish(3);

    *phase = "compare_logits";
    let restore = comparison(&uninterrupted, &restored)?;
    let cold = comparison(&cold, &restored)?;
    Ok(json!({
        "passed": restore["different_bits"] == 0 && (!ordered || cold["different_bits"] == 0),
        "ordered_math": ordered,
        "source_revision": seal.revision,
        "prompt_tokens": PROMPT,
        "forced_decode_tokens": PAGE,
        "cached_generated_prefix_tokens": BOUNDARY,
        "uncached_follow_up_tokens": 1,
        "native_snapshot_captures": captures,
        "restored_in_independent_slot": true,
        "window_wrap_exercised": true,
        "restore_vs_live": restore,
        "restore_vs_cold_prefill": cold,
        "timing_claim": false,
    }))
}

fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    ensure!(
        args.len() == 2,
        "usage: inkling_generated_prefix CHECKPOINT REPORT"
    );
    let mut phase = "begin";
    let report = run(Path::new(&args[0]), &mut phase)
        .unwrap_or_else(|_| json!({"passed": false, "failure_site": phase}));
    let mut out = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&args[1])?;
    serde_json::to_writer_pretty(&mut out, &report)?;
    writeln!(out)?;
    ensure!(report["passed"] == true, "generated prefix probe failed");
    Ok(())
}
