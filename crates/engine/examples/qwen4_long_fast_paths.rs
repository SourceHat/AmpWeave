//! Compare Qwen4 prefill and short batches after a long prefix restore.
use ampweave_core::{
    ampweave::PAGE,
    chat::ChatTokenizer,
    flash_next::DecoderLayout,
    scheduler::{Batch, GenerationRow, PageIds, RequestId, SnapshotKey, Work},
};
use ampweave_cuda::native::{
    flash_next::{
        pipeline::{DraftLimits, Limits, Pipeline, Transport},
        serving::Serving,
    },
    inkling_q8::Encoding,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{env, fs::OpenOptions, io::Write, path::Path, time::Instant};

const PREFIX: usize = 48 * 1024;
const CONTEXT: usize = 64 * 1024;
const CHUNK: usize = 512;
const LANES: usize = 4;
const DEPTH: usize = 2;
const SAVED: SnapshotKey = SnapshotKey {
    request: 0,
    tokens: PREFIX,
};

fn pages(lane: usize) -> PageIds {
    let count = (PREFIX / PAGE) as u32;
    let first = count + (lane * CHUNK / PAGE) as u32;
    (0..count)
        .rev()
        .chain(first..first + (CHUNK / PAGE) as u32)
        .collect()
}

fn work(id: RequestId, at: usize, ids: &[u32], lane: usize, prefill: bool) -> Work {
    Work {
        id,
        start_pos: at,
        tokens: ids.to_vec(),
        pages: pages(lane),
        logits: true,
        prefill,
        save_state: false,
    }
}

fn restore(model: &mut Serving, lanes: usize) -> Result<()> {
    model.schedule(&[], &[], &[SAVED])?;
    let ids = (1..=lanes as RequestId).collect::<Vec<_>>();
    let entries = ids.iter().map(|&id| (id, SAVED)).collect::<Vec<_>>();
    model.schedule(&ids, &entries, &[SAVED])
}

fn words(scores: Vec<(RequestId, Vec<f32>)>) -> Result<Vec<u32>> {
    let mut out = Vec::new();
    for (i, (id, row)) in scores.into_iter().enumerate() {
        ensure!(id == (i + 1) as u64 && !row.is_empty());
        for v in row {
            ensure!(v.is_finite(), "nonfinite long-context score");
            out.push(v.to_bits());
        }
    }
    ensure!(!out.is_empty(), "long-context probe returned no scores");
    Ok(out)
}

fn draft(
    model: &mut Serving,
    suffix: &[u32],
    lanes: usize,
) -> Result<(Vec<(Vec<u32>, usize)>, f64)> {
    restore(model, lanes)?;
    // Start the restored request with an ordinary token to rebuild draft carry.
    let initial = (0..lanes)
        .map(|lane| Work {
            logits: false,
            ..work(
                (lane + 1) as u64,
                PREFIX,
                &suffix[lane..lane + 1],
                lane,
                true,
            )
        })
        .collect();
    ensure!(
        model
            .forward(&Batch {
                epoch: 0,
                items: initial
            })?
            .is_empty(),
        "unexpected scores while resuming draft carry"
    );
    let items = (0..lanes)
        .map(|lane| {
            work(
                (lane + 1) as u64,
                PREFIX + 1,
                &suffix[lane + 1..lane + 2],
                lane,
                false,
            )
        })
        .collect::<Vec<_>>();
    let started = Instant::now();
    let result = model.generate(&Batch { epoch: 0, items }, true, &[DEPTH; LANES][..lanes])?;
    let seconds = started.elapsed().as_secs_f64();
    let mut rows = Vec::with_capacity(lanes);
    for (i, (id, row)) in result.into_iter().enumerate() {
        ensure!(id == (i + 1) as RequestId, "draft lanes out of order");
        let GenerationRow::Verified { tokens, proposed } = row else {
            anyhow::bail!("long-context lane did not verify a draft");
        };
        ensure!(!tokens.is_empty() && proposed == DEPTH && tokens.len() <= proposed + 1);
        rows.push((tokens, proposed));
    }
    ensure!(rows.len() == lanes);
    Ok((rows, seconds))
}

#[derive(PartialEq, Eq)]
struct Fingerprint {
    continuation: Vec<u32>,
    mixed: Vec<u32>,
    single: Vec<(Vec<u32>, usize)>,
    concurrent: Vec<(Vec<u32>, usize)>,
}

fn replay(model: &mut Serving, ids: &[u32], fast: bool) -> Result<(Fingerprint, Value)> {
    model.schedule(&[], &[], &[])?;
    model.select_qwen4_recurrent(fast)?;
    model.select_paired_expert_projections(fast)?;
    model.schedule(&[0], &[], &[])?;
    let started = Instant::now();
    for at in (0..PREFIX).step_by(CHUNK) {
        let end = at + CHUNK;
        let item = Work {
            logits: false,
            save_state: end == PREFIX,
            ..work(0, at, &ids[at..end], 0, true)
        };
        ensure!(
            model
                .forward(&Batch {
                    epoch: at as u64,
                    items: vec![item]
                })?
                .is_empty()
        );
    }
    let prefill_seconds = started.elapsed().as_secs_f64();
    let suffix = &ids[PREFIX..PREFIX + CHUNK];
    // Continue the live request, then restore the same prefix into a second slot.
    let mut direct = model.forward(&Batch {
        epoch: 0,
        items: vec![work(0, PREFIX, suffix, 0, true)],
    })?;
    ensure!(direct.len() == 1 && direct[0].0 == 0);
    direct[0].0 = 1;
    let expected = words(direct)?;
    model.schedule(&[0, 1], &[(1, SAVED)], &[SAVED])?;
    let second_slot = words(model.forward(&Batch {
        epoch: 0,
        items: vec![work(1, PREFIX, suffix, 1, true)],
    })?)?;
    ensure!(
        expected == second_slot,
        "restored prefix changes continuation logits"
    );

    let mut reference = None;
    let mut samples = Vec::new();
    for _ in 0..6 {
        restore(model, 1)?;
        let start = Instant::now();
        let result = model.forward(&Batch {
            epoch: 0,
            items: vec![work(1, PREFIX, suffix, 0, true)],
        })?;
        let continuation_seconds = start.elapsed().as_secs_f64();
        let continuation = words(result)?;
        ensure!(
            expected == continuation,
            "repeated prefix restoration differs"
        );

        restore(model, LANES)?;
        let mut items = vec![work(1, PREFIX, &suffix[..128], 0, true)];
        items.extend((1..LANES).map(|lane| {
            work(
                (lane + 1) as u64,
                PREFIX,
                &suffix[lane..lane + 1],
                lane,
                false,
            )
        }));
        let started = Instant::now();
        let scored = model.forward(&Batch { epoch: 0, items })?;
        let mixed_seconds = started.elapsed().as_secs_f64();
        let mixed = words(scored)?;
        let (single, single_seconds) = draft(model, suffix, 1).context("restored single draft")?;
        let (concurrent, concurrent_seconds) =
            draft(model, suffix, LANES).context("restored concurrent drafts")?;
        samples.push(json!({
            "continuation_seconds": continuation_seconds, "mixed_seconds": mixed_seconds,
            "single_draft_seconds": single_seconds, "four_draft_seconds": concurrent_seconds,
            "single_emitted": single[0].0.len(),
            "four_emitted": concurrent.iter().map(|(tokens, _)| tokens.len()).sum::<usize>(),
        }));
        let record = Fingerprint {
            continuation,
            mixed,
            single,
            concurrent,
        };
        if let Some(old) = &reference {
            ensure!(old == &record, "unstable long-context repeat");
        } else {
            reference = Some(record);
        }
    }
    model.schedule(&[], &[], &[])?;
    Ok((
        reference.context("no samples")?,
        json!({
            "fast_paths": fast, "prefill_seconds": prefill_seconds, "samples": samples,
        }),
    ))
}

fn run(dir: &Path) -> Result<Value> {
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some() && uuid.starts_with("GPU-") && !uuid.contains(',')
    );
    let layout = DecoderLayout::read(dir)?;
    ensure!(layout.is_qwen4_moe());
    let chat = ChatTokenizer::load_qwen4(dir)?;
    let text = (0..3900)
        .map(|i| {
            format!(
                "Record {i:04}: the archive contains a full description of the checked inventory.\n"
            )
        })
        .collect::<String>();
    let ids = chat.encode(&text)?;
    ensure!(ids.len() >= PREFIX + CHUNK);
    let mut pipeline = Pipeline::load(
        dir,
        &[uuid],
        Limits {
            context: CONTEXT,
            pool: CONTEXT,
            rows: CHUNK,
            slots: Serving::state_slots(LANES),
            rewind: DEPTH,
            cache_encoding: Encoding::Rotated,
            partitioned_projections: false,
            vision: false,
            draft: Some(DraftLimits {
                active_slots: LANES,
                depth: DEPTH,
                int8_head: false,
                expert_precision: Default::default(),
            }),
            vram_limit_bytes: Some(52 << 30),
            reserve_bytes: 2 << 30,
            workspace_bytes: 1 << 30,
        },
        Transport::Host,
    )?;
    pipeline.set_stable_matmul(true);
    let mut model = Serving::new(pipeline, LANES)?;
    model.select_prefetched_projections(true)?;
    model.select_compact_qsa(true)?;
    model.select_wide_qsa(true)?;
    model.warmup(layout.text.eos_token_id)?;
    let (first, a) = replay(&mut model, &ids, false).context("control long prefix")?;
    let (fast, b) = replay(&mut model, &ids, true).context("candidate long prefix")?;
    let exact = first == fast;
    Ok(json!({
        "passed": exact, "restored_prefix_tokens": PREFIX, "suffix_tokens": CHUNK,
        "score_words_compared_per_check": first.continuation.len() + first.mixed.len(),
        "draft_lanes_compared": first.single.len() + first.concurrent.len(),
        "arms": [a, b],
    }))
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let model = args.next().context("checkpoint directory required")?;
    let report = args.next().context("report path required")?;
    ensure!(args.next().is_none());
    let result = run(Path::new(&model))
        .unwrap_or_else(|e| json!({"passed": false, "failure_site": format!("{e:#}")}));
    let mut out = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(report)?;
    serde_json::to_writer_pretty(&mut out, &result)?;
    writeln!(out)?;
    ensure!(result["passed"] == true, "Qwen4 long-context replay failed");
    Ok(())
}
