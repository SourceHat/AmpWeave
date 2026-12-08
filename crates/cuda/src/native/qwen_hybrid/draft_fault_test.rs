use super::*;
use ampweave_core::{
    chat::{ChatTokenizer, Message},
    model::SnapshotSeal,
};
use serde_json::{Value, json};
use std::{cell::Cell, fs::OpenOptions, io::Write, path::Path, time::Instant};

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum Pick {
    Draft(usize),
    Target,
}

thread_local! {
    static FAULT: Cell<Option<(Pick, usize)>> = const { Cell::new(None) };
}

pub(super) fn inject(
    gpu: &Gpu,
    logits: &mut CudaSlice<f32>,
    vocab: usize,
    stage: Pick,
    row_for: impl FnOnce(usize) -> Option<usize>,
) -> Result<()> {
    if let Some((pick, lane)) = FAULT.get()
        && pick == stage
        && let Some(row) = row_for(lane)
    {
        let first = row * vocab;
        gpu.upload_view(&[f32::NAN], &mut logits.slice_mut(first..first + 1))?;
        FAULT.set(None);
    }
    Ok(())
}

const CONTEXT: usize = 1024;
const SEEDS: [RequestId; 2] = [10, 11];
const LANES: [RequestId; 2] = [1, 2];
const RETRY: RequestId = 3;

fn work(
    id: RequestId,
    lane: usize,
    start: usize,
    tokens: Vec<u32>,
    logits: bool,
    prefill: bool,
) -> Work {
    let pages = if start == 0 {
        vec![lane as u32]
    } else {
        vec![lane as u32, lane as u32 + 2]
    };
    Work {
        id,
        start_pos: start,
        tokens,
        pages: pages.into(),
        logits,
        prefill,
        save_state: false,
    }
}

fn forward(model: &mut Runner, items: Vec<Work>) -> Result<Vec<(RequestId, Vec<f32>)>> {
    model.forward(&Batch { epoch: 0, items })
}

fn top(row: &[f32]) -> Result<u32> {
    ensure!(!row.is_empty() && row.iter().all(|x| x.is_finite()));
    let best = row
        .iter()
        .enumerate()
        .reduce(|a, b| if a.1 >= b.1 { a } else { b })
        .context("empty fixture scores")?;
    Ok(best.0.try_into()?)
}

#[derive(Default)]
struct Lane {
    tokens: Vec<u32>,
    proposed: usize,
    followup: Vec<f32>,
    failed: bool,
}

struct Arm {
    lanes: [Lane; 2],
    retry: Vec<f32>,
}

fn replay(
    model: &mut Runner,
    keys: &[SnapshotKey; 2],
    suffixes: [u32; 2],
    depths: [usize; 2],
    fault: Option<Pick>,
) -> Result<Arm> {
    model.schedule(&[], &[], keys)?;
    model.schedule(&LANES, &[(LANES[0], keys[0]), (LANES[1], keys[1])], keys)?;
    let start = forward(
        model,
        (0..2)
            .map(|i| work(LANES[i], i, PAGE, vec![suffixes[i]], true, true))
            .collect(),
    )?;
    ensure!(start.len() == 2);
    let anchors = [top(&start[0].1)?, top(&start[1].1)?];
    let turn = Batch {
        epoch: 1,
        items: (0..2)
            .map(|i| work(LANES[i], i, PAGE + 1, vec![anchors[i]], true, false))
            .collect(),
    };
    FAULT.set(fault.map(|site| (site, 0)));
    let scored = model.score_draft(&turn, &depths);
    let unused = FAULT.replace(None);
    let scored = scored?;
    ensure!(
        unused.is_none() && scored.len() == 2,
        "fixture did not exercise the expected scores"
    );
    let mut lanes: [Lane; 2] = Default::default();
    for (i, (id, row)) in scored.into_iter().enumerate() {
        ensure!(id == LANES[i], "out-of-order fixture scores");
        match row {
            GenerationRow::Single(ScoreRow::Greedy(token)) => lanes[i].tokens.push(token),
            GenerationRow::Verified { tokens, proposed } => {
                lanes[i].tokens = tokens;
                lanes[i].proposed = proposed;
            }
            GenerationRow::Single(ScoreRow::Invalid) => lanes[i].failed = true,
            _ => anyhow::bail!("expected greedy Qwen results"),
        }
    }
    ensure!(lanes[0].failed == (fault == Some(Pick::Target)) && !lanes[1].failed);
    let slot = model.active[&LANES[0]];
    let replace = |model: &mut Runner| -> Result<()> {
        model.schedule(&[RETRY, LANES[1]], &[(RETRY, keys[0])], keys)?;
        ensure!(
            model.active[&RETRY] == slot,
            "fixture did not reuse the failed slot"
        );
        Ok(())
    };
    if lanes[0].failed {
        replace(model)?;
    }
    for (i, lane) in lanes
        .iter_mut()
        .enumerate()
        .filter(|(_, lane)| !lane.failed)
    {
        let mut scores = forward(
            model,
            vec![work(
                LANES[i],
                i,
                PAGE + 1 + lane.tokens.len(),
                vec![*lane.tokens.last().context("missing verified token")?],
                true,
                false,
            )],
        )?;
        lane.followup = scores.pop().context("missing followup scores")?.1;
        top(&lane.followup)?;
    }
    if !lanes[0].failed {
        replace(model)?;
    }
    let mut retry = forward(
        model,
        vec![work(RETRY, 0, PAGE, vec![suffixes[0]], true, true)],
    )?;
    let retry = retry.pop().context("missing restored retry scores")?.1;
    top(&retry)?;
    Ok(Arm { lanes, retry })
}

fn equal_words(a: &[f32], b: &[f32]) -> bool {
    a.iter()
        .map(|x| x.to_bits())
        .eq(b.iter().map(|x| x.to_bits()))
}

fn compare_lane(a: &Lane, b: &Lane) -> Result<usize> {
    ensure!(
        a.tokens == b.tokens && a.proposed == b.proposed && equal_words(&a.followup, &b.followup),
        "fault changed a valid turn or its followup"
    );
    Ok(a.followup.len())
}

struct Mixed {
    greedy: Lane,
    peer: Vec<f32>,
    peer_followup: Vec<f32>,
}

fn mixed_replay(
    model: &mut Runner,
    keys: &[SnapshotKey; 2],
    suffixes: [u32; 2],
    (rows, prefill, score): (usize, bool, bool),
    depth: usize,
    reference_tokens: usize,
    together: bool,
) -> Result<Mixed> {
    model.schedule(&[], &[], keys)?;
    model.schedule(&LANES, &[(LANES[0], keys[0]), (LANES[1], keys[1])], keys)?;
    let mut initial = vec![work(LANES[0], 0, PAGE, vec![suffixes[0]], true, true)];
    if !prefill {
        initial.push(work(LANES[1], 1, PAGE, vec![suffixes[1]], true, true));
    }
    let first = forward(model, initial)?;
    let start = PAGE + 1;
    let peer_at = if prefill { PAGE } else { start };
    let peer_tokens = if prefill {
        vec![suffixes[1]; rows]
    } else {
        vec![top(&first[1].1)?]
    };
    let ordinary = work(LANES[1], 1, peer_at, peer_tokens, score, prefill);
    let anchor = work(LANES[0], 0, start, vec![top(&first[0].1)?], true, false);
    let items = if together {
        vec![ordinary.clone(), anchor]
    } else {
        vec![anchor]
    };
    let batch = Batch { epoch: 2, items };
    let limits = [0, depth];
    let mut greedy = Lane::default();
    let mut peer = Vec::new();
    for (id, row) in
        model.score_draft_mixed(&batch, !together, &limits[usize::from(!together)..])?
    {
        match (id, row) {
            (id, GenerationRow::Single(ScoreRow::Logits(values))) if id == LANES[1] => {
                peer = values;
            }
            (id, GenerationRow::Single(ScoreRow::Logits(values))) if id == LANES[0] => {
                greedy.tokens.push(top(&values)?);
            }
            (id, GenerationRow::Single(ScoreRow::Greedy(token))) if id == LANES[0] => {
                greedy.tokens.push(token);
            }
            (id, GenerationRow::Verified { tokens, proposed }) if id == LANES[0] => {
                greedy.tokens = tokens;
                greedy.proposed = proposed;
            }
            _ => anyhow::bail!("wrong Qwen mixed score"),
        }
    }
    if !together {
        peer = forward(model, vec![ordinary])?
            .pop()
            .map_or_else(Vec::new, |(_, row)| row);
    }
    ensure!(!greedy.tokens.is_empty() && score != peer.is_empty());
    let next = |model: &mut Runner, lane: usize, position: usize, value: u32, prefill| {
        forward(
            model,
            vec![work(
                LANES[lane],
                lane,
                position,
                vec![value],
                true,
                prefill,
            )],
        )?
        .pop()
        .map(|(_, scores)| scores)
        .context("missing mixed Qwen followup")
    };
    loop {
        let values = next(
            model,
            0,
            start + greedy.tokens.len(),
            *greedy.tokens.last().unwrap(),
            false,
        )?;
        if greedy.tokens.len() >= reference_tokens {
            greedy.followup = values;
            break;
        }
        greedy.tokens.push(top(&values)?);
    }
    let peer_followup = next(model, 1, peer_at + rows, suffixes[1], !score)?;
    Ok(Mixed {
        greedy,
        peer,
        peer_followup,
    })
}

fn score_difference(a: &[f32], b: &[f32]) -> Value {
    let pairs = a.iter().zip(b);
    let different = pairs
        .clone()
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let largest = pairs.map(|(a, b)| (a - b).abs()).fold(0., f32::max);
    json!({"reference_words":a.len(),"candidate_words":b.len(),
           "different_words":different,"maximum_absolute_delta":largest,
           "argmax_equal":top(a).ok() == top(b).ok()})
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Probe {
    Faults,
    MixedArithmetic,
    FusedProjection,
}

fn match_fused(
    model: &mut Runner,
    keys: &[SnapshotKey; 2],
    suffixes: [u32; 2],
    site: &mut &'static str,
    report: &mut Vec<Value>,
) -> Result<()> {
    model.enable_mixed_draft(true)?;
    ensure!(model.mixed_draft() && model.gpu.use_packed_fp16);
    for (label, work) in [
        ("sampled_peer", (1, false, true)),
        ("prefill_peer", (7, true, true)),
        ("projection_boundary", (31, true, false)),
    ] {
        *site = label;
        model.gpu.set_packed_fp16(false)?;
        let dense = mixed_replay(model, keys, suffixes, work, 2, 1, true)?;
        model.gpu.set_packed_fp16(true)?;
        let fused = mixed_replay(model, keys, suffixes, work, 2, 1, true)?;
        let sequential = mixed_replay(
            model,
            keys,
            suffixes,
            work,
            0,
            fused.greedy.tokens.len(),
            true,
        )?;
        let same = |a: &Mixed, b: &Mixed| {
            a.greedy.tokens == b.greedy.tokens
                && equal_words(&a.greedy.followup, &b.greedy.followup)
                && equal_words(&a.peer, &b.peer)
                && equal_words(&a.peer_followup, &b.peer_followup)
        };
        let fused_exact = same(&dense, &fused);
        let sequential_exact = same(&fused, &sequential);
        report.push(json!({
            "case":label,"peer_rows":work.0,"proposed":fused.greedy.proposed,
            "accepted":fused.greedy.tokens.len()-1,
            "fused_exact":fused_exact,"sequential_exact":sequential_exact,
            "score_words":fused.greedy.followup.len()+fused.peer.len()+fused.peer_followup.len(),
            "draft_followup":score_difference(&dense.greedy.followup,&fused.greedy.followup),
            "peer":score_difference(&dense.peer,&fused.peer),
            "peer_followup":score_difference(&dense.peer_followup,&fused.peer_followup),
        }));
        ensure!(fused.greedy.proposed == 2 && dense.greedy.proposed == 2);
        ensure!(fused_exact && sequential_exact);
    }
    Ok(())
}

fn run(site: &mut &'static str, mixed_report: &mut Vec<Value>, probe: Probe) -> Result<Value> {
    let model_dir = std::env::var_os("AMPWEAVE_QWEN_MODEL").context("model")?;
    let lock = std::env::var_os("AMPWEAVE_QWEN_LOCK").context("seal")?;
    let root = Path::new(&model_dir);
    let seal = SnapshotSeal::read(Path::new(&lock))?;
    let pack = TextPack::prepare_streaming(root, &seal)?;
    let chat = ChatTokenizer::load_qwen_hybrid(root)?;
    let mut inputs = Vec::new();
    for action in ["finding prime numbers", "rotating a list to the left"] {
        let task = (0..32)
            .map(|n| format!("Example {n}: Explain the steps for {action}.\n"))
            .collect::<String>();
        let rendered = chat.render_chat(&[Message::text("user", task)], &[], None)?;
        inputs.push(chat.encode(&rendered)?);
    }
    ensure!(inputs.iter().all(|ids| ids.len() > PAGE));
    let suffixes = [inputs[0][PAGE], inputs[1][PAGE]];
    *site = "load_and_warmup";
    let started = Instant::now();
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    let mut model = Runner::load(
        Gpu::open_ampweave(&uuid)?,
        pack,
        Settings {
            context: CONTEXT,
            pool: CONTEXT * 2,
            slots: 2,
            rows: PAGE,
            vram_limit: Some(44 << 30),
            mul1_decode: true,
            mul1_batched: true,
            draft_depth: 2,
            checkpoint_rewind: true,
            packed_head: false,
            flash_prefill: true,
            vision: None,
        },
    )?;
    model.warmup()?;
    let load_seconds = started.elapsed().as_secs_f64();

    *site = "save_prefixes";
    let keys = SEEDS.map(|request| SnapshotKey {
        request,
        tokens: PAGE,
    });
    model.schedule(&SEEDS, &[], &[])?;
    for (i, tokens) in inputs.into_iter().enumerate() {
        ensure!(
            forward(
                &mut model,
                vec![work(SEEDS[i], i, 0, tokens[..PAGE].to_vec(), false, true)]
            )?
            .is_empty()
        );
        model.snapshot(keys[i])?;
    }
    if probe == Probe::FusedProjection {
        match_fused(&mut model, &keys, suffixes, site, mixed_report)?;
        return Ok(
            json!({"passed":true, "revision":seal.revision, "load_seconds":load_seconds,
                         "cases":mixed_report}),
        );
    }
    let mut draft_words = 0;
    for (step, label) in [(0, "first_draft_pick"), (1, "second_draft_pick")] {
        *site = label;
        let reference = replay(&mut model, &keys, suffixes, [step, 2], None)?;
        let faulted = replay(&mut model, &keys, suffixes, [2, 2], Some(Pick::Draft(step)))?;
        for (a, b) in reference.lanes.iter().zip(&faulted.lanes) {
            draft_words += compare_lane(a, b)?;
        }
    }
    *site = "target_pick";
    let reference = replay(&mut model, &keys, suffixes, [2, 2], None)?;
    let faulted = replay(&mut model, &keys, suffixes, [2, 2], Some(Pick::Target))?;
    let peer_words = compare_lane(&reference.lanes[1], &faulted.lanes[1])?;
    ensure!(
        equal_words(&reference.retry, &faulted.retry),
        "restored retry changed after the failed turn"
    );
    if probe == Probe::MixedArithmetic {
        let mut fixed_exact = true;
        model.scratch.paged.set_fixed_paged_decode(true);
        for (fixed_matmul, packed) in [(false, true), (true, true), (true, false)] {
            model.gpu.set_stable_fp16_matmul(fixed_matmul);
            model.scratch.linear.decode_mul1 = packed;
            model.scratch.linear.batched_mul1 = packed;
            for (label, work, expected_depth) in [
                ("sampled_peer", (1, false, true), 2),
                ("prefill_peer", (32, true, false), 2),
            ] {
                *site = label;
                mixed_report.push(json!({
                    "case":label,"fixed_decode":true,"fixed_matmul":fixed_matmul,
                    "packed":packed,"check":"mixed_generation"
                }));
                let draft = mixed_replay(&mut model, &keys, suffixes, work, 2, 1, true)?;
                mixed_report.last_mut().unwrap()["check"] = json!("proposal_count");
                mixed_report.last_mut().unwrap()["proposed"] = json!(draft.greedy.proposed);
                mixed_report.last_mut().unwrap()["expected"] = json!(expected_depth);
                ensure!(draft.greedy.proposed == expected_depth);
                mixed_report.last_mut().unwrap()["check"] = json!("ordinary_generation");
                let reference = mixed_replay(
                    &mut model,
                    &keys,
                    suffixes,
                    work,
                    0,
                    draft.greedy.tokens.len(),
                    true,
                )?;
                mixed_report.last_mut().unwrap()["check"] = json!("solo_draft");
                let solo = mixed_replay(
                    &mut model,
                    &keys,
                    suffixes,
                    work,
                    expected_depth,
                    draft.greedy.tokens.len(),
                    false,
                )?;
                let exact = draft.greedy.tokens == reference.greedy.tokens
                    && equal_words(&draft.greedy.followup, &reference.greedy.followup)
                    && equal_words(&draft.peer, &reference.peer)
                    && equal_words(&draft.peer_followup, &reference.peer_followup);
                if !packed {
                    fixed_exact &= exact;
                }
                *mixed_report.last_mut().unwrap() = json!({
                    "case": label, "fixed_decode":true, "check":"target_parity", "exact":exact,
                    "fixed_matmul":fixed_matmul, "packed":packed,
                    "proposed": draft.greedy.proposed,
                    "accepted": draft.greedy.tokens.len() - 1,
                    "tokens_match":draft.greedy.tokens == reference.greedy.tokens,
                    "greedy_followup":score_difference(&reference.greedy.followup, &draft.greedy.followup),
                    "solo_tokens_match":solo.greedy.tokens == reference.greedy.tokens,
                    "solo_followup":score_difference(&reference.greedy.followup, &solo.greedy.followup),
                    "mixed_vs_solo_followup":score_difference(&solo.greedy.followup, &draft.greedy.followup),
                    "peer":score_difference(&reference.peer, &draft.peer),
                    "peer_followup":score_difference(&reference.peer_followup, &draft.peer_followup),
                });
            }
        }
        *site = "mixed_parity";
        ensure!(fixed_exact);
    }
    Ok(json!({
        "passed":true, "revision":seal.revision, "load_seconds":load_seconds,
        "draft_cases":2, "target_cases":1, "draft_followup_words":draft_words,
        "peer_followup_words":peer_words, "restored_retry_words":reference.retry.len(),
        "mixed_cases":mixed_report,
    }))
}

#[test]
#[ignore = "requires one Meshify-admitted GPU and the original sealed Qwen checkpoint"]
fn bad_draft_and_target_picks_preserve_healthy_qwen_state() -> Result<()> {
    run_probe(Probe::Faults)
}

#[test]
#[ignore = "requires a Meshify-admitted GPU and the sealed Qwen mixed-draft trial"]
fn mixed_draft_matches_target_scores_after_commit() -> Result<()> {
    run_probe(Probe::MixedArithmetic)
}

#[test]
#[ignore = "requires a Meshify-admitted GPU and the sealed Qwen checkpoint"]
fn mixed_draft_fused_projections_match_exact_model_scores() -> Result<()> {
    run_probe(Probe::FusedProjection)
}

fn run_probe(probe: Probe) -> Result<()> {
    let mut site = "prepare_fixture";
    let mut mixed_report = Vec::new();
    let report = run(&mut site, &mut mixed_report, probe).unwrap_or_else(|error| {
        json!({
            "passed":false, "failure_site":site,
            "cuda_status":error.downcast_ref::<cudarc::driver::DriverError>().map(|e| e.0 as u32),
            "mixed_cases":mixed_report,
        })
    });
    let path = std::env::var_os("AMPWEAVE_QWEN_FAULT_REPORT").context("report")?;
    let mut out = OpenOptions::new().write(true).create_new(true).open(path)?;
    serde_json::to_writer_pretty(&mut out, &report)?;
    writeln!(out)?;
    ensure!(report["passed"] == true, "Qwen fault replay failed");
    Ok(())
}
