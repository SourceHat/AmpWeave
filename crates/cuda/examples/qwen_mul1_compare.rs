//! Same-load greedy comparison of Qwen hybrid text modes.
use ampweave_core::{
    chat::{ChatTokenizer, Message},
    model::SnapshotSeal,
    qwen_hybrid::TextPack,
    scheduler::{Batch, GenerationRow, Pending, RequestId, Scheduler, ScoreRow, Work},
};
use ampweave_cuda::native::{
    Gpu,
    qwen_hybrid::{Runner, Settings},
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{File, OpenOptions},
    io::Write,
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
    time::Instant,
};

const CONTEXT: usize = 1024;
const SLOTS: usize = 8;
const OUTPUT: u32 = 12;

#[derive(Deserialize)]
struct VerifiedFiles {
    revision: String,
    root: PathBuf,
    files: BTreeMap<String, [i64; 7]>,
}

impl VerifiedFiles {
    fn check(&self, root: &Path, seal: &SnapshotSeal) -> Result<()> {
        ensure!(
            root.canonicalize()? == self.root
                && self.revision == seal.revision
                && self.files.keys().eq(seal.sha256.keys()),
            "preverified checkpoint does not match the seal"
        );
        for (name, identity) in &self.files {
            ensure!(
                Path::new(name)
                    .file_name()
                    .is_some_and(|leaf| leaf == name.as_str())
            );
            let meta = root.join(name).metadata()?;
            let now = [
                meta.dev().try_into()?,
                meta.ino().try_into()?,
                meta.size().try_into()?,
                meta.mtime(),
                meta.mtime_nsec(),
                meta.ctime(),
                meta.ctime_nsec(),
            ];
            ensure!(
                meta.is_file() && &now == identity,
                "preverified checkpoint changed"
            );
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    lanes: usize,
    mtp: bool,
    stagger: bool,
    long: bool,
}

fn prompt(chat: &ChatTokenizer, lane: usize, long: bool) -> Result<Vec<u32>> {
    let task = match lane % 4 {
        0 => "Continue the sequence 3, 7, 11, 15 and explain the pattern.",
        1 => "Write Python code to rotate a list by three positions.",
        2 => "List the first twelve prime numbers as a JSON array.",
        _ => "Give five different ways to describe rain on a roof.",
    };
    let text = if long {
        let preamble: String = (0..24)
            .map(|i| format!("Example {i}: This old notebook describes a fresh idea.\n"))
            .collect();
        format!("{preamble}\n{task}")
    } else {
        format!("Task {}. {task}", lane + 1)
    };
    let rendered = chat
        .render_chat(&[Message::text("user", text)], &[], None)
        .context("fixture_render")?;
    let encoded = chat.encode(&rendered).context("fixture_tokenize")?;
    ensure!(
        !encoded.is_empty() && encoded.len() + OUTPUT as usize <= CONTEXT,
        "fixture_context"
    );
    ensure!(!long || encoded.len() > 256, "fixture_prefix_boundary");
    Ok(encoded)
}

#[derive(Default)]
struct Wave {
    output: BTreeMap<RequestId, Vec<u32>>,
    input_tokens: usize,
    cached_tokens: usize,
    max_decode: usize,
    small_batch_turns: usize,
    mixed_turns: usize,
    proposed: usize,
    accepted: usize,
}

fn top(rows: Vec<f32>) -> Result<u32> {
    ensure!(!rows.is_empty() && rows.iter().all(|v| v.is_finite()));
    let mut best = 0;
    for i in 1..rows.len() {
        if rows[i] > rows[best] {
            best = i;
        }
    }
    Ok(best.try_into()?)
}

fn wave(
    runner: &mut Runner,
    scheduler: &mut Scheduler,
    jobs: Vec<(RequestId, Vec<u32>, [u8; 32])>,
    eos: &[u32],
    use_mtp: bool,
    together: bool,
) -> Result<Wave> {
    let now = Instant::now();
    let count = jobs.len();
    let mut result = Wave::default();
    for (id, tokens, scope) in jobs {
        result.input_tokens += tokens.len();
        scheduler
            .submit(Pending {
                id,
                prompt: tokens.into(),
                max_output: OUTPUT,
                scope,
                received: now,
            })
            .map_err(|reason| anyhow::anyhow!("invalid diagnostic admission: {reason:?}"))?;
    }
    loop {
        let paused = if together && result.output.len() < count {
            result.output.keys().copied().collect()
        } else {
            Vec::new()
        };
        let turn = scheduler
            .next_turn_except(&paused)
            .context("schedule_turn")?;
        ensure!(turn.kv_exhausted.is_none(), "schedule_capacity");
        let (live, retained) = scheduler.state_owners();
        let restore = turn
            .admitted
            .iter()
            .filter_map(|a| a.restore_state.map(|key| (a.id, key)))
            .collect::<Vec<_>>();
        runner
            .schedule(&live, &restore, &retained)
            .context("assign_runner_state")?;
        result.cached_tokens += turn.admitted.iter().map(|a| a.cached_tokens).sum::<usize>();
        let Some(mut batch) = turn.batch else {
            ensure!(
                live.is_empty() && scheduler.count().0 == 0,
                "comparison_stalled"
            );
            break;
        };
        let decode = batch.items.iter().filter(|w| !w.prefill).count();
        let rows = batch.items.iter().map(|w| w.tokens.len()).sum::<usize>();
        result.max_decode = result.max_decode.max(decode);
        result.mixed_turns += usize::from(decode > 0 && decode < batch.items.len());
        result.small_batch_turns += usize::from((2..=8).contains(&rows));
        let limits = if use_mtp && decode == batch.items.len() {
            batch
                .items
                .iter()
                .map(|w| scheduler.decode_lookahead(w, runner.draft_depth()))
                .collect()
        } else {
            Vec::new()
        };
        let scored = runner
            .score_draft(&batch, &limits)
            .context("forward_batch")?;
        ensure!(
            scored.len() == batch.items.iter().filter(|w| w.logits).count(),
            "score_count"
        );
        for item in &mut batch.items {
            if let Some(key) = item.snapshot_key() {
                runner.snapshot(key).context("save_snapshot")?;
            }
            if let Some((_, GenerationRow::Verified { tokens, proposed })) =
                scored.iter().find(|(id, _)| *id == item.id)
            {
                ensure!(*proposed > 0 && !tokens.is_empty() && tokens.len() <= *proposed + 1);
                let accepted = tokens.len() - 1;
                item.tokens.extend_from_slice(&tokens[..accepted]);
                result.proposed += proposed;
                result.accepted += accepted;
            }
        }
        scheduler.completed(batch).context("complete_batch")?;
        for (id, row) in scored {
            let tokens = match row {
                GenerationRow::Verified { tokens, .. } => tokens,
                GenerationRow::Single(ScoreRow::Greedy(token)) | GenerationRow::Sampled(token) => {
                    vec![token]
                }
                GenerationRow::Single(ScoreRow::Invalid) => {
                    anyhow::bail!("nonfinite comparison logits")
                }
                GenerationRow::Single(ScoreRow::Logits(logits)) => {
                    vec![top(logits).context("select_token")?]
                }
            };
            let dst = result.output.entry(id).or_default();
            let mut ended = false;
            for &token in &tokens {
                dst.push(token);
                if eos.contains(&token) || dst.len() == OUTPUT as usize {
                    ended = true;
                    break;
                }
            }
            if ended {
                scheduler.finish(id);
            } else {
                scheduler
                    .next_token_after(
                        id,
                        *tokens.last().context("missing next token")?,
                        tokens.len(),
                    )
                    .context("commit_token")?;
            }
        }
    }
    ensure!(result.output.len() == count);
    Ok(result)
}

fn arm(
    model: &mut Runner,
    case: Case,
    prompts: &[Vec<u32>],
    eos: &[u32],
    enabled: bool,
) -> Result<(Wave, Option<Wave>)> {
    model.schedule(&[], &[], &[])?;
    model.set_batched_mul1(enabled);
    let mut sched = Scheduler::new_qwen_hybrid(SLOTS * CONTEXT, SLOTS, CONTEXT, CONTEXT)?;
    sched.set_chunks(256, 128)?;
    let jobs = prompts
        .iter()
        .enumerate()
        .map(|(i, ids)| ((i + 1) as u64, ids.clone(), [i as u8; 32]))
        .collect();
    let cold = wave(model, &mut sched, jobs, eos, case.mtp, !case.stagger).context("cold_wave")?;
    ensure!(
        cold.max_decode == case.lanes && cold.small_batch_turns > 0,
        "decode_width"
    );
    ensure!(!case.stagger || cold.mixed_turns > 0, "mixed_work_missing");
    ensure!(
        !case.mtp || cold.proposed > 0 && cold.accepted > 0,
        "draft_work_missing"
    );
    let warm = if case.long {
        let final_lane = case.lanes - 1;
        let repeat = wave(
            model,
            &mut sched,
            vec![(99, prompts[final_lane].clone(), [final_lane as u8; 32])],
            eos,
            false,
            false,
        )
        .context("restored_wave")?;
        ensure!(repeat.cached_tokens >= 256, "restore_missing");
        Some(repeat)
    } else {
        None
    };
    Ok((cold, warm))
}

fn stats(wave: &Wave) -> Value {
    json!({
        "input_tokens":wave.input_tokens, "cached_tokens":wave.cached_tokens,
        "output_tokens":wave.output.values().map(Vec::len).sum::<usize>(),
        "max_decode":wave.max_decode,"small_batch_turns":wave.small_batch_turns,
        "mixed_turns":wave.mixed_turns,"proposed":wave.proposed,"accepted":wave.accepted,
    })
}

fn first_difference(a: &Wave, b: &Wave) -> Option<(RequestId, usize)> {
    for (id, left) in &a.output {
        let Some(right) = b.output.get(id) else {
            return Some((*id, 0));
        };
        if let Some(i) = left.iter().zip(right).position(|(a, b)| a != b) {
            return Some((*id, i));
        }
        if left.len() != right.len() {
            return Some((*id, left.len().min(right.len())));
        }
    }
    None
}

fn settings() -> Settings {
    Settings {
        context: CONTEXT,
        pool: CONTEXT * SLOTS,
        slots: SLOTS,
        rows: 256,
        vram_limit: Some(44 << 30),
        mul1_decode: true,
        mul1_batched: false,
        draft_depth: 2,
        checkpoint_rewind: true,
        packed_head: false,
        flash_prefill: true,
        vision: None,
    }
}

fn compare_loaders(
    root: &Path,
    lock: &Path,
    receipt: &Path,
    phase: &mut &'static str,
) -> Result<Value> {
    *phase = "verify_checkpoint_receipt";
    let seal = SnapshotSeal::read(lock)?;
    let verified: VerifiedFiles = serde_json::from_reader(File::open(receipt)?)?;
    verified.check(root, &seal)?;
    let chat = ChatTokenizer::load_qwen_hybrid(root)?;
    let prompts = [prompt(&chat, 0, false)?, prompt(&chat, 1, true)?];
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    let run = |stream: bool, phase: &mut &'static str| -> Result<_> {
        *phase = if stream {
            "streaming_load"
        } else {
            "eager_load"
        };
        let at = Instant::now();
        let pack = if stream {
            TextPack::prepare_streaming(root, &seal)?
        } else {
            TextPack::open(root, None)?
        };
        let eos = [pack.config.eos_token_id];
        let vocab = pack.config.vocab_size;
        let gpu = Gpu::open_ampweave(&uuid)?;
        let mut model = Runner::load(gpu, pack, settings())?;
        verified.check(root, &seal)?;
        model.warmup()?;
        let seconds = at.elapsed().as_secs_f64();
        *phase = if stream {
            "streaming_forward"
        } else {
            "eager_forward"
        };
        model.schedule(&[100], &[], &[])?;
        let rows = model.forward(&Batch {
            epoch: 0,
            items: vec![Work {
                id: 100,
                start_pos: 0,
                tokens: prompts[0].clone(),
                pages: vec![0].into(),
                logits: true,
                prefill: true,
                save_state: false,
            }],
        })?;
        let [(id, logits)] = rows.as_slice() else {
            anyhow::bail!("missing loader logits")
        };
        ensure!(*id == 100 && logits.len() == vocab && logits.iter().all(|v| v.is_finite()));
        let case = Case {
            name: "loader_state",
            lanes: 2,
            mtp: true,
            stagger: false,
            long: true,
        };
        let wave = arm(&mut model, case, &prompts, &eos, false)?;
        Ok((seconds, rows, wave))
    };
    let (old_seconds, old_logits, (old, old_warm)) = run(false, phase)?;
    let (new_seconds, new_logits, (new, new_warm)) = run(true, phase)?;
    *phase = "compare_loaded_outputs";
    let different = old_logits[0]
        .1
        .iter()
        .zip(&new_logits[0].1)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let first = first_difference(&old, &new);
    let restored = old_warm
        .as_ref()
        .zip(new_warm.as_ref())
        .context("missing restored loader case")?;
    let warm_first = first_difference(restored.0, restored.1);
    let exact = different == 0
        && first.is_none()
        && warm_first.is_none()
        && old.proposed == new.proposed
        && old.accepted == new.accepted;
    Ok(json!({
        "passed": exact, "timing_claim":false, "revision":seal.revision,
        "logits_checked":old_logits[0].1.len(), "different_logits":different,
        "eager_load_excluding_shard_verification_s":old_seconds,
        "streamed_load_including_shard_verification_s":new_seconds,
        "first_output_difference":first,"first_restored_difference":warm_first,
        "eager":stats(&old),"streamed":stats(&new),
        "restored_eager":stats(restored.0),"restored_streamed":stats(restored.1),
    }))
}

fn run(root: &Path, lock: &Path, receipt: &Path, phase: &mut &'static str) -> Result<Value> {
    *phase = "verify_checkpoint_receipt";
    let seal = SnapshotSeal::read(lock)?;
    let verified: VerifiedFiles = serde_json::from_reader(File::open(receipt)?)?;
    verified.check(root, &seal)?;
    *phase = "prepare_checkpoint";
    let pack = TextPack::open(root, None)?;
    let chat = ChatTokenizer::load_qwen_hybrid(root)?;
    let mut eos = vec![pack.config.eos_token_id];
    eos.extend(
        ["<|im_end|>", "<|endoftext|>"]
            .into_iter()
            .filter_map(|s| chat.id(s)),
    );
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    *phase = "model_load";
    let start = Instant::now();
    let gpu = Gpu::open_ampweave(&uuid)?;
    let mut model = Runner::load(gpu, pack, settings())?;
    verified.check(root, &seal)?;
    model.warmup()?;
    let load_seconds = start.elapsed().as_secs_f64();
    let cases = [
        Case {
            name: "two_mixed",
            lanes: 2,
            mtp: false,
            stagger: true,
            long: true,
        },
        Case {
            name: "two_mtp",
            lanes: 2,
            mtp: true,
            stagger: false,
            long: false,
        },
        Case {
            name: "eight_target",
            lanes: 8,
            mtp: false,
            stagger: false,
            long: false,
        },
    ];
    let mut outcomes = Vec::new();
    for case in cases {
        *phase = case.name;
        let prompts = (0..case.lanes)
            .map(|i| prompt(&chat, i, case.long && i + 1 == case.lanes))
            .collect::<Result<Vec<_>>>()?;
        let (old, old_warm) = arm(&mut model, case, &prompts, &eos, false).context("reference")?;
        let (fast, fast_warm) = arm(&mut model, case, &prompts, &eos, true).context("candidate")?;
        let first = first_difference(&old, &fast);
        let warm_first = old_warm
            .as_ref()
            .zip(fast_warm.as_ref())
            .and_then(|(a, b)| first_difference(a, b));
        let repeat_consistent = old_warm
            .as_ref()
            .zip(fast_warm.as_ref())
            .is_none_or(|(a, b)| {
                a.output[&99] == old.output[&(case.lanes as u64)]
                    && b.output[&99] == fast.output[&(case.lanes as u64)]
            });
        outcomes.push(json!({
            "case":case.name, "reference":stats(&old), "candidate":stats(&fast),
            "first_difference":first,"restored_first_difference":warm_first,
            "repeat_consistent":repeat_consistent,
            "restored_reference":old_warm.as_ref().map(stats),
            "restored_candidate":fast_warm.as_ref().map(stats),
        }));
    }
    let exact = outcomes.iter().all(|v| {
        v["first_difference"].is_null()
            && v["restored_first_difference"].is_null()
            && v["repeat_consistent"] == true
    });
    Ok(
        json!({"passed":true,"exact_outputs":exact,"revision":seal.revision,"load_seconds":load_seconds,
        "timing_claim":false,"cases":outcomes}),
    )
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() == 2 && args[0] == "--fixture-check" {
        let chat = ChatTokenizer::load_qwen_hybrid(Path::new(&args[1]))?;
        let sizes = (0..SLOTS)
            .map(|lane| prompt(&chat, lane, false).map(|v| v.len()))
            .collect::<Result<Vec<_>>>()?;
        println!(
            "{}",
            json!({"short_sizes":sizes,"long_size":prompt(&chat,1,true)?.len()})
        );
        return Ok(());
    }
    if args.len() == 3 && args[0] == "--bad-digest-check" {
        let mut seal = SnapshotSeal::read(Path::new(&args[2]))?;
        let (name, digest) = seal
            .sha256
            .iter_mut()
            .find(|(n, _)| n.ends_with(".safetensors"))
            .context("no sealed weight shard")?;
        let first = if digest.starts_with('0') { '1' } else { '0' };
        digest.replace_range(..1, &first.to_string());
        let expected = format!("snapshot digest mismatch: {name}");
        let pack = TextPack::prepare_streaming(Path::new(&args[1]), &seal)?;
        let result = pack.stream_weights(|_, _, input| {
            std::io::copy(input, &mut std::io::sink())?;
            Ok(())
        });
        ensure!(
            result.is_err_and(|e| e.to_string() == expected),
            "invalid shard was not rejected"
        );
        println!(
            "{}",
            json!({"changed_shard_digest_rejected":true,"gpu_opened":false})
        );
        return Ok(());
    }
    let loader_comparison = args.len() == 5 && args[0] == "--compare-loaders";
    let args = if loader_comparison {
        &args[1..]
    } else {
        args.as_slice()
    };
    ensure!(args.len() == 4);
    let mut phase = "configure";
    let compare = if loader_comparison {
        compare_loaders
    } else {
        run
    };
    let report = compare(
        Path::new(&args[0]),
        Path::new(&args[1]),
        Path::new(&args[2]),
        &mut phase,
    )
    .unwrap_or_else(|e| {
        let driver = e
            .downcast_ref::<cudarc::driver::DriverError>()
            .map(|e| e.0 as u32);
        let native = e.chain().find_map(|cause| {
            let text = cause.to_string();
            text.rsplit_once(" returned native status ")?
                .1
                .parse::<i32>()
                .ok()
        });
        let tags = [
            "fixture_render","fixture_tokenize","fixture_context","fixture_prefix_boundary",
            "reference","candidate","cold_wave","restored_wave","schedule_turn","schedule_capacity",
            "assign_runner_state","comparison_stalled","forward_batch","score_count","save_snapshot",
            "complete_batch","select_token","commit_token","decode_width","mixed_work_missing",
            "draft_work_missing","restore_missing",
        ];
        let detail: Vec<_> = e.chain()
            .filter_map(|cause| tags.iter().find(|&&tag| cause.to_string() == tag))
            .collect();
        json!({"passed":false,"failure_site":phase,"detail":detail,"native_status":native,"driver_status":driver})
    });
    let mut out = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&args[3])?;
    serde_json::to_writer_pretty(&mut out, &report)?;
    writeln!(out)?;
    ensure!(report["passed"] == true, "Qwen comparison did not complete");
    Ok(())
}
