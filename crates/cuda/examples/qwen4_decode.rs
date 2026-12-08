//! Compare Qwen4-35B-A3B projections and draft depths without reloading.
use ampweave_core::{
    ampweave::PAGE,
    chat::{ChatTokenizer, Message},
    flash_next::DecoderLayout,
    scheduler::{Batch, PageIds, Pending, PromptTokens, Scheduler, SnapshotKey, Work},
    sha_bytes,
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
use std::{
    env,
    fs::{File, OpenOptions},
    io::Write,
    path::Path,
    time::Instant,
};

#[path = "support/spec_replay.rs"]
mod spec_replay;

const SLOTS: usize = 4;
const CHUNK: usize = 256;
const TOPICS: [&str; 6] = [
    "a lens",
    "a piano",
    "a lever",
    "a battery",
    "a flute",
    "a screw",
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Trial {
    Draft,
    WideDecode,
    WidePrefill,
    PleLookahead,
    DraftDepths,
    CompactQsa,
    WideQsa,
    PrunedQsa,
    QsaSweep,
}

fn qsa_prefill(
    model: &mut Serving,
    chat: &ChatTokenizer,
    chunk: usize,
    trial: Trial,
) -> Result<Value> {
    let sweep = trial == Trial::QsaSweep;
    let wide = matches!(trial, Trial::WideQsa | Trial::PrunedQsa | Trial::QsaSweep);
    let prune = trial == Trial::PrunedQsa;
    let prefix = 48 * 1024;
    let history = (0..3900)
        .map(|i| {
            format!(
                "Record {i:04}: the archive contains a full description of the checked inventory.\n"
            )
        })
        .collect::<String>();
    let ids = chat.encode(&history)?;
    ensure!(ids.len() >= prefix + chunk && prefix.is_multiple_of(chunk));
    let ids_on_gpu = 0..(prefix + chunk).div_ceil(PAGE) as u32;
    let pages: PageIds = if wide {
        ids_on_gpu.rev().collect()
    } else {
        ids_on_gpu.collect()
    };
    let saved = SnapshotKey {
        request: 0,
        tokens: prefix,
    };
    model.select_compact_qsa(wide)?;
    model.select_wide_qsa(prune || sweep)?;
    model.schedule(&[0], &[], &[])?;
    for start in (0..prefix).step_by(chunk) {
        let end = start + chunk;
        let batch = Batch {
            epoch: start as u64,
            items: vec![Work {
                id: 0,
                start_pos: start,
                tokens: ids[start..end].to_vec(),
                pages: pages.clone(),
                logits: false,
                prefill: true,
                save_state: end == prefix,
            }],
        };
        ensure!(model.forward(&batch)?.is_empty());
    }
    let mut cases = Vec::new();
    let mut passed = true;
    for rows in [1, chunk] {
        let mut samples = Vec::new();
        for _ in 0..6 {
            let mut visit = |level: usize| -> Result<_> {
                model.schedule(&[], &[], &[saved])?;
                if sweep {
                    model.select_wide_qsa(level > 0)?;
                    model.select_pruned_qsa(level > 1)?;
                } else if prune {
                    model.select_pruned_qsa(level > 0)?;
                } else if wide {
                    model.select_wide_qsa(level > 0)?;
                } else {
                    model.select_compact_qsa(level > 0)?;
                }
                model.schedule(&[1], &[(1, saved)], &[saved])?;
                let batch = Batch {
                    epoch: 0,
                    items: vec![Work {
                        id: 1,
                        start_pos: prefix,
                        tokens: ids[prefix..prefix + rows].to_vec(),
                        pages: pages.clone(),
                        logits: true,
                        prefill: rows > 1,
                        save_state: false,
                    }],
                };
                let start = Instant::now();
                let mut output = model.forward(&batch)?;
                let seconds = start.elapsed().as_secs_f64();
                ensure!(output.len() == 1 && output[0].0 == 1);
                Ok((output.pop().unwrap().1, seconds))
            };
            let (before, first) = visit(0)?;
            let mut times = vec![first];
            let mut same = !before.is_empty();
            let levels: &[usize] = if sweep { &[1, 2, 1, 0] } else { &[1, 0] };
            for &level in levels {
                let (scores, seconds) = visit(level)?;
                times.push(seconds);
                same &= before.len() == scores.len()
                    && before
                        .iter()
                        .zip(&scores)
                        .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits());
            }
            passed &= same;
            samples.push(json!({"exact":same,"logits":before.len(),"bracketed_seconds":times}));
        }
        cases.push(json!({"rows":rows,"samples":samples}));
    }
    model.schedule(&[], &[], &[])?;
    let mut result =
        json!({"passed":passed,"saved_prefix_tokens":prefix,"fragmented_pages":wide,"cases":cases});
    if sweep {
        result["selector_order"] = json!(["compact", "wide", "wide_pruned", "wide", "compact"]);
    }
    Ok(result)
}

fn draft_depths(
    model: &mut Serving,
    chat: &ChatTokenizer,
    stops: &[u32],
    limits: spec_replay::Limits,
    depth: usize,
) -> Result<Value> {
    const REQUESTS: [(&str, Option<&str>); 6] = [
        (
            "Write a Python function to merge two sorted lists. Give code first.",
            None,
        ),
        (
            "Explain how a lens makes an image. Begin with the main components.",
            None,
        ),
        (
            "Write Rust code to count duplicate numbers in a slice.",
            None,
        ),
        (
            "Explain why binary search is logarithmic, with a worked example.",
            Some("high"),
        ),
        (
            "Write a SQL query to count books by author, including authors with no books.",
            None,
        ),
        (
            "Derive the equation for the period of a pendulum. Show your reasoning.",
            Some("high"),
        ),
    ];
    ensure!(
        depth >= 3,
        "the draft depth trial needs a depth of at least three"
    );
    let mut panels = Vec::new();
    let mut passed = true;
    let mut deepest = 0;
    for width in [1, SLOTS] {
        let mut samples = Vec::new();
        for sample in 0..REQUESTS.len() {
            let prompts = (0..width)
                .map(|lane| -> Result<PromptTokens> {
                    let (request, effort) = REQUESTS[(sample + lane) % REQUESTS.len()];
                    let background = if sample == 3 {
                        (0..20)
                            .map(|i| format!("Example {i}: copy the same entry into the notes.\n"))
                            .collect::<String>()
                    } else {
                        String::new()
                    };
                    let message = Message::text("user", format!("{background}{request}"));
                    Ok(chat
                        .encode(&chat.render_chat(&[message], &[], effort)?)?
                        .into())
                })
                .collect::<Result<Vec<_>>>()?;
            let mut replay = |batched, depth| -> Result<_> {
                model.schedule(&[], &[], &[])?;
                model.select_batched_head(batched)?;
                let (lanes, (generated, seconds)) =
                    spec_replay::decode_timed(model, &prompts, stops, depth, limits)?;
                ensure!(
                    generated > 0 && seconds > 0.0,
                    "no timed Qwen4 decode tokens"
                );
                Ok((lanes, generated as f64 / seconds, generated))
            };
            let (baseline, control, control_tokens) = replay(false, 2)?;
            let mut finish = |label, lanes: &[spec_replay::Lane], speed, generated| {
                let comparisons = baseline
                    .iter()
                    .zip(lanes)
                    .map(|(base, lane)| spec_replay::compare(base, lane))
                    .collect::<Vec<_>>();
                let sum = |key| {
                    comparisons
                        .iter()
                        .filter_map(|v| v[key].as_u64())
                        .sum::<u64>()
                };
                let exact = comparisons.iter().filter(|v| v["exact"] == true).count();
                let max = comparisons
                    .iter()
                    .filter_map(|v| v["max_proposed"].as_u64())
                    .max()
                    .unwrap_or(0);
                deepest = deepest.max(max);
                passed &= exact == width && generated == control_tokens;
                json!({"name":label,"tok_s":speed,"timed_tokens":generated,"exact_lanes":exact,
                    "proposed":sum("proposed"),"accepted":sum("accepted"),
                    "max_proposed":max,"rewinds_after_two":sum("rewinds_after_two")})
            };
            let (lanes, speed, generated) = replay(true, 2)?;
            let wide_before = finish("wide_before", &lanes, speed, generated);
            let mut candidates = Vec::new();
            for d in 3..=depth {
                let (lanes, speed, generated) = replay(true, d)?;
                candidates.push(finish("depth", &lanes, speed, generated));
            }
            let (lanes, speed, generated) = replay(true, 2)?;
            let wide_after = finish("wide_after", &lanes, speed, generated);
            let (lanes, speed, generated) = replay(false, 2)?;
            let after = finish("after", &lanes, speed, generated);
            let target_exact = if sample == 3 {
                let (lanes, _, _) = replay(false, 0)?;
                let exact = baseline.iter().zip(&lanes).all(|(a, b)| a.ids == b.ids);
                passed &= exact;
                Some(exact)
            } else {
                None
            };
            samples.push(json!({
                "prompt_tokens":prompts.iter().map(|p|p.len()).collect::<Vec<_>>(),
                "control_before_tok_s":control,"control_after":after,"wide_before":wide_before,
                "wide_after":wide_after,"candidates":candidates,"target_exact":target_exact,
            }));
        }
        panels.push(json!({"width":width, "samples":samples}));
    }
    Ok(json!({"passed":passed && deepest == depth as u64,
        "maximum_proposals_exercised":deepest,
        "panels":panels,"candidate_depths":(3..=depth).collect::<Vec<_>>()}))
}

fn prefill(
    model: &mut Serving,
    chat: &ChatTokenizer,
    limits: spec_replay::Limits,
    lookahead: bool,
) -> Result<Value> {
    let mut panels = Vec::new();
    let mut passed = true;
    let cases = if lookahead {
        [(130, 6), (530, 1)]
    } else {
        [(270, 6), (1075, 1)]
    };
    for (lines, count) in cases {
        let mut samples = Vec::new();
        for sample in 0..count {
            let inventory = (0..lines)
                .map(|bin| format!("Inventory bin {bin:04}: sealed package in good condition.\n"))
                .collect::<String>();
            let prompt = format!(
                "For audit {sample}, the archive label is fern-5186.\n{inventory}What is the label? Reply with only the label."
            );
            let prompt: PromptTokens = chat
                .encode(&chat.render_chat(&[Message::text("user", prompt)], &[], None)?)?
                .into();
            ensure!(prompt.len() > 2 * limits.idle_chunk && prompt.len() + 1 < limits.context);
            let mut run = |enabled| -> Result<_> {
                model.schedule(&[], &[], &[])?;
                model.select_wide_prefill(lookahead || enabled)?;
                let mut scheduler = Scheduler::new_paged_recurrent(
                    limits.pool,
                    limits.slots,
                    limits.context,
                    limits.context,
                )?;
                scheduler.set_chunks(limits.idle_chunk, limits.mixed_chunk)?;
                let started = Instant::now();
                scheduler
                    .submit(Pending {
                        id: 0,
                        prompt: prompt.clone(),
                        max_output: 1,
                        scope: sha_bytes(&[sample as u8]),
                        received: started,
                    })
                    .map_err(|e| anyhow::anyhow!("prefill replay admission failed: {e:?}"))?;
                let mut forwarded = 0;
                let mut max_rows = 0;
                loop {
                    let turn = scheduler.next_turn()?;
                    let (live, retained) = scheduler.state_owners();
                    ensure!(turn.admitted.iter().all(|j| j.restore_state.is_none()));
                    model.schedule(&live, &[], &retained)?;
                    let batch = turn.batch.context("missing prompt batch")?;
                    ensure!(batch.items.len() == 1, "expected one prompt");
                    let rows = batch.items[0].tokens.len();
                    forwarded += rows;
                    max_rows = max_rows.max(rows);
                    if lookahead && enabled {
                        model.prepare_prefill(&batch, &scheduler);
                    }
                    let mut output = model.forward(&batch)?;
                    scheduler.completed(batch)?;
                    if !output.is_empty() {
                        ensure!(output.len() == 1 && forwarded == prompt.len());
                        return Ok((
                            output.pop().unwrap().1,
                            started.elapsed().as_secs_f64(),
                            max_rows,
                        ));
                    }
                }
            };
            let (before, a, rows_a) = run(false)?;
            let (candidate, b, rows_b) = run(true)?;
            let (after, c, rows_c) = run(false)?;
            let exact = !before.is_empty()
                && before.len() == candidate.len()
                && before.len() == after.len()
                && before
                    .iter()
                    .zip(&candidate)
                    .zip(&after)
                    .all(|((x, y), z)| {
                        x.is_finite() && x.to_bits() == y.to_bits() && x.to_bits() == z.to_bits()
                    });
            passed &= exact && rows_a == limits.idle_chunk && rows_b == rows_a && rows_c == rows_a;
            samples.push(json!({"prompt_tokens":prompt.len(),"max_panel_rows":rows_b,
                "logits":before.len(),"exact":exact,"input_to_logits_seconds":[a,b,c]}));
        }
        panels.push(json!(samples));
    }
    Ok(json!({"passed":passed,"samples":panels}))
}

fn run(dir: &Path, draft: usize, trial: Trial) -> Result<Value> {
    let gpu = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some() && gpu.starts_with("GPU-") && !gpu.contains(',')
    );
    let layout = DecoderLayout::read(dir)?;
    ensure!(layout.is_qwen4_moe(), "expected a native Qwen4 MoE pack");
    let chat = ChatTokenizer::load_qwen4(dir)?;
    let generation: Value =
        serde_json::from_reader(File::open(dir.join("generation_config.json"))?)?;
    let stops: Vec<u32> = serde_json::from_value(generation["eos_token_id"].clone())?;
    let wide_trial = trial == Trial::WideDecode;
    let lookahead = trial == Trial::PleLookahead;
    let prefill_trial = matches!(trial, Trial::WidePrefill | Trial::PleLookahead);
    let depth_trial = trial == Trial::DraftDepths;
    let qsa_trial = matches!(
        trial,
        Trial::CompactQsa | Trial::WideQsa | Trial::PrunedQsa | Trial::QsaSweep
    );
    let limits = spec_replay::Limits {
        context: if qsa_trial {
            65_536
        } else if prefill_trial {
            32_768
        } else {
            4096
        },
        pool: if qsa_trial || prefill_trial {
            65_536
        } else {
            16_384
        },
        slots: SLOTS,
        idle_chunk: if qsa_trial || prefill_trial {
            512
        } else {
            CHUNK
        },
        mixed_chunk: 128,
        steps: if depth_trial { 28 } else { 16 },
    };
    let start = Instant::now();
    let mut pipeline = Pipeline::load(
        dir,
        &[gpu],
        Limits {
            context: limits.context,
            pool: limits.pool,
            rows: limits.idle_chunk,
            slots: Serving::state_slots(SLOTS),
            rewind: draft,
            cache_encoding: Encoding::Rotated,
            partitioned_projections: false,
            vision: false,
            draft: (draft > 0).then_some(DraftLimits {
                active_slots: SLOTS,
                depth: draft,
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
    let resident_bytes = pipeline.resident_bytes()?;
    let mut model = Serving::new(pipeline, SLOTS)?;
    model.select_prefetched_projections(true)?;
    model.select_wide_prefetch(wide_trial || prefill_trial || depth_trial || qsa_trial)?;
    model.select_wide_prefill(depth_trial || qsa_trial)?;
    model.select_batched_head(false)?;
    model.select_compact_qsa(false)?;
    model.warmup(stops[0])?;
    if qsa_trial {
        return qsa_prefill(&mut model, &chat, limits.idle_chunk, trial);
    }
    let load = start.elapsed().as_secs_f64();
    let check = chat.encode(&chat.render_chat(
        &[Message::text(
            "user",
            "What is thirteen plus twenty-nine? Reply with just the number.",
        )],
        &[],
        None,
    )?)?;
    let check = spec_replay::decode(&mut model, &[check.into()], &stops, 0, limits)?;
    let mut decoder = chat.decoder();
    let mut answer = String::new();
    for &token in check[0].ids.iter().take_while(|id| !stops.contains(id)) {
        if let Some(piece) = decoder.step(token)? {
            answer.push_str(&piece);
        }
    }
    answer.push_str(decoder.finish().unwrap_or(""));
    let correct = answer.trim().trim_end_matches('.').trim() == "42";
    if depth_trial {
        let mut result = draft_depths(&mut model, &chat, &stops, limits, draft)?;
        result["passed"] = json!(result["passed"] == true && correct);
        result["arithmetic_correct"] = json!(correct);
        result["context"] = json!(limits.context);
        return Ok(result);
    }
    if prefill_trial {
        let mut result = prefill(&mut model, &chat, limits, lookahead)?;
        result["passed"] = json!(result["passed"] == true && correct);
        result["arithmetic_correct"] = json!(correct);
        result["context"] = json!(limits.context);
        result["kv_tokens"] = json!(limits.pool);
        result["draft_depth"] = json!(draft);
        result["load_seconds"] = json!(load);
        result["resident_bytes"] = json!(resident_bytes);
        return Ok(result);
    }

    let mut panels = Vec::new();
    let mut exact = true;
    for width in [1, SLOTS] {
        let mut samples = Vec::new();
        for sample in 0..TOPICS.len() {
            let prompts = (0..width).map(|lane| {
                let prompt = Message::text("user", format!(
                    "Write a detailed explanation of how {} works. Begin with its main parts.",
                    TOPICS[(sample + lane) % TOPICS.len()],
                ));
                Ok(chat.encode(&chat.render_chat(&[prompt], &[], None)?)?.into())
            }).collect::<Result<Vec<_>>>()?;
            let mut replay = |paired, wide, depth| -> Result<_> {
                model.schedule(&[], &[], &[])?;
                model.select_paired_expert_projections(paired)?;
                model.select_wide_prefetch(wide)?;
                let begin = Instant::now();
                let rows = spec_replay::decode(&mut model, &prompts, &stops, depth, limits)?;
                let count = rows.iter().map(|row| row.ids.len()).sum::<usize>();
                Ok((rows, count as f64 / begin.elapsed().as_secs_f64()))
            };
            let control_depth = if wide_trial { draft } else { 0 };
            let (before, a) = replay(false, false, control_depth)?;
            let candidate_settings = if wide_trial {
                vec![(false, true, draft)]
            } else if draft == 0 {
                vec![(true, false, 0)]
            } else {
                (1..=draft).map(|depth| (false, false, depth)).collect()
            };
            let candidates = candidate_settings.into_iter().map(|(paired, wide, depth)| {
                let (rows, speed) = replay(paired, wide, depth)?;
                let comparisons = before.iter().zip(&rows)
                    .map(|(base, row)| spec_replay::compare(base, row))
                    .collect::<Vec<_>>();
                let lanes = comparisons.iter().filter(|v| v["exact"] == true).count();
                exact &= lanes == width;
                Ok(json!({"depth":depth,"paired":paired,"wide":wide,"tok_s":speed,"exact_lanes":lanes,
                    "emitted":rows.iter().map(|r|r.ids.len()).sum::<usize>(),
                    "proposed":comparisons.iter().filter_map(|v|v["proposed"].as_u64()).sum::<u64>(),
                    "accepted":comparisons.iter().filter_map(|v|v["accepted"].as_u64()).sum::<u64>()}))
            }).collect::<Result<Vec<_>>>()?;
            let (after, c) = replay(false, false, control_depth)?;
            exact &= before.iter().zip(&after).all(|(a, b)| a.ids == b.ids);
            samples.push(json!({"control_before_tok_s":a,"control_after_tok_s":c,
                "candidates":candidates}));
        }
        panels.push(json!({"width":width,"samples":samples}));
    }
    let long = if wide_trial {
        let inventory = (0..220)
            .map(|bin| format!("Inventory bin {bin:04}: sealed package in good condition.\n"))
            .collect::<String>();
        let query = format!(
            "The archive label is fern-5186.\n{inventory}What is the archive label? Reply with just the label."
        );
        let ids = chat.encode(&chat.render_chat(&[Message::text("user", query)], &[], None)?)?;
        let mut long_limits = limits;
        long_limits.steps = 8;
        ensure!(ids.len() > 2048 && ids.len() + long_limits.steps <= long_limits.context);
        let tokens = ids.len();
        let prompts = [ids.into()];
        let mut long_replay = |enabled| -> Result<_> {
            model.schedule(&[], &[], &[])?;
            model.select_wide_prefetch(enabled)?;
            let begin = Instant::now();
            let result = spec_replay::decode(&mut model, &prompts, &stops, draft, long_limits)?;
            Ok((result, begin.elapsed().as_secs_f64()))
        };
        let (before, a) = long_replay(false)?;
        let (candidate, b) = long_replay(true)?;
        let (after, c) = long_replay(false)?;
        let same = before[0].ids == candidate[0].ids && before[0].ids == after[0].ids;
        exact &= same;
        Some(json!({"prompt_tokens":tokens,"greedy_exact":same,"bracketed_seconds":[a,b,c]}))
    } else {
        None
    };
    Ok(
        json!({"passed": exact && correct,"greedy_exact":exact,"arithmetic_correct":correct,
        "load_seconds":load,"resident_bytes":resident_bytes,"context":limits.context,
        "kv_tokens":limits.pool,"draft_depth":draft,"wide_trial":wide_trial,
        "panels":panels,"long":long}),
    )
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let dir = args.next().context("checkpoint directory")?;
    let report = args.next().context("report path")?;
    let draft = args
        .next()
        .map(|s| s.to_string_lossy().parse())
        .transpose()?
        .unwrap_or(0);
    let trial = match args.next().as_deref() {
        None => Trial::Draft,
        Some(flag) if flag == "--wide-prefetch" => Trial::WideDecode,
        Some(flag) if flag == "--wide-prefill" => Trial::WidePrefill,
        Some(flag) if flag == "--ple-lookahead" => Trial::PleLookahead,
        Some(flag) if flag == "--draft-depths" => Trial::DraftDepths,
        Some(flag) if flag == "--compact-qsa" => Trial::CompactQsa,
        Some(flag) if flag == "--wide-qsa" => Trial::WideQsa,
        Some(flag) if flag == "--pruned-qsa" => Trial::PrunedQsa,
        Some(flag) if flag == "--qsa-sweep" => Trial::QsaSweep,
        Some(_) => anyhow::bail!("unexpected Qwen4 replay mode"),
    };
    let result = run(Path::new(&dir), draft, trial)
        .unwrap_or_else(|err| json!({"passed":false,"failure_site":format!("{err:#}")}));
    let mut out = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(report)?;
    serde_json::to_writer_pretty(&mut out, &result)?;
    writeln!(out)?;
    ensure!(result["passed"] == true, "Qwen4 replay failed");
    Ok(())
}
