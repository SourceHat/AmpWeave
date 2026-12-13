//! Compare native Qwen4 MTP and decode paths with identical sampling seeds.

#[cfg(feature = "native")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Trial {
    Draft,
    Parallel,
    Recurrent,
    PairedExperts,
    FastPaths,
    Int8Head,
    Int8Experts,
    CompactScores,
    MixedCompactScores,
    SelectiveRetry,
}
#[cfg(feature = "native")]
#[path = "../src/sampling.rs"]
mod sampling;

#[cfg(feature = "native")]
#[path = "../src/verification.rs"]
mod verification;

#[cfg(feature = "native")]
#[allow(dead_code)]
#[path = "../../cuda/examples/support/spec_replay.rs"]
mod spec_replay;

#[cfg(feature = "native")]
mod native {
    use super::{
        sampling::{Sampler, compact_cutoff},
        spec_replay, verification,
    };
    use ampweave_core::{
        chat::{ChatTokenizer, Message},
        flash_next::DecoderLayout,
        scheduler::{
            Batch, CompactDraft, CompactDraftLane, DraftLane, DraftPick, GenerationRow,
            PromptTokens, RequestId, SampledDraft, ScoreRow, SnapshotKey,
        },
    };
    use ampweave_cuda::native::{
        flash_next::{
            pipeline::{DraftExpertPrecision, DraftLimits, Limits, Pipeline, Transport},
            serving::Serving,
        },
        inkling_q8::Encoding,
    };
    use anyhow::{Context, Result, ensure};
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use serde_json::{Value, json};
    use std::{env, fs::File, path::Path};

    const DEPTH: usize = 2;
    const SLOTS: usize = 4;
    const MAX_SLOTS: usize = 8;
    const REQUESTS: [&str; 6] = [
        "Write a Python function to merge two sorted lists. Give code first.",
        "Explain how a lens makes an image. Begin with the main components.",
        "Write Rust code to count duplicate numbers in a slice.",
        "Explain binary search and illustrate it with a small example.",
        "Write a SQL query to count books by author, including authors with no books.",
        "Derive the equation for the period of a pendulum. Show your work.",
    ];

    struct Sampled<'a> {
        model: &'a mut Serving,
        sampler: Sampler,
        rng: [ChaCha8Rng; MAX_SLOTS],
        temperature: f64,
        top_p: f64,
        eos: &'a [u32],
        parallel: bool,
        compact_enabled: bool,
        batch_retry: bool,
        mixed: bool,
        compact_sampler: Sampler,
        compact_turns: [usize; 2],
        full_score_rows: usize,
    }

    impl spec_replay::Replay for Sampled<'_> {
        fn schedule(
            &mut self,
            live: &[RequestId],
            restore: &[(RequestId, SnapshotKey)],
            retained: &[SnapshotKey],
        ) -> Result<()> {
            self.model.schedule(live, restore, retained)
        }

        fn generate(
            &mut self,
            batch: &Batch,
            limits: &[usize],
        ) -> Result<Vec<(RequestId, GenerationRow)>> {
            let lanes = batch
                .items
                .iter()
                .map(|w| !self.mixed || w.id != 1)
                .collect::<Vec<_>>();
            let filtered;
            let limits = if self.mixed {
                filtered = batch
                    .items
                    .iter()
                    .zip(limits)
                    .map(|(work, &depth)| if work.id == 2 { 0 } else { depth })
                    .collect::<Vec<_>>();
                &filtered
            } else {
                limits
            };
            let cutoffs = vec![compact_cutoff(self.temperature); batch.items.len()];
            let states = if self.compact_enabled {
                batch
                    .items
                    .iter()
                    .map(|w| {
                        Some(verification::CompactState {
                            temperature: self.temperature,
                            top_p: self.top_p,
                            top_k: None,
                            rng: self.rng[w.id as usize].clone(),
                        })
                    })
                    .collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            let mut turns = [0, 0];
            let mut updates = Vec::new();
            let mut compact = |drafts: &[CompactDraftLane<'_>]| {
                turns[0] += 1;
                let (mut results, tentative) = verification::verify_compact(
                    &mut self.compact_sampler,
                    drafts,
                    &states,
                    self.eos,
                );
                if results.iter().all(Option::is_some) {
                    turns[1] += 1;
                }
                if self.batch_retry && results.iter().any(Option::is_none) {
                    results.iter_mut().for_each(|slot| *slot = None);
                } else {
                    updates.extend(tentative);
                }
                Ok(results)
            };
            let mut verify = |drafts: &[DraftLane<'_>]| {
                self.full_score_rows += drafts.iter().map(|lane| lane.scores.len()).sum::<usize>();
                if self.parallel
                    && let Some(pool) = verification::pool_for(drafts)
                {
                    let mut tasks = drafts
                        .iter()
                        .map(|&lane| verification::Task {
                            lane,
                            temperature: self.temperature,
                            top_p: self.top_p,
                            top_k: None,
                            rng: self.rng[batch.items[lane.index].id as usize].clone(),
                        })
                        .collect::<Vec<_>>();
                    let resolved = verification::finish(pool, &mut tasks, self.eos);
                    for task in tasks {
                        let id = batch.items[task.lane.index].id as usize;
                        self.rng[id] = task.rng;
                    }
                    return Ok(resolved);
                }
                Ok(drafts
                    .iter()
                    .map(|&lane| {
                        lane.verify(|values| {
                            let token = self
                                .sampler
                                .sample(
                                    values,
                                    self.temperature,
                                    self.top_p,
                                    &mut self.rng[batch.items[lane.index].id as usize],
                                )
                                .ok()?;
                            Some(DraftPick {
                                token,
                                terminal: self.eos.contains(&token),
                            })
                        })
                    })
                    .collect())
            };
            let use_draft = limits.iter().any(|&limit| limit > 0);
            let mut rows = self.model.generate_with_sampling(
                batch,
                false,
                limits,
                use_draft.then_some(SampledDraft {
                    lanes: &lanes,
                    verify: &mut verify,
                    compact: self.compact_enabled.then_some(CompactDraft {
                        cutoffs: &cutoffs,
                        verify: &mut compact,
                    }),
                }),
            )?;
            for (index, rng) in updates {
                self.rng[batch.items[index].id as usize] = rng;
            }
            for (count, n) in self.compact_turns.iter_mut().zip(turns) {
                *count += n;
            }
            for (id, row) in &mut rows {
                if let GenerationRow::Single(ScoreRow::Logits(values)) = row {
                    let token = self
                        .sampler
                        .sample(
                            values,
                            if self.mixed && *id == 1 {
                                0.
                            } else {
                                self.temperature
                            },
                            self.top_p,
                            &mut self.rng[*id as usize],
                        )
                        .ok();
                    *row = GenerationRow::Single(ScoreRow::from_pick(token));
                }
            }
            Ok(rows)
        }
    }

    pub(super) fn run(dir: &Path, trial: super::Trial) -> Result<Value> {
        use super::Trial;
        let gpu = env::var("CUDA_VISIBLE_DEVICES")?;
        ensure!(
            env::var_os("MESHIFY_JOB_ID").is_some()
                && gpu.starts_with("GPU-")
                && !gpu.contains(',')
        );
        ensure!(DecoderLayout::read(dir)?.is_qwen4_moe());
        let chat = ChatTokenizer::load_qwen4(dir)?;
        let generation: Value =
            serde_json::from_reader(File::open(dir.join("generation_config.json"))?)?;
        let stops: Vec<u32> = serde_json::from_value(generation["eos_token_id"].clone())?;
        let selective = trial == Trial::SelectiveRetry;
        let slots = if selective { MAX_SLOTS } else { SLOTS };
        let limits = spec_replay::Limits {
            context: 4096,
            pool: 4096 * slots,
            slots,
            idle_chunk: 256,
            mixed_chunk: 128,
            steps: 24,
        };
        let int8_trial = matches!(
            trial,
            Trial::Int8Head
                | Trial::Int8Experts
                | Trial::CompactScores
                | Trial::MixedCompactScores
                | Trial::SelectiveRetry
        );
        let mixed = trial == Trial::MixedCompactScores;
        let mut pipeline = Pipeline::load(
            dir,
            &[gpu],
            Limits {
                context: limits.context,
                pool: limits.pool,
                rows: limits.idle_chunk,
                slots: Serving::state_slots(slots),
                rewind: DEPTH,
                cache_encoding: Encoding::Rotated,
                partitioned_projections: false,
                vision: false,
                draft: Some(DraftLimits {
                    active_slots: slots,
                    depth: DEPTH,
                    int8_head: int8_trial,
                    expert_precision: if trial == Trial::Int8Experts {
                        DraftExpertPrecision::Compare
                    } else {
                        DraftExpertPrecision::Original
                    },
                }),
                vram_limit_bytes: Some(52 << 30),
                reserve_bytes: 2 << 30,
                workspace_bytes: 1 << 30,
            },
            Transport::Host,
        )?;
        pipeline.set_stable_matmul(true);
        let mut model = Serving::new(pipeline, slots)?;
        model.select_prefetched_projections(true)?;
        model.select_mixed_draft(mixed);
        model.warmup(*stops.first().context("missing end token")?)?;
        let mut panels = Vec::new();
        let mut passed = true;
        let settings: &[_] = if selective {
            &[(1.0, 1.0, 6)]
        } else {
            &[(0.6, 0.9, 6), (1.0, 1.0, 2)]
        };
        for &(temperature, top_p, samples) in settings {
            for width in if selective {
                [SLOTS, MAX_SLOTS]
            } else {
                [1, SLOTS]
            } {
                if mixed && width != SLOTS {
                    continue;
                }
                let mut cases = Vec::new();
                for seed in 0..samples {
                    let prompts: Vec<PromptTokens> = (0..width)
                        .map(|lane| {
                            let message =
                                Message::text("user", REQUESTS[(seed + lane) % REQUESTS.len()]);
                            let effort = ((seed + lane) % 3 == 0).then_some("high");
                            Ok(chat
                                .encode(&chat.render_chat(&[message], &[], effort)?)?
                                .into())
                        })
                        .collect::<Result<_>>()?;
                    let mut replay = |depth, candidate: bool| -> Result<_> {
                        model.schedule(&[], &[], &[])?;
                        if trial == Trial::Int8Head {
                            model.select_int8_proposals(candidate)?;
                        }
                        if trial == Trial::Int8Experts {
                            model.select_int8_draft_experts(candidate)?;
                        }
                        model.select_qwen4_recurrent(
                            int8_trial
                                || candidate
                                    && matches!(trial, Trial::Recurrent | Trial::FastPaths),
                        )?;
                        model.select_paired_expert_projections(
                            int8_trial
                                || candidate
                                    && matches!(trial, Trial::PairedExperts | Trial::FastPaths),
                        )?;
                        let parallel = match trial {
                            Trial::Draft => false,
                            Trial::Parallel => candidate,
                            Trial::Recurrent
                            | Trial::PairedExperts
                            | Trial::FastPaths
                            | Trial::Int8Head
                            | Trial::Int8Experts
                            | Trial::CompactScores
                            | Trial::MixedCompactScores
                            | Trial::SelectiveRetry => true,
                        };
                        let mut sampled = Sampled {
                            model: &mut model,
                            sampler: Sampler::default(),
                            rng: std::array::from_fn(|i| {
                                ChaCha8Rng::seed_from_u64((slots * seed + i) as u64)
                            }),
                            temperature,
                            top_p,
                            eos: &stops,
                            parallel,
                            compact_enabled: selective
                                || matches!(
                                    trial,
                                    Trial::CompactScores | Trial::MixedCompactScores
                                ) && candidate,
                            batch_retry: selective && !candidate,
                            mixed,
                            compact_sampler: Sampler::default(),
                            compact_turns: [0, 0],
                            full_score_rows: 0,
                        };
                        let (lanes, (generated, seconds)) = spec_replay::decode_timed(
                            &mut sampled,
                            &prompts,
                            &stops,
                            depth,
                            limits,
                        )?;
                        ensure!(generated > 0 && seconds > 0.);
                        Ok((
                            lanes,
                            generated,
                            generated as f64 / seconds,
                            sampled.compact_turns,
                            sampled.full_score_rows,
                        ))
                    };
                    let control = if trial == Trial::Draft { 0 } else { DEPTH };
                    if trial != Trial::Draft {
                        // Fetch the same indexed embedding rows before timing either arm.
                        replay(control, false)?;
                    }
                    let (before, count, a, _, full_before) = replay(control, false)?;
                    let (candidate, measured, b, compact_turns, full_candidate) =
                        replay(DEPTH, true)?;
                    let (after, repeated, c, _, full_after) = replay(control, false)?;
                    let target_only_exact = if int8_trial && seed == 0 {
                        let (plain, _, _, _, _) = replay(0, false)?;
                        Some(plain.iter().zip(&candidate).all(|(a, b)| a.ids == b.ids))
                    } else {
                        None
                    };
                    let control_stable = before.iter().zip(&after).all(|(a, b)| a.ids == b.ids);
                    let rounds_exact = trial == Trial::Draft
                        || before
                            .iter()
                            .zip(&candidate)
                            .zip(&after)
                            .all(|((a, b), c)| a.same_rounds(b) && a.same_rounds(c));
                    let compared = before
                        .iter()
                        .zip(&candidate)
                        .map(|(a, b)| spec_replay::compare(a, b))
                        .collect::<Vec<_>>();
                    let exact = compared.iter().all(|r| r["exact"] == true);
                    let sum = |key| compared.iter().filter_map(|r| r[key].as_u64()).sum::<u64>();
                    let counts = |which: &[_]| {
                        let mut counts = [0, 0];
                        for (a, b) in before.iter().zip(which) {
                            let lane = spec_replay::compare(a, b);
                            counts[0] += lane["proposed"].as_u64().unwrap_or(0);
                            counts[1] += lane["accepted"].as_u64().unwrap_or(0);
                        }
                        counts
                    };
                    passed &= control_stable
                        && exact
                        && (rounds_exact || matches!(trial, Trial::Int8Head | Trial::Int8Experts))
                        && target_only_exact.unwrap_or(true)
                        && count == measured
                        && count == repeated;
                    cases.push(json!({
                        "control_stable": control_stable, "exact": exact,
                        "rounds_exact": rounds_exact,
                        "target_only_exact": target_only_exact,
                        "draft_counts": [counts(&before), counts(&candidate), counts(&after)],
                        "compact_turns": compact_turns,
                        "full_score_rows": [full_before, full_candidate, full_after],
                        "timed_tokens": [count, measured, repeated],
                        "tok_s": [a, b, c], "proposed": sum("proposed"), "accepted": sum("accepted"),
                        "lanes": compared,
                    }));
                }
                panels.push(json!({
                    "width": width, "temperature": temperature, "top_p": top_p, "samples": cases,
                }));
            }
        }
        Ok(json!({
            "passed": passed, "depth": DEPTH, "panels": panels,
            "parallel_verification": trial == Trial::Parallel,
            "recurrent_fast_path": matches!(trial, Trial::Recurrent | Trial::FastPaths),
            "paired_expert_projections": matches!(trial, Trial::PairedExperts | Trial::FastPaths),
            "primed_embedding_rows": trial != Trial::Draft,
            "int8_proposal_head": int8_trial,
            "int8_draft_experts_trial": trial == Trial::Int8Experts,
            "compact_scores_trial": trial == Trial::CompactScores,
            "mixed_compact_scores_trial": mixed,
            "selective_score_retry_trial": selective,
        }))
    }
}

#[cfg(feature = "native")]
fn main() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use std::{env, fs::OpenOptions, io::Write, path::Path};
    let mut args = env::args_os().skip(1);
    let model = args.next().context("model directory")?;
    let report = args.next().context("report path")?;
    let trial = match args.next().as_deref() {
        None => Trial::Draft,
        Some(flag) if flag == "--parallel-verification" => Trial::Parallel,
        Some(flag) if flag == "--recurrent-fast-path" => Trial::Recurrent,
        Some(flag) if flag == "--paired-expert-projections" => Trial::PairedExperts,
        Some(flag) if flag == "--combined-fast-paths" => Trial::FastPaths,
        Some(flag) if flag == "--int8-proposal-head" => Trial::Int8Head,
        Some(flag) if flag == "--int8-draft-experts" => Trial::Int8Experts,
        Some(flag) if flag == "--compact-scores" => Trial::CompactScores,
        Some(flag) if flag == "--mixed-compact-scores" => Trial::MixedCompactScores,
        Some(flag) if flag == "--selective-score-retry" => Trial::SelectiveRetry,
        _ => anyhow::bail!("unknown sampled replay mode"),
    };
    let result = native::run(Path::new(&model), trial).unwrap_or_else(
        |error| serde_json::json!({"passed": false, "failure_site": error.to_string()}),
    );
    let mut out = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(report)?;
    serde_json::to_writer_pretty(&mut out, &result)?;
    writeln!(out)?;
    ensure!(result["passed"] == true, "Qwen4 sampled speculation failed");
    Ok(())
}

#[cfg(not(feature = "native"))]
fn main() {}
