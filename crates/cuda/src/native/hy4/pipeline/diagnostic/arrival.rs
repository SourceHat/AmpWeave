use super::{Head, Observation, Pipeline, Score, Segment, Trace, differences, pick};
use ampweave_core::ampweave::PAGE;
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::time::Instant;

const PEER: usize = 0;
const PROBE: usize = 1;

#[derive(Clone, Copy)]
struct Layout {
    pack_prefill: bool,
    pack_decode: bool,
    probe_first: bool,
}

const SERIAL: Layout = Layout {
    pack_prefill: false,
    pack_decode: false,
    probe_first: false,
};

#[derive(Clone, Copy, Default)]
struct PrefillMath {
    stable_projections: bool,
    stable_reads: bool,
    preserve_lanes: bool,
}

#[derive(Default)]
struct Lane {
    picks: Vec<u32>,
    scores: Vec<Vec<f32>>,
    prefill: Trace,
    first_decode: Trace,
}

fn turn(
    model: &mut Pipeline,
    segments: &[Segment<'_>],
    joined: bool,
    decode: bool,
    trace: Option<(usize, &mut Trace)>,
) -> Result<Vec<(usize, Vec<f32>)>> {
    let mut trace = trace;
    let traced_slot = trace.as_ref().map(|(slot, _)| *slot);
    let mut run = |segments: &[Segment<'_>]| {
        let mut end = 0;
        let row = segments.iter().find_map(|segment| {
            end += segment.tokens.len();
            (Some(segment.slot) == traced_slot).then_some(end - 1)
        });
        let logits = model.verify_output(
            segments,
            128,
            decode,
            Head::score,
            |_| {
                Ok(segments
                    .iter()
                    .map(|segment| segment.tokens.len())
                    .collect())
            },
            |layer, site, gpu, values, width, _| {
                if let (Some(row), Some((_, trace))) = (row, trace.as_mut()) {
                    let start = row * width;
                    trace.push(Observation {
                        layer,
                        site,
                        width,
                        words: gpu.download_view(&values.slice(start..start + width))?,
                    });
                }
                Ok(())
            },
        )?;
        ensure!(logits.len() == segments.len(), "missing arrival scores");
        Ok(segments
            .iter()
            .map(|s| s.slot)
            .zip(logits)
            .collect::<Vec<_>>())
    };
    if joined {
        run(segments)
    } else {
        let mut scores = Vec::new();
        for segment in segments {
            scores.extend(run(std::slice::from_ref(segment))?);
        }
        Ok(scores)
    }
}

fn rollout(
    model: &mut Pipeline,
    prompts: [&[u32]; 2],
    steps: usize,
    layout: Layout,
    replay: Option<&[Lane; 2]>,
    math: PrefillMath,
    trace_slot: Option<usize>,
) -> Result<[Lane; 2]> {
    let mut lanes: [Lane; 2] = std::array::from_fn(|_| Lane::default());
    let mut history = [Vec::new(), Vec::new()];
    let pages = [[0_u32], [1]];
    model.reset(PEER)?;
    model.reset(PROBE)?;
    let order = if layout.probe_first {
        [PROBE, PEER]
    } else {
        [PEER, PROBE]
    };
    let eos = model.eos();
    for step in 0..steps {
        let prefill = step == 0;
        if step <= 1 {
            model.set_stable_projections(prefill && math.stable_projections);
            model.set_stable_prefill_reads(prefill && math.stable_reads);
            model.set_preserve_prefill_lanes(prefill && math.preserve_lanes);
        }
        let input = if prefill {
            [None, None]
        } else {
            let source = replay.unwrap_or(&lanes);
            std::array::from_fn(|slot| {
                source[slot]
                    .picks
                    .get(step - 1)
                    .copied()
                    .filter(|&token| token != eos)
                    .map(|token| [token])
            })
        };
        let segments = order
            .iter()
            .filter_map(|&slot| {
                let tokens = if prefill {
                    prompts[slot]
                } else {
                    &input[slot].as_ref()?[..]
                };
                let prior = &history[slot];
                Some(Segment {
                    slot,
                    start: prior.len(),
                    preceding: &prior[prior.len().saturating_sub(model.lookback())..],
                    tokens,
                    pages: &pages[slot],
                    positions: None,
                    score: Score::Last,
                })
            })
            .collect::<Vec<_>>();
        if segments.is_empty() {
            break;
        }
        let trace = match (trace_slot, step) {
            (Some(slot), 0) => Some((slot, &mut lanes[slot].prefill)),
            (Some(slot), 1) => Some((slot, &mut lanes[slot].first_decode)),
            _ => None,
        };
        let joined = if prefill {
            layout.pack_prefill
        } else {
            layout.pack_decode
        };
        for (slot, scores) in turn(model, &segments, joined, !prefill, trace)? {
            let lane = &mut lanes[slot];
            lane.picks.push(pick(&scores)?);
            lane.scores.push(scores);
        }
        for slot in order {
            if prefill {
                history[slot].extend_from_slice(prompts[slot]);
            } else if let Some([token]) = input[slot] {
                history[slot].push(token);
            }
        }
    }
    Ok(lanes)
}

fn summarize(baseline: &Lane, candidate: &Lane) -> Result<Value> {
    ensure!(
        !baseline.scores.is_empty() && baseline.scores.len() == candidate.scores.len(),
        "arrival comparison has different score counts"
    );
    let mut first_score_change = None;
    let mut worst_relative_rms = 0.0_f64;
    for (step, (a, b)) in baseline.scores.iter().zip(&candidate.scores).enumerate() {
        ensure!(a.len() == b.len(), "arrival vocabulary sizes differ");
        if a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()) {
            continue;
        }
        first_score_change.get_or_insert(step);
        let (err, norm) = a.iter().zip(b).fold((0., 0.), |(err, norm), (&a, &b)| {
            let (a, b) = (f64::from(a), f64::from(b));
            (err + (a - b).powi(2), norm + a.powi(2))
        });
        worst_relative_rms = worst_relative_rms.max((err / norm.max(1e-30)).sqrt());
    }
    let first_pick_change = baseline
        .picks
        .iter()
        .zip(&candidate.picks)
        .position(|(a, b)| a != b);
    let margins = first_pick_change.map(|step| {
        let a = baseline.picks[step] as usize;
        let b = candidate.picks[step] as usize;
        [
            baseline.scores[step][a] - baseline.scores[step][b],
            candidate.scores[step][b] - candidate.scores[step][a],
        ]
    });
    let trace = |a: &Trace, b: &Trace| -> Result<Value> {
        if a.is_empty() && b.is_empty() {
            return Ok(Value::Null);
        }
        let (first, residuals) = differences(b, 0, a)?;
        Ok(json!({"first_change": first, "different_layer_residuals": residuals}))
    };
    Ok(json!({
        "scored_steps": baseline.scores.len(), "first_score_change": first_score_change,
        "first_pick_change": first_pick_change, "winner_margins": margins,
        "worst_relative_rms": worst_relative_rms,
        "last_prompt_row": trace(&baseline.prefill, &candidate.prefill)?,
        "first_decode_row": trace(&baseline.first_decode, &candidate.first_decode)?,
    }))
}

fn pair(baseline: &[Lane; 2], candidate: &[Lane; 2]) -> Result<Value> {
    let peer = summarize(&baseline[PEER], &candidate[PEER])?;
    let probe = summarize(&baseline[PROBE], &candidate[PROBE])?;
    let exact = [&peer, &probe]
        .into_iter()
        .all(|lane| lane["first_score_change"].is_null());
    Ok(json!({"peer":peer, "probe":probe, "exact":exact}))
}

/// Compare independent and packed lanes using the same forced continuation.
/// The report retains positions and differences, never the scored vocabulary or token IDs.
pub fn prefill_arrivals(
    model: &mut Pipeline,
    prompts: [&[u32]; 2],
    steps: usize,
    stable_projections: bool,
    stable_prefill_reads: bool,
    preserve_lanes: bool,
) -> Result<Value> {
    ensure!(
        steps > 1
            && model.draft_depth() > 0
            && prompts
                .iter()
                .all(|p| p.len() > 1 && p.len() + steps <= PAGE),
        "arrival diagnostic requires two short prompts on the drafted-capable target"
    );
    let math = PrefillMath {
        stable_projections,
        stable_reads: stable_prefill_reads,
        preserve_lanes,
    };
    let started = Instant::now();
    let baseline = rollout(model, prompts, steps, SERIAL, None, math, None)?;
    let baseline_seconds = started.elapsed().as_secs_f64();
    let incumbent = if stable_projections || stable_prefill_reads || preserve_lanes {
        let started = Instant::now();
        let original = rollout(
            model,
            prompts,
            steps,
            SERIAL,
            Some(&baseline),
            PrefillMath::default(),
            None,
        )?;
        let seconds = started.elapsed().as_secs_f64();
        Some(json!({"seconds":seconds, "versus_stable":pair(&baseline, &original)?}))
    } else {
        None
    };
    let control = pair(
        &baseline,
        &rollout(model, prompts, steps, SERIAL, Some(&baseline), math, None)?,
    )?;
    let mut rows = Vec::new();
    let mut first_divergence = None;
    for (pack_prefill, pack_decode, probe_first) in [
        (true, false, false),
        (false, true, false),
        (true, true, false),
        (true, true, true),
    ] {
        let layout = Layout {
            pack_prefill,
            pack_decode,
            probe_first,
        };
        let started = Instant::now();
        let candidate = rollout(model, prompts, steps, layout, Some(&baseline), math, None)?;
        let seconds = started.elapsed().as_secs_f64();
        let comparison = pair(&baseline, &candidate)?;
        if first_divergence.is_none() {
            let changed = [("peer", PEER), ("probe", PROBE)]
                .into_iter()
                .filter_map(|(key, slot)| {
                    comparison[key]["first_score_change"]
                        .as_u64()
                        .map(|step| (step, slot))
                })
                .min();
            if let Some((step, slot)) = changed {
                let a = rollout(model, prompts, 2, SERIAL, Some(&baseline), math, Some(slot))?;
                let b = rollout(model, prompts, 2, layout, Some(&baseline), math, Some(slot))?;
                first_divergence = Some(json!({
                    "layout_index":rows.len(), "slot":slot, "step":step,
                    "first_two_steps":summarize(&a[slot], &b[slot])?,
                }));
            }
        }
        rows.push(json!({
            "packed_prefill":pack_prefill, "packed_decode":pack_decode, "probe_first":probe_first,
            "seconds":seconds, "comparison":comparison,
        }));
    }
    Ok(json!({
        "prompt_lengths": prompts.map(<[u32]>::len),
        "stable_projections":stable_projections,"stable_prefill_reads":stable_prefill_reads,
        "preserve_lanes":preserve_lanes,
        "baseline_seconds":baseline_seconds, "ordinary_decode":true,
        "incumbent_serial":incumbent,"control":control,"placements":rows,
        "first_divergence":first_divergence,
    }))
}

/// Compare first-token wave times while all three arms share one resident model.
pub fn prefill_latency_panel(
    model: &mut Pipeline,
    prompts: [&[u32]; 2],
    preserve_lanes: bool,
) -> Result<Value> {
    ensure!(prompts.iter().all(|p| (2..=PAGE).contains(&p.len())));
    let candidate_math = PrefillMath {
        stable_projections: !preserve_lanes,
        stable_reads: !preserve_lanes,
        preserve_lanes,
    };
    let oracle = rollout(model, prompts, 1, SERIAL, None, candidate_math, None)?;
    let ordinary = PrefillMath::default();
    let mut orders = Vec::new();
    for probe_first in [false, true] {
        let packed = Layout {
            pack_prefill: true,
            pack_decode: false,
            probe_first,
        };
        let control = (SERIAL, ordinary);
        let candidate = (packed, candidate_math);
        let mut arm = |(layout, math)| {
            let start = Instant::now();
            let scored = rollout(model, prompts, 1, layout, None, math, None)?;
            Ok::<_, anyhow::Error>((start.elapsed().as_secs_f64() * 1000., scored))
        };
        let (_, incumbent) = arm(control)?;
        let (_, warmed) = arm(candidate)?;
        let parity = pair(&oracle, &warmed)?;
        let mut samples = Vec::new();
        let mut exact = parity["exact"].as_bool() == Some(true);
        for _ in 0..6 {
            let (a, _) = arm(control)?;
            let (b, observed) = arm(candidate)?;
            let (c, _) = arm(control)?;
            exact &= oracle.iter().zip(&observed).all(|(expected, got)| {
                expected.scores[0]
                    .iter()
                    .zip(&got.scores[0])
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            });
            samples.push([a, b, c]);
        }
        orders.push(json!({"probe_first":probe_first, "exact":exact,
            "versus_candidate_serial":parity, "versus_ordinary_serial":pair(&incumbent,&warmed)?,
            "ordinary_packed_ordinary_ms":samples}));
    }
    Ok(
        json!({"prompt_lengths":prompts.map(<[u32]>::len),"preserve_lanes":preserve_lanes,"orders":orders}),
    )
}

/// Exercise the first speculative verification after ordinary and packed prefill.
pub fn packed_draft_panel(model: &mut Pipeline, prompts: [&[u32]; 2]) -> Result<Value> {
    let width = model.draft_depth() + 1;
    ensure!(width > 1 && prompts.iter().all(|p| p.len() + width <= PAGE));
    let mut arm = |layout: Layout| {
        let math = PrefillMath {
            preserve_lanes: layout.pack_prefill,
            ..Default::default()
        };
        let state = rollout(model, prompts, 1, layout, None, math, None)?;
        let first = state.map(|lane| lane.picks[0]);
        let requests = std::array::from_fn::<_, 2, _>(|i| (i, prompts[i].len(), first[i]));
        let proposals = model.propose(&requests, width)?;
        ensure!(proposals.len() == 2 && proposals.iter().all(|p| p.len() + 1 == width));
        let eos = model.eos();
        let input = std::array::from_fn::<_, 2, _>(|i| {
            std::iter::once(first[i])
                .chain(proposals[i].iter().copied().take_while(|&t| t != eos))
                .collect::<Vec<_>>()
        });
        let pages = [[0_u32], [1]];
        let lookback = model.lookback();
        let segments = std::array::from_fn::<_, 2, _>(|i| Segment {
            slot: i,
            start: prompts[i].len(),
            preceding: &prompts[i][prompts[i].len().saturating_sub(lookback)..],
            tokens: &input[i],
            pages: &pages[i],
            positions: None,
            score: Score::All,
        });
        let mut kept = [0; 2];
        let verified = model.verify_greedy(&segments, |winners| {
            let mut offset = 0;
            for (ids, count) in input.iter().zip(&mut kept) {
                let picks = &winners[offset..offset + ids.len()];
                ensure!(
                    picks.iter().all(Option::is_some),
                    "invalid HY4 fixture target"
                );
                *count = 1 + ids[1..]
                    .iter()
                    .zip(picks)
                    .take_while(|&(&a, &b)| Some(a) == b)
                    .count();
                offset += ids.len();
            }
            Ok(kept.to_vec())
        })?;
        let cursors_match = (0..2).all(|i| model.position(i) == Some(prompts[i].len() + kept[i]));
        Ok::<_, anyhow::Error>((first, proposals, verified, kept, cursors_match))
    };
    let (first, proposals, verified, kept, committed) = arm(SERIAL)?;
    let mut results = Vec::new();
    for probe_first in [false, true] {
        let (new_first, new_proposals, new_verified, new_kept, new_committed) = arm(Layout {
            pack_prefill: true,
            probe_first,
            ..SERIAL
        })?;
        results.push(
            json!({"probe_first":probe_first,"first_tokens_exact":first==new_first,
            "proposals_exact":proposals==new_proposals,"verification_exact":verified==new_verified,
            "committed_rows_exact":kept==new_kept && committed && new_committed,
            "verified_rows":new_verified.len(),"accepted_rows":new_kept}),
        );
    }
    Ok(json!({"draft_depth":width-1,"orders":results}))
}

/// Check one four-request wave at the same ordinary math and saved slot geometry.
pub fn packed_four_panel(model: &mut Pipeline, prompts: [&[u32]; 4]) -> Result<Value> {
    let pages = [[0_u32], [1], [2], [3]];
    let mut arm = |order: [usize; 4], packed: bool| {
        model.set_stable_projections(false);
        model.set_stable_prefill_reads(false);
        model.set_preserve_prefill_lanes(packed);
        for slot in 0..4 {
            model.reset(slot)?;
        }
        let segments = order.map(|slot| Segment {
            slot,
            start: 0,
            preceding: &[],
            tokens: prompts[slot],
            pages: &pages[slot],
            positions: None,
            score: Score::Last,
        });
        let mut scores = turn(model, &segments, packed, false, None)?;
        scores.sort_unstable_by_key(|(slot, _)| *slot);
        Ok::<_, anyhow::Error>(scores)
    };
    let solo = arm([0, 1, 2, 3], false)?;
    let mut trials = Vec::new();
    for order in [[0, 1, 2, 3], [3, 2, 1, 0]] {
        let packed = arm(order, true)?;
        let exact = solo
            .iter()
            .zip(&packed)
            .map(|((i, a), (j, b))| {
                i == j
                    && a.len() == b.len()
                    && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
            })
            .collect::<Vec<_>>();
        ensure!(exact.len() == 4 && solo.len() == packed.len());
        trials.push(json!({"order":order,"exact":exact}));
    }
    Ok(json!({"prompt_lengths":prompts.map(<[u32]>::len),"orders":trials}))
}
