use super::*;
use ampweave_core::scheduler::{
    CompactDraft, CompactDraftLane, DraftLane, DraftPick, SampledDraft,
};
use ampweave_core::scheduler::{GenerationRow, ScoreRow};
use serde_json::{Value, json};
use std::cell::Cell;
use std::{fs::OpenOptions, io::Write, path::PathBuf, time::Instant};

fn segment<'a>(slot: usize, previous: &'a [u32], tokens: &'a [u32], score: bool) -> Segment<'a> {
    let position = previous.len();
    let first = (slot * 2) as u32;
    Segment {
        preceding: previous,
        tokens,
        position,
        slot,
        pages: (first..first + (position + tokens.len()).div_ceil(PAGE) as u32).collect(),
        reset: position == 0,
        score,
    }
}

fn logits(row: GenerationRow) -> Result<Vec<f32>> {
    match row {
        GenerationRow::Single(ScoreRow::Logits(values)) => Ok(values),
        _ => anyhow::bail!("mixed Flash Next peer did not receive full target logits"),
    }
}

fn equal(a: &[f32], b: &[f32], stage: &str) -> Result<usize> {
    ensure!(
        a.len() == b.len() && !a.is_empty(),
        "missing {stage} logits"
    );
    let changed = a
        .iter()
        .zip(b)
        .filter(|(x, y)| !x.is_finite() || x.to_bits() != y.to_bits())
        .count();
    ensure!(
        changed == 0,
        "{stage} differs at {changed} of {} words",
        a.len()
    );
    Ok(a.len())
}

fn pick(values: &[f32]) -> Result<u32> {
    ensure!(!values.is_empty() && values.iter().all(|v| v.is_finite()));
    let mut at = 0;
    for i in 1..values.len() {
        if values[i] > values[at] {
            at = i;
        }
    }
    Ok(at as u32)
}

fn probe() -> Result<Value> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    let dir = PathBuf::from(std::env::var_os("AMPWEAVE_QWEN4_MIX_MODEL").context("model")?);
    let mut layout = DecoderLayout::read(&dir)?;
    const LAYERS: usize = 4;
    ensure!(layout.ple_layer < LAYERS && layout.text.layer_types.len() >= LAYERS);
    layout.text.layer_types.truncate(LAYERS);
    layout.text.num_hidden_layers = LAYERS;
    layout.experts.layers = LAYERS;
    let n_vocab = layout.text.vocab_size;
    let load = Instant::now();
    let mut pipeline = Pipeline::load_layout(
        &dir,
        &[uuid],
        Limits {
            context: 2 * PAGE,
            pool: 8 * PAGE,
            rows: 64,
            slots: 4,
            rewind: 2,
            cache_encoding: Encoding::Rotated,
            partitioned_projections: false,
            vision: false,
            draft: Some(DraftLimits {
                active_slots: 4,
                depth: 2,
                int8_head: false,
                expert_precision: Default::default(),
            }),
            vram_limit_bytes: Some(18 << 30),
            reserve_bytes: 2 << 30,
            workspace_bytes: 1 << 30,
        },
        Transport::Host,
        Arc::new(layout),
    )?;
    pipeline.set_stable_matmul(true);
    pipeline.select_prefetched_projections(true);
    let load_seconds = load.elapsed().as_secs_f64();
    let generate = |n: usize, seed: usize| {
        (0..n)
            .map(|i: usize| ((i * 109 + seed * 173) % n_vocab) as u32)
            .collect::<Vec<_>>()
    };
    let initial = [generate(9, 7), generate(13, 23)];
    let inputs = [
        generate(1, 9),
        generate(1, 29),
        generate(37, 3),
        generate(15, 13),
    ];
    let mixed = [
        segment(0, &initial[0], &inputs[0], true),
        segment(1, &initial[1], &inputs[1], true),
        segment(2, &[], &inputs[2], true),
        segment(3, &[], &inputs[3], false),
    ];
    let prime = [
        segment(0, &[], &initial[0], false),
        segment(1, &[], &initial[1], false),
    ];
    pipeline.forward(&prime)?;
    let mut actual = pipeline.generate(&mixed, false, &[2, 0, 0, 0])?.into_iter();
    let Some(GenerationRow::Verified { tokens, proposed }) = actual.next() else {
        anyhow::bail!("greedy lane did not draft in mixed Flash Next batch");
    };
    ensure!(proposed == 2 && !tokens.is_empty());
    let peer = logits(actual.next().context("missing sampled peer")?)?;
    let prefill = logits(actual.next().context("missing scored prefill")?)?;
    ensure!(actual.next().is_none(), "unscored prefill produced logits");

    let mut history = [initial[0].clone(), initial[1].clone(), vec![], vec![]];
    for (history, tokens) in history.iter_mut().zip(&inputs) {
        history.extend(tokens);
    }
    let accepted = tokens.len() - 1;
    history[0].extend_from_slice(&tokens[..accepted]);
    let next = [[tokens[accepted]], [71], [231], [479]];
    let future = (0..4)
        .map(|i| segment(i, &history[i], &next[i], true))
        .collect::<Vec<_>>();
    let actual_future = pipeline.forward(&future)?;

    pipeline.forward(&prime)?;
    let mut reference = pipeline.forward(&mixed)?.into_iter();
    let mut target = reference.next().context("missing target control")?;
    let mut words = equal(
        &peer,
        &reference.next().context("missing peer control")?,
        "mixed sampled peer",
    )?;
    words += equal(
        &prefill,
        &reference.next().context("missing prefill control")?,
        "mixed scored prefill",
    )?;
    ensure!(reference.next().is_none());
    for (part, &token) in tokens.iter().enumerate() {
        ensure!(
            pick(&target)? == token,
            "mixed draft differs from sequential greedy"
        );
        if part < accepted {
            let offset = initial[0].len() + 1 + part;
            target = pipeline
                .forward(&[segment(
                    0,
                    &history[0][..offset],
                    &tokens[part..part + 1],
                    true,
                )])?
                .pop()
                .context("missing sequential greedy control")?;
        }
    }
    let reference_future = pipeline.forward(&future)?;
    ensure!(reference_future.len() == actual_future.len() && actual_future.len() == 4);
    for (a, b) in actual_future.iter().zip(&reference_future) {
        words += equal(a, b, "follow-up")?;
    }

    let compact_calls = Cell::new(0);
    let mut run_mixed = |retry: Option<usize>| -> Result<Vec<GenerationRow>> {
        pipeline.forward(&prime)?;
        let full_lanes = Cell::new(0);
        let mut full = |lanes: &[DraftLane<'_>]| {
            full_lanes.set(full_lanes.get() + lanes.len());
            Ok(lanes
                .iter()
                .map(|lane| {
                    lane.verify(|row| {
                        Some(DraftPick {
                            token: pick(row).ok()?,
                            terminal: false,
                        })
                    })
                })
                .collect())
        };
        let mut compact = |lanes: &[CompactDraftLane<'_>]| {
            compact_calls.set(compact_calls.get() + 1);
            let retry = retry.unwrap_or(0);
            let rows = lanes
                .iter()
                .enumerate()
                .map(|(i, lane)| {
                    if i < retry {
                        return None;
                    }
                    lane.verify(|row| {
                        let token = row
                            .entries
                            .chunks_exact(2)
                            .map(|pair| (pair[0], f32::from_bits(pair[1])))
                            .max_by(|(a, x), (b, y)| {
                                x.partial_cmp(y)
                                    .unwrap_or(std::cmp::Ordering::Equal)
                                    .then_with(|| b.cmp(a))
                            })?
                            .0;
                        Some(DraftPick {
                            token,
                            terminal: false,
                        })
                    })
                })
                .collect::<Vec<_>>();
            ensure!(
                rows.iter().filter(|row| row.is_none()).count() == retry,
                "the narrow greedy probe must fit its compact rows"
            );
            Ok(rows)
        };
        let generated = pipeline.generate_with_sampling(
            &mixed,
            false,
            &[2, 2, 0, 0],
            Some(SampledDraft {
                lanes: &[true; 4],
                verify: &mut full,
                compact: retry.map(|_| CompactDraft {
                    cutoffs: &[-0.001; 4],
                    verify: &mut compact,
                }),
            }),
        )?;
        ensure!(
            full_lanes.get() == retry.unwrap_or(2),
            "full reads must match the retry lanes"
        );
        Ok(generated)
    };
    let baseline = run_mixed(None)?;
    for retry in [0, 1, 3] {
        let result = run_mixed(Some(retry))?;
        ensure!(baseline.len() == 3 && result.len() == baseline.len());
        for (reference, actual) in baseline.iter().zip(&result) {
            match (reference, actual) {
                (
                    GenerationRow::Verified {
                        tokens: a,
                        proposed: n,
                    },
                    GenerationRow::Verified {
                        tokens: b,
                        proposed: m,
                    },
                ) => ensure!(a == b && n == m),
                (
                    GenerationRow::Single(ScoreRow::Logits(a)),
                    GenerationRow::Sampled(b),
                ) => ensure!(pick(a)? == *b, "changed sampled peer pick"),
                _ => anyhow::bail!("mixed compact changed a generation row"),
            }
        }
    }
    ensure!(
        compact_calls.get() == 3,
        "check compact success, partial retry and full retry"
    );
    Ok(
        json!({"passed":true,"layers":LAYERS,"load_seconds":load_seconds,
        "proposed":proposed,"accepted":accepted,"verified_tokens":tokens.len(),
        "score_words":words,"compact_calls":compact_calls.get(),"target_rows":54,"verification_rows":56,"local_model_probe":true}),
    )
}

#[test]
#[ignore = "requires one admitted CUDA card and the original Flash Next weights"]
fn original_mtp_and_four_trunk_layers_preserve_mixed_scores() -> Result<()> {
    let result = probe().unwrap_or_else(|error| {
        json!({
            "passed":false,
            "failure_site":error.to_string(),
            "driver_status":error.downcast_ref::<cudarc::driver::DriverError>().map(|e| e.0 as u32),
        })
    });
    let report = std::env::var_os("AMPWEAVE_QWEN4_MIX_REPORT").context("report path")?;
    let mut out = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(report)?;
    serde_json::to_writer_pretty(&mut out, &result)?;
    writeln!(out)?;
    ensure!(
        result["passed"] == true,
        "Flash Next mixed draft comparison failed"
    );
    Ok(())
}
