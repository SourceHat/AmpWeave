//! Verify resident multi-device placement and prefix continuation on the saved geometry.
use ampweave_core::{
    ampweave::PAGE,
    scheduler::{Batch, GenerationRow, ScoreRow, SnapshotKey, Work},
};
use ampweave_cuda::native::deepseek::{
    pipeline::{Pipeline, Segment, Settings, Transport},
    serving::Serving,
};
use anyhow::{Result, ensure};
use serde_json::json;
use std::{env, io, path::Path, time::Instant};

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    let direct = args.iter().skip(2).any(|s| s == "--require-peer");
    let drafting = args.iter().skip(2).any(|s| s == "--dspark");
    ensure!(
        args.len() == 2 + usize::from(direct) + usize::from(drafting),
        "expected MODEL ENGRAM [--require-peer] [--dspark]"
    );
    let devices = env::var("CUDA_VISIBLE_DEVICES")?
        .split(',')
        .map(str::to_owned)
        .collect::<Vec<_>>();
    ensure!(
        devices.len() == 4 && devices.iter().all(|d| d.starts_with("GPU-")),
        "the saved DeepSeek geometry needs four admitted GPU UUIDs"
    );
    let start = Instant::now();
    let settings = Settings {
        context: 524288,
        kv_tokens: 2097152,
        state_slots: if drafting {
            Serving::state_slots_with_draft(4)
        } else {
            Serving::state_slots(4)
        },
        batch_rows: 1280,
        workspace_bytes: 2048 << 20,
        vram_limit: None,
    };
    let transport = if direct {
        Transport::RequirePeer
    } else {
        Transport::Host
    };
    let model = Path::new(&args[0]);
    let engram = Path::new(&args[1]);
    let engine = if drafting {
        Pipeline::load_drafting(&devices, model, engram, settings, transport, 4)?
    } else {
        Pipeline::load_with_transport(&devices, model, engram, settings, transport)?
    };
    let load_s = start.elapsed().as_secs_f64();
    let prefix = (0..PAGE)
        .map(|i| (262 + i * 151 % 20119) as u32)
        .collect::<Vec<_>>();
    let left = [337, 83, 742];
    let right = [271, 911];
    if drafting {
        return verify_drafting(engine, &prefix, [&left, &right], load_s, direct);
    }
    let mut engine = engine;
    let page_left = [9, 1];
    let page_right = [9, 2];
    let cold = |engine: &mut Pipeline, slot, pages: &[u32], tail: &[u32]| -> Result<Vec<f32>> {
        let ids = [prefix.as_slice(), tail].concat();
        let out = engine.forward(&[Segment {
            slot,
            position: 0,
            preceding: &[],
            tokens: &ids,
            pages,
            score: true,
        }])?;
        Ok(out.into_iter().next().expect("one scored request"))
    };
    let reference = [
        cold(&mut engine, 0, &page_left, &left)?,
        cold(&mut engine, 1, &page_right, &right)?,
    ];
    engine.forward(&[Segment {
        slot: 2,
        position: 0,
        preceding: &[],
        tokens: &prefix,
        pages: &page_left[..1],
        score: false,
    }])?;
    let fork = |engine: &mut Pipeline| -> Result<Vec<Vec<f32>>> {
        engine.restore_prefix(2, 0)?;
        engine.restore_prefix(2, 1)?;
        let lookback = &prefix[prefix.len() - engine.lookback()..];
        engine.forward(&[
            Segment {
                slot: 0,
                position: PAGE,
                preceding: lookback,
                tokens: &left,
                pages: &page_left,
                score: true,
            },
            Segment {
                slot: 1,
                position: PAGE,
                preceding: lookback,
                tokens: &right,
                pages: &page_right,
                score: true,
            },
        ])
    };
    let resumed = fork(&mut engine)?;
    let repeated = fork(&mut engine)?;
    let mut rms = Vec::new();
    let mut finite = true;
    for (a, b) in reference.iter().zip(&resumed) {
        ensure!(
            a.len() == b.len(),
            "DeepSeek vocabulary changed across prefix restore"
        );
        finite &= a.iter().chain(b).all(|v| v.is_finite());
        let residual = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| f64::from(x - y).powi(2))
            .sum::<f64>();
        let signal = a.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
        rms.push((residual / signal.max(1e-30)).sqrt());
    }
    let placement = serde_json::to_value(engine.placement())?;
    let engram_lookback = engine.lookback();
    let mut serving = Serving::new(engine, 4)?;
    serving.warmup(prefix[0])?;
    let key = SnapshotKey {
        request: 11,
        tokens: PAGE,
    };
    serving.schedule(&[key.request], &[], &[])?;
    let saved = serving.forward(&Batch {
        epoch: 1,
        items: vec![Work {
            id: key.request,
            start_pos: 0,
            tokens: prefix,
            pages: vec![page_left[0]].into(),
            logits: false,
            prefill: true,
            save_state: true,
        }],
    })?;
    ensure!(saved.is_empty(), "unexpected DeepSeek prefix logits");
    serving.schedule(&[12, 13], &[(12, key), (13, key)], &[key])?;
    let append = |id, tokens: &[u32], pages: &[u32]| Work {
        id,
        start_pos: PAGE,
        tokens: tokens.to_vec(),
        pages: pages.iter().copied().collect(),
        logits: true,
        prefill: true,
        save_state: false,
    };
    let scores = serving.forward(&Batch {
        epoch: 2,
        items: vec![
            append(12, &left, &page_left),
            append(13, &right, &page_right),
        ],
    })?;
    let scheduler_match = scores.len() == 2
        && scores
            .iter()
            .zip(&resumed)
            .zip([12, 13])
            .all(|(((owner, actual), expected), id)| *owner == id && actual == expected);
    let passed = rms.len() == 2
        && finite
        && resumed == repeated
        && scheduler_match
        && rms.iter().all(|&x| x <= 0.02);
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({
            "passed":passed, "placement":placement, "load_s":load_s, "prefix_tokens":PAGE,
            "relative_rms":rms, "finite":finite, "repeat_exact":resumed==repeated,
            "scheduler_match":scheduler_match, "engram_lookback":engram_lookback,
            "transport":if direct { "verified_peer" } else { "host" },
            "device_count":devices.len(), "context":524288, "kv_tokens":2097152,
        }),
    )?;
    ensure!(passed, "DeepSeek resident prefix validation failed");
    Ok(())
}

#[derive(Default, PartialEq, Eq)]
struct Counts {
    proposed: usize,
    accepted: usize,
    rejected_blocks: usize,
    sampled: usize,
}

fn verify_drafting(
    engine: Pipeline,
    prefix: &[u32],
    tails: [&[u32]; 2],
    load_s: f64,
    peer: bool,
) -> Result<()> {
    let mut engine = Serving::new(engine, 4)?;
    engine.warmup(17)?;
    engine.schedule(&[1], &[], &[])?;
    let key = SnapshotKey {
        request: 1,
        tokens: prefix.len(),
    };
    engine.forward(&Batch {
        epoch: 0,
        items: vec![Work {
            id: 1,
            start_pos: 0,
            tokens: prefix.to_vec(),
            pages: vec![9].into(),
            logits: false,
            prefill: true,
            save_state: true,
        }],
    })?;

    const GENERATED: usize = 16;
    let mut run = |spec: bool| -> Result<([Vec<u32>; 2], Counts, f64)> {
        let start = Instant::now();
        engine.schedule(&[], &[], &[key])?;
        engine.schedule(&[2, 3], &[(2, key), (3, key)], &[key])?;
        let work = |index: usize, start_pos, tokens, prefill| Work {
            id: index as u64 + 2,
            start_pos,
            tokens,
            pages: vec![9, index as u32 + 1].into(),
            logits: true,
            prefill,
            save_state: false,
        };
        // Sampled mode keeps full logits and still updates the draft context.
        let prefill = Batch {
            epoch: 0,
            items: tails
                .iter()
                .enumerate()
                .map(|(i, t)| work(i, key.tokens, t.to_vec(), true))
                .collect(),
        };
        let mut tokens: [Vec<u32>; 2] = Default::default();
        let mut counts = Counts::default();
        for (id, row) in engine.generate(&prefill, false, &[])? {
            let GenerationRow::Single(ScoreRow::Logits(logits)) = row else {
                anyhow::bail!("DeepSeek returned an invalid sampled result");
            };
            ensure!(
                logits.iter().all(|v| v.is_finite()),
                "DeepSeek non-finite sampled result"
            );
            let (token, _) = logits
                .iter()
                .enumerate()
                .reduce(|a, b| if a.1 >= b.1 { a } else { b })
                .ok_or_else(|| anyhow::anyhow!("DeepSeek empty sampled result"))?;
            tokens[(id - 2) as usize].push(token as u32);
            counts.sampled += 1;
        }
        ensure!(counts.sampled == 2, "missing DeepSeek prefill outputs");
        let depth = engine.draft_depth();
        let mut epoch = 1;
        while tokens.iter().any(|t| t.len() < GENERATED) {
            let mut batch = Batch {
                epoch,
                items: Vec::new(),
            };
            let mut limits = Vec::new();
            for (i, seen) in tokens.iter().enumerate() {
                if seen.len() == GENERATED {
                    continue;
                }
                let pos = key.tokens + tails[i].len() + seen.len() - 1;
                batch
                    .items
                    .push(work(i, pos, vec![*seen.last().unwrap()], false));
                limits.push(if spec && (i == 0 || epoch > 1) {
                    depth
                        .min(GENERATED - seen.len() - 1)
                        .min(PAGE - 1 - pos % PAGE)
                } else {
                    0
                });
            }
            let rows = engine.generate(&batch, true, &limits)?;
            ensure!(
                rows.len() == batch.items.len(),
                "missing DeepSeek decode outputs"
            );
            for (id, row) in rows {
                let out = &mut tokens[(id - 2) as usize];
                match row {
                    GenerationRow::Single(ScoreRow::Greedy(token)) => out.push(token),
                    GenerationRow::Verified { tokens, proposed } => {
                        counts.proposed += proposed;
                        counts.accepted += tokens.len() - 1;
                        counts.rejected_blocks += usize::from(tokens.len() <= proposed);
                        out.extend(tokens);
                    }
                    _ => anyhow::bail!("unexpected DeepSeek decode output"),
                }
                ensure!(out.len() <= GENERATED, "exceeded DeepSeek generation limit");
            }
            epoch += 1;
        }
        Ok((tokens, counts, start.elapsed().as_secs_f64()))
    };
    let (reference, _, control_s) = run(false)?;
    let (candidate, counts, draft_s) = run(true)?;
    let (repeat, second, _) = run(true)?;
    ensure!(
        counts.proposed > 0 && counts.rejected_blocks > 0 && counts == second,
        "DeepSeek did not reproducibly exercise rejection"
    );
    let greedy_matches = candidate == reference;
    let repeated_exact = candidate == repeat;
    let passed = greedy_matches && repeated_exact && candidate[0] != candidate[1];
    println!(
        "{}",
        json!({
            "passed": passed, "draft_depth": engine.draft_depth(), "peer": peer,
            "generated_tokens_per_request": GENERATED, "sampled_rows": counts.sampled,
            "draft_proposed": counts.proposed, "draft_accepted": counts.accepted,
            "rejected_blocks": counts.rejected_blocks, "greedy_matches": greedy_matches,
            "repeat_exact": repeated_exact, "load_s": load_s,
            "control_s": control_s, "draft_s": draft_s,
        })
    );
    ensure!(
        passed,
        "DeepSeek scheduler draft verification differs from the target-only control"
    );
    Ok(())
}
