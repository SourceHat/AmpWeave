//! Check a shared physical prefix and two independent continuations.
use ampweave_core::{
    deepseek::{
        AttentionLayout, CacheBatch, CachePool, CacheSequence, EngramHash, EngramTable,
        ExpertLayout, ResidualLayout, Rotary, WindowSequence, WindowShape,
    },
    model::{Dtype, WeightArchive},
};
use ampweave_cuda::native::{
    Gpu,
    deepseek::{Engram, EngramBatch, ResidualBatch, ResidualNorm, Stage, StageLink, StageState},
};
use anyhow::{Context, Result, ensure};
use half::{bf16, f16};
use serde_json::json;
use std::{env, io, path::Path};

const PAGE: usize = 32;
const PREFIX: usize = 5 * PAGE;

fn embeddings(a: &WeightArchive, l: ResidualLayout, tokens: &[Option<u32>]) -> Result<Vec<u16>> {
    let h = l.hidden();
    let emb = a.tensor("embed.weight")?;
    ensure!(
        emb.shape.len() == 2 && emb.shape[1] == h && matches!(emb.dtype, Dtype::Bf16 | Dtype::F16),
        "unsupported DeepSeek embedding layout"
    );
    let mut words = Vec::with_capacity(tokens.len() * l.stream_width());
    for &item in tokens {
        let token = item.context("expected a text token")? as usize;
        ensure!(token < emb.shape[0], "unexpected DeepSeek token index");
        let bytes = a.read_slice("embed.weight", (token * 2 * h) as u64, 2 * h)?;
        let row = bytes
            .chunks_exact(2)
            .map(|b| {
                let v = u16::from_le_bytes([b[0], b[1]]);
                if emb.dtype == Dtype::F16 {
                    bf16::from_f32(f16::from_bits(v).to_f32()).to_bits()
                } else {
                    v
                }
            })
            .collect::<Vec<_>>();
        for _ in 0..l.streams() {
            words.extend_from_slice(&row);
        }
    }
    Ok(words)
}

fn max_rms(a: &[u16], b: &[u16], hidden: usize) -> Result<f64> {
    ensure!(
        a.len() == b.len() && a.len().is_multiple_of(hidden),
        "DeepSeek prefix value count"
    );
    let mut max = 0.0f64;
    for (a, b) in a.chunks_exact(hidden).zip(b.chunks_exact(hidden)) {
        let (mut err, mut sum) = (0., 0.);
        for (&a, &b) in a.iter().zip(b) {
            let a = bf16::from_bits(a).to_f32() as f64;
            let b = bf16::from_bits(b).to_f32() as f64;
            ensure!(
                a.is_finite() && b.is_finite(),
                "nonfinite DeepSeek prefix value"
            );
            err += (a - b).powi(2);
            sum += a.powi(2);
        }
        max = max.max((err / sum.max(1e-30)).sqrt());
    }
    Ok(max)
}

#[derive(Clone, Copy)]
struct Request<'a> {
    pages: &'a [u32],
    tokens: &'a [Option<u32>],
    start: usize,
    slot: usize,
}

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    ensure!(
        (2..=4).contains(&args.len()),
        "expected MODEL ENGRAM [early|late] [split|device|rewind]"
    );
    let (model, tables) = (Path::new(&args[0]), Path::new(&args[1]));
    let range = match args.get(2).and_then(|v| v.to_str()) {
        None | Some("early") => 0..4,
        Some("late") => 20..26,
        _ => anyhow::bail!("unknown DeepSeek prefix test geometry"),
    };
    let mode = args.get(3).and_then(|v| v.to_str());
    ensure!(
        matches!(mode, None | Some("split" | "device" | "rewind")),
        "unknown prefix probe mode"
    );
    let rewind = mode == Some("rewind");
    ensure!(
        !rewind || range.start == 0,
        "rewind requires the original pair compressor"
    );
    let split = mode.is_some();
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        device.starts_with("GPU-") && !device.contains(','),
        "expected one managed GPU"
    );
    let mut g = Gpu::open_ampweave(&device)?;
    g.full_precision_reduction(true)?;
    g.set_stable_fp16_matmul(true);
    let g = &g;
    let weights = WeightArchive::open(model)?;
    let l = ResidualLayout::open(model)?;
    let a = AttentionLayout::open(model)?;
    let rope = Rotary::open(model)?;
    let expert = ExpertLayout::open(model)?;
    let ranges = if split {
        // In the late range, rank two imports a selection and rank three
        // refines the first rank's blocks against mirrored index keys.
        if range.start == 20 {
            vec![20..22, 22..24, 24..26]
        } else {
            vec![0..3, 3..4]
        }
    } else {
        vec![range.clone()]
    };
    let stages = ranges
        .iter()
        .cloned()
        .map(|r| Stage::load(g, &weights, &a, expert, l, &rope, r))
        .collect::<Result<Vec<_>>>()?;
    let norm = ResidualNorm::load(g, &weights, l)?;
    let capacity = PREFIX + 8;
    let mut engram = if range.contains(&1) {
        let op = Engram::load(g, model, &weights, 1)?;
        let scratch = op.scratch(g, capacity)?;
        let table = EngramTable::open(model, tables)?
            .into_iter()
            .find(|e| e.geometry.layer == 1)
            .context("missing first Engram table")?;
        Some((op, scratch, table, EngramHash::open(model)?))
    } else {
        None
    };
    let shape = WindowShape::new(a.window, 3, capacity, rope.context())?;
    let pool = CachePool::new(12 * PAGE, PAGE)?;
    let prefix = (0..PREFIX)
        .map(|i| Some((200 + i * 157 % 19800) as u32))
        .collect::<Vec<_>>();
    let mut left = prefix.clone();
    left.extend([Some(337), Some(83), Some(742)]);
    let mut right = prefix.clone();
    right.extend([Some(271), Some(911)]);
    let lp = [3, 7, 5, 0, 2, 4];
    let rp = [3, 7, 5, 0, 2, 6];
    let mut work = stages
        .iter()
        .map(|stage| stage.workspace(g, capacity))
        .collect::<Result<Vec<_>>>()?;
    let state = || {
        stages
            .iter()
            .map(|stage| stage.state(g, pool, &rope, shape, PAGE))
            .collect::<Result<Vec<_>>>()
    };
    let mut process = |state: &mut [StageState], requests: &[Request<'_>], device: bool| {
        let cache_sequences = requests
            .iter()
            .map(|r| CacheSequence {
                pages: r.pages,
                window: WindowSequence {
                    slot: r.slot,
                    start: r.start,
                    rows: r.tokens.len() - r.start,
                },
            })
            .collect::<Vec<_>>();
        let cache = CacheBatch::new(shape, pool, &cache_sequences)?;
        let live = requests
            .iter()
            .flat_map(|r| r.tokens[r.start..].iter().copied())
            .collect::<Vec<_>>();
        let mut batch = ResidualBatch::new(
            l,
            live.len(),
            g.upload(&embeddings(&weights, l, &live)?)?,
            None,
        )?;
        let mut before = |index, block: &mut ResidualBatch| -> Result<()> {
            if let Some((op, scratch, table, hash)) = &mut engram
                && index == table.geometry.layer
            {
                let lookup = requests
                    .iter()
                    .map(|r| EngramBatch {
                        table,
                        hash,
                        preceding: &r.tokens[..r.start],
                        tokens: &r.tokens[r.start..],
                        active: None,
                    })
                    .collect::<Vec<_>>();
                op.apply_batch(g, scratch, &lookup, block.stream_values_mut())?;
            }
            Ok(())
        };
        if split {
            let mut link = if device {
                StageLink::new_device(&cache, &a, &ranges)?
            } else {
                StageLink::new(&cache, &a, &ranges)?
            };
            for (i, (work, state)) in work.iter_mut().zip(state).enumerate() {
                if i != 0 {
                    batch = if device {
                        batch.transfer_device(g)?
                    } else {
                        batch.transfer(g, g)?
                    };
                }
                link.advance(&stages[i], g, work, state, &mut batch, None, &mut before)?;
            }
            link.finish()?;
        } else {
            stages[0].forward(
                g,
                &mut work[0],
                &mut state[0],
                &mut batch,
                &cache,
                None,
                before,
            )?;
        }
        let mut output = g.zeros(live.len() * l.hidden())?;
        norm.forward(g, &batch, &mut output)?;
        g.download(&output)
    };
    if rewind {
        // The last prefix token leaves one gate/KV pair pending. All candidate
        // and replay writes go to the same private tail page.
        let mut prefix = prefix;
        prefix.push(Some(608));
        let boundary = prefix.len();
        let prefill = Request {
            pages: &lp,
            tokens: &prefix,
            start: 0,
            slot: 0,
        };
        let mut real = prefix.clone();
        real.extend([Some(337), Some(83), Some(742)]);
        let replay = Request {
            pages: &lp,
            tokens: &real,
            start: boundary,
            slot: 0,
        };
        let mut missed = prefix.clone();
        missed.extend([Some(914), Some(267), Some(1120), Some(139)]);
        let rejected = Request {
            pages: &lp,
            tokens: &missed,
            start: boundary,
            slot: 0,
        };
        let mut control = state()?;
        process(&mut control, &[prefill], false)?;
        let expected = process(&mut control, &[replay], false)?;
        let mut used = state()?;
        process(&mut used, &[prefill], true)?;
        for (stage, roll) in stages.iter().zip(&mut used) {
            ensure!(
                stage.restore_prefix(g, roll, 0, 2).is_err(),
                "unaligned prefix accepted"
            );
            stage.fork_slot(g, roll, 0, 2)?;
        }
        let other = process(&mut used, &[rejected], true)?;
        for (stage, roll) in stages.iter().zip(&mut used) {
            stage.fork_slot(g, roll, 2, 0)?;
        }
        let actual = process(&mut used, &[replay], true)?;
        let rms = max_rms(&expected, &actual, l.hidden())?;
        let exact = expected == actual;
        let distinct = other[..actual.len()] != actual;
        let passed = exact && distinct;
        serde_json::to_writer(
            io::stdout().lock(),
            &json!({
                "passed":passed,"prefix_tokens":boundary,"rejected_rows":4,"replayed_rows":3,
                "separate_stages":stages.len(),"same_tail_page":true,"retained_gate_pair":true,
            "device_relay_matches_host":exact,
                "replay_exact":exact,"rejected_scores_distinct":distinct,"worst_relative_rms":rms,
            }),
        )?;
        ensure!(
            passed,
            "DeepSeek speculative rollback changed the verified continuation"
        );
        return Ok(());
    }
    let mut isolated = |tokens: &[Option<u32>], pages: &[u32]| -> Result<Vec<u16>> {
        let mut s = state()?;
        let output = process(
            &mut s,
            &[Request {
                pages,
                tokens,
                start: 0,
                slot: 0,
            }],
            false,
        )?;
        Ok(output[PREFIX * l.hidden()..].to_vec())
    };
    let a = isolated(&left, &lp)?;
    let b = isolated(&right, &rp)?;
    let left = Request {
        pages: &lp,
        tokens: &left,
        start: PREFIX,
        slot: 0,
    };
    let right = Request {
        pages: &rp,
        tokens: &right,
        start: PREFIX,
        slot: 1,
    };
    let mut restoration = |direct| -> Result<(Vec<u16>, Vec<u16>)> {
        let mut s = state()?;
        process(
            &mut s,
            &[Request {
                pages: &lp[..5],
                tokens: &prefix,
                start: 0,
                slot: 2,
            }],
            direct,
        )?;
        let mut extend = || -> Result<Vec<u16>> {
            for (stage, state) in stages.iter().zip(&mut s) {
                for slot in [0, 1] {
                    stage.reset_slot(g, state, slot)?;
                    stage.restore_prefix(g, state, 2, slot)?;
                }
            }
            process(&mut s, &[left, right], direct)
        };
        Ok((extend()?, extend()?))
    };
    let direct = mode == Some("device");
    let (restored, repeat) = restoration(direct)?;
    let device_match = if direct {
        let (host, host_repeat) = restoration(false)?;
        Some(host == restored && host_repeat == repeat)
    } else {
        None
    };
    ensure!(
        restored.len() == a.len() + b.len(),
        "invalid DeepSeek restored readback"
    );
    let first = max_rms(&a, &restored[..a.len()], l.hidden())?;
    let second = max_rms(&b, &restored[a.len()..], l.hidden())?;
    let exact = restored == repeat;
    let passed = exact && first.max(second) <= 0.02 && device_match.unwrap_or(true);
    let hash = |words: &[u16]| {
        let bytes = words
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        ampweave_core::sha256(&bytes)
    };
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({
            "passed": passed, "layers": range, "retained_prefix_tokens": PREFIX,
            "concurrent_requests": 2, "stages": stages.len(),
            "repeat_exact": exact, "branch_max_relative_rms": [first, second],
            "device_relay_matches_host":device_match,
            "digests": [hash(&a), hash(&b), hash(&restored)],
        }),
    )?;
    ensure!(passed, "DeepSeek restored and independent states disagree");
    Ok(())
}
