//! Managed resident HY4 smoke; --plan validates the same cache layout without CUDA.
use ampweave_core::{
    ampweave::PAGE, deepseek::WindowShape, glm5::placement::Budget, hy4::Checkpoint,
};
use ampweave_cuda::native::hy4::pipeline::{Pipeline, Score, Segment, Settings, Transport};
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::json;
use std::{env, fs, path::Path, time::Instant};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    context: usize,
    kv_tokens: usize,
    state_slots: usize,
    batch_rows: usize,
    workspace_mib: u64,
    rank_budget_mib: Vec<u64>,
    transport: String,
}

fn ids(vocab: usize, lane: usize, start: usize, width: usize, seed: usize) -> Vec<u32> {
    (start..start + width)
        .map(|i| (1 + (481 * i + 167 * (i / 7) + 4093 * lane + seed) % (vocab - 1)) as u32)
        .collect()
}

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    ensure!(
        args.len() == 4 || (args.len() == 5 && args[4] == "--plan"),
        "expected FIXED EXPERTS ENGRAM_MANIFEST CONFIG [--plan]"
    );
    let started = Instant::now();
    let pack = Checkpoint::open(
        Path::new(&args[0]),
        Path::new(&args[1]),
        Path::new(&args[2]),
    )?;
    let cfg: Config = serde_json::from_reader(fs::File::open(&args[3])?)?;
    let workspace_bytes = cfg
        .workspace_mib
        .checked_mul(1 << 20)
        .ok_or_else(|| anyhow::anyhow!("HY4 workspace byte overflow"))?;
    ensure!(!cfg.rank_budget_mib.is_empty(), "missing HY4 GPU budgets");
    let budget = cfg
        .rank_budget_mib
        .iter()
        .map(|&mib| {
            let available = mib
                .checked_mul(1 << 20)
                .ok_or_else(|| anyhow::anyhow!("HY4 GPU byte budget overflow"))?;
            Ok(Budget {
                available,
                fixed: workspace_bytes,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let window = WindowShape::new(
        pack.text.sliding_window.min(cfg.context),
        cfg.state_slots,
        cfg.batch_rows,
        cfg.context,
    )?;
    let placement = pack.place_resident(cfg.kv_tokens, window, &budget)?;
    if args.len() == 5 {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "variant": pack.experts.variant, "revision": pack.revision,
                "context": cfg.context, "kv_tokens": cfg.kv_tokens,
                "state_slots": cfg.state_slots, "batch_rows": cfg.batch_rows,
                "workspace_mib": cfg.workspace_mib, "ranks": placement,
            }))?
        );
        return Ok(());
    }

    ensure!(
        cfg.state_slots >= 4
            && cfg.context > PAGE + 4
            && cfg.kv_tokens >= PAGE * 6
            && cfg.batch_rows >= 16,
        "HY4 smoke needs four branch slots, six pages, and 16 batch rows"
    );
    ensure!(
        !env::var("MESHIFY_JOB_ID")?.is_empty(),
        "expected an admitted Meshify job"
    );
    let devices = env::var("CUDA_VISIBLE_DEVICES")?
        .split(',')
        .map(str::to_owned)
        .collect::<Vec<_>>();
    ensure!(
        devices.len() == budget.len() && devices.iter().all(|s| s.starts_with("GPU-")),
        "expected the requested admitted GPU UUIDs"
    );
    let transport = match cfg.transport.as_str() {
        "host" => Transport::Host,
        "require-peer" => Transport::RequirePeer,
        _ => anyhow::bail!("unknown HY4 resident transport"),
    };
    let cap = budget[0].available;
    ensure!(
        budget.iter().all(|b| b.available == cap),
        "smoke worker requires one common VRAM cap"
    );
    let mut pipeline = Pipeline::load(
        &devices,
        &pack,
        Settings {
            context: cfg.context,
            kv_tokens: cfg.kv_tokens,
            state_slots: cfg.state_slots,
            batch_rows: cfg.batch_rows,
            workspace_bytes,
            vram_limit: Some(cap),
        },
        transport,
    )?;
    let load_seconds = started.elapsed().as_secs_f64();
    let vocab = pack.text.vocab_size;
    let chunk = (cfg.batch_rows / 2).min(64);
    let lookback = pipeline.lookback();
    let mut tails = [Vec::new(), Vec::new()];
    for start in (0..PAGE).step_by(chunk) {
        let n = (PAGE - start).min(chunk);
        let prompt = [ids(vocab, 0, start, n, 3), ids(vocab, 1, start, n, 29)];
        pipeline.forward(&[
            Segment {
                slot: 0,
                start,
                tokens: &prompt[0],
                preceding: &tails[0],
                pages: &[0],
                positions: None,
                score: Score::None,
            },
            Segment {
                slot: 1,
                start,
                tokens: &prompt[1],
                preceding: &tails[1],
                pages: &[1],
                positions: None,
                score: Score::None,
            },
        ])?;
        for lane in 0..2 {
            let mut tail = std::mem::take(&mut tails[lane]);
            tail.extend_from_slice(&prompt[lane]);
            tail.drain(..tail.len().saturating_sub(lookback));
            tails[lane] = tail;
        }
    }
    pipeline.fork_prefix(0, 2)?;
    pipeline.fork_prefix(1, 3)?;
    let trial = ids(vocab, 0, PAGE, 4, 91);
    let tested = pipeline.verify(
        &[Segment {
            slot: 0,
            start: PAGE,
            tokens: &trial,
            preceding: &tails[0],
            pages: &[0, 2],
            positions: None,
            score: Score::All,
        }],
        |scores| {
            ensure!(
                scores.len() == 4
                    && scores
                        .iter()
                        .all(|s| s.len() == vocab && s.iter().all(|x| x.is_finite())),
                "invalid trial scores"
            );
            Ok(vec![0])
        },
    )?;
    let rejected = tested.len() == 4 && pipeline.position(0) == Some(PAGE);
    let next = [ids(vocab, 0, PAGE, 4, 3), ids(vocab, 1, PAGE, 4, 29)];
    let pages = [[0, 2], [1, 3], [0, 4], [1, 5]];
    let joined = (0..4)
        .map(|slot| Segment {
            slot,
            start: PAGE,
            tokens: &next[slot % 2],
            preceding: &tails[slot % 2],
            pages: &pages[slot],
            positions: None,
            score: Score::Last,
        })
        .collect::<Vec<_>>();
    let logits = pipeline.forward(&joined)?;
    let finite = logits.len() == 4
        && logits
            .iter()
            .all(|s| s.len() == vocab && s.iter().all(|x| x.is_finite()));
    let exact = finite
        && [(0, 2), (1, 3)].into_iter().all(|(a, b)| {
            logits[a]
                .iter()
                .zip(&logits[b])
                .all(|(x, y)| x.to_bits() == y.to_bits())
        });
    let distinct = finite && logits[0] != logits[1];
    let consistent = (0..4).all(|i| pipeline.position(i) == Some(PAGE + 4));
    for slot in 0..4 {
        pipeline.reset(slot)?;
    }
    let reset = (0..4).all(|i| pipeline.position(i) == Some(0));
    let passed = finite && exact && distinct && rejected && consistent && reset;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "passed": passed, "variant": pack.experts.variant,
            "ranks": pipeline.placement(), "context": pipeline.context(),
            "kv_tokens": cfg.kv_tokens, "batch_rows": cfg.batch_rows,
            "state_slots": pipeline.state_slots(), "transport": cfg.transport,
            "prefix_tokens_per_lane": PAGE, "requests": 4, "scored_trial_rows": tested.len(),
            "finite_scores": finite, "prefix_exact": exact, "independent_scores": distinct,
            "rejected_trial_preserved_prefix": rejected, "consistent_cursors": consistent,
            "reset_passed": reset, "load_seconds": load_seconds,
            "seconds": started.elapsed().as_secs_f64(),
        }))?
    );
    ensure!(passed, "HY4 full resident smoke failed");
    Ok(())
}
