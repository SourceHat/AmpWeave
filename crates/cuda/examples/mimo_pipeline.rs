//! Place a full MiMo checkpoint and compare separate prefix branches.
use ampweave_core::{
    ampweave::PAGE,
    glm5::placement::{Budget, Stage},
    mimo::Checkpoint,
    scheduler::{GenerationRow, ScoreRow},
};
use ampweave_cuda::native::mimo::{
    rank::Limits,
    runner::Runner,
    stage::{Work, plan},
};
use anyhow::{Context, Result, ensure};
use std::{path::PathBuf, time::Instant};

const PREFIX: usize = 512;
const CONTINUATION: usize = 3;

fn turn(slot: usize, base: usize, pages: &[u32]) -> Work {
    Work {
        slot,
        base,
        rows: 1,
        pages: pages[..(base + 1).div_ceil(PAGE)].to_vec(),
        logits: true,
    }
}

fn greedy(runner: &Runner, work: &Work, token: u32) -> Result<u32> {
    match runner.generate(&[token], work, true, false)? {
        Some(GenerationRow::Single(ScoreRow::Greedy(next))) => Ok(next),
        _ => anyhow::bail!("invalid MiMo control result"),
    }
}

fn check_draft(runner: &Runner, fixture: &[u32], rows: usize) -> Result<(bool, String)> {
    let a = [0, 1, 2];
    let b = [4, 5, 6];
    prefix(runner, &fixture[..PREFIX], 0, &a, rows)?;
    runner.copy_local_state(0, 2)?;
    prefix(runner, &fixture[..PREFIX], 1, &b, rows)?;
    let mut next = fixture[PREFIX];
    let mut pos = PREFIX;
    let mut proposed = 0;
    let mut accepted = 0;
    let mut mismatch_at = None;
    while pos < PREFIX + 48 {
        let Some(GenerationRow::Verified {
            tokens,
            proposed: 1,
        }) = runner.generate(&[next], &turn(2, pos, &a), true, true)?
        else {
            anyhow::bail!("missing MiMo speculative verification");
        };
        ensure!(
            (1..=2).contains(&tokens.len()),
            "invalid verification length"
        );
        proposed += 1;
        accepted += tokens.len() - 1;
        for expected in tokens {
            let control = greedy(runner, &turn(1, pos, &b), next)?;
            if control != expected {
                mismatch_at = Some(pos - PREFIX);
                break;
            }
            pos += 1;
            next = control;
        }
        if mismatch_at.is_some() {
            break;
        }
    }
    let passed = mismatch_at.is_none() && accepted > 0 && accepted < proposed;
    let mismatch = mismatch_at.map_or_else(|| "null".into(), |v| v.to_string());
    Ok((
        passed,
        format!(
            r#"{{"passed":{passed},"compared":{},"proposed":{proposed},"accepted":{accepted},"mismatch_at":{mismatch}}}"#,
            pos - PREFIX,
        ),
    ))
}

fn prefix(runner: &Runner, tokens: &[u32], slot: usize, pages: &[u32], rows: usize) -> Result<()> {
    let mut base: usize = 0;
    for chunk in tokens.chunks(rows) {
        let end = base + chunk.len();
        let work = Work {
            slot,
            base,
            rows: chunk.len(),
            pages: pages[..end.div_ceil(PAGE)].to_vec(),
            logits: false,
        };
        ensure!(
            runner.forward(chunk, &work)?.is_none(),
            "unexpected MiMo prefix output"
        );
        base = end;
    }
    Ok(())
}

fn tail(runner: &Runner, tokens: &[u32], slot: usize, pages: &[u32]) -> Result<Vec<f32>> {
    runner
        .forward(
            tokens,
            &Work {
                slot,
                base: PREFIX,
                rows: tokens.len(),
                pages: pages.to_vec(),
                logits: true,
            },
        )?
        .context("MiMo vocabulary projection is missing")
}

fn stages(value: &[Stage]) -> String {
    format!(
        "[{}]",
        value
            .iter()
            .map(|s| format!(
                r#"{{"first":{},"end":{},"estimated_bytes":{}}}"#,
                s.layers.start, s.layers.end, s.estimated_bytes,
            ))
            .collect::<Vec<_>>()
            .join(",")
    )
}

fn mib(n: &str) -> Result<u64> {
    n.parse::<u64>()?
        .checked_mul(1 << 20)
        .context("MiMo budget overflow")
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [
        mode,
        root,
        context,
        pool,
        rows,
        slots,
        per_rank_mib,
        workspace_mib,
    ] = args.as_slice()
    else {
        anyhow::bail!(
            "expected plan, run or run-draft, model directory, context, pool, rows, state slots, rank MiB list and workspace MiB"
        );
    };
    ensure!(
        matches!(mode.as_str(), "plan" | "plan-draft" | "run" | "run-draft"),
        "unknown MiMo probe mode"
    );
    let pack = Checkpoint::open(&PathBuf::from(root))?;
    let context = context.parse::<usize>()?;
    let limits = Limits {
        rows: rows.parse()?,
        pool_tokens: pool.parse()?,
        state_slots: slots.parse()?,
        packed_decode: true,
        draft: mode.ends_with("-draft"),
    };
    ensure!(
        (PREFIX + CONTINUATION..=pack.layout.context).contains(&context)
            && context <= limits.pool_tokens
            && limits.pool_tokens >= 7 * PAGE
            && limits.rows >= CONTINUATION
            && limits.state_slots >= 3,
        "MiMo allocation does not fit the verification fixture"
    );
    let fixed = mib(workspace_mib)?;
    let budgets = per_rank_mib
        .split(',')
        .map(|v| {
            Ok(Budget {
                available: mib(v)?,
                fixed,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let placement = plan(&pack, limits, &budgets)?;
    if mode.starts_with("plan") {
        println!(
            r#"{{"context":{context},"pool_tokens":{},"state_slots":{},"stages":{}}}"#,
            limits.pool_tokens,
            limits.state_slots,
            stages(&placement),
        );
        return Ok(());
    }
    let devices = std::env::var("CUDA_VISIBLE_DEVICES")?
        .split(',')
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let loaded = Instant::now();
    let runner = Runner::load(&devices, pack, limits, &budgets)?;
    let load_s = loaded.elapsed().as_secs_f64();
    let fixture = (0..PREFIX + CONTINUATION)
        .map(|i| 103 + (i * 173 % 701) as u32)
        .collect::<Vec<_>>();
    let (start, end) = fixture.split_at(PREFIX);
    prefix(&runner, start, 0, &[0, 1], limits.rows)?;
    runner.copy_local_state(0, 2)?;
    let first = tail(&runner, end, 0, &[0, 1, 2])?;
    runner.copy_local_state(2, 1)?;
    let restored = tail(&runner, end, 1, &[0, 1, 3])?;
    prefix(&runner, start, 1, &[4, 5], limits.rows)?;
    let cold = tail(&runner, end, 1, &[4, 5, 6])?;
    ensure!(
        !first.is_empty()
            && first.len() == restored.len()
            && first.len() == cold.len()
            && first
                .iter()
                .chain(&restored)
                .chain(&cold)
                .all(|v| v.is_finite()),
        "MiMo pipeline returned invalid scores"
    );
    let exact = |other: &[f32]| {
        first
            .iter()
            .zip(other)
            .all(|(&a, &b)| a.to_bits() == b.to_bits())
    };
    let peak = |other: &[f32]| {
        first
            .iter()
            .zip(other)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0, f32::max)
    };
    let restored_exact = exact(&restored);
    let cold_exact = exact(&cold);
    let restored_delta = peak(&restored);
    let cold_delta = peak(&cold);
    let (draft_passed, draft) = if limits.draft {
        check_draft(&runner, &fixture, limits.rows)?
    } else {
        (true, "null".into())
    };
    let passed = restored_exact && cold_exact && draft_passed;
    println!(
        r#"{{"passed":{passed},"startup_s":{load_s},"stages":{},"resident_bytes":{:?},"vocabulary":{},"restored_exact":{restored_exact},"cold_exact":{cold_exact},"restored_delta":{restored_delta},"cold_delta":{cold_delta},"draft":{draft}}}"#,
        stages(&runner.placement),
        runner.resident_bytes,
        first.len(),
    );
    Ok(())
}
