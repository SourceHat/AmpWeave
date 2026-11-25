use anyhow::{Context, Result, ensure};
use clap::Args;
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};

#[derive(Args)]
#[command(about = "Compare greedy IDs, stopping, and rates from two engine traces")]
pub struct Compare {
    baseline: PathBuf,
    candidate: PathBuf,
}

#[derive(Deserialize)]
struct Step {
    id: u32,
    margin: Option<f64>,
    elapsed_ms: f64,
    batch_rows: Option<usize>,
}

#[derive(Deserialize)]
struct Trace {
    id: String,
    input_tokens: u64,
    input_sha256: Option<String>,
    forced_ids_sha256: Option<String>,
    prefill_ms: f64,
    first_eos: Option<u64>,
    steps: Vec<Step>,
    decode_width: Option<usize>,
}

fn read(path: &Path) -> Result<Vec<Trace>> {
    let mut ids = HashSet::new();
    BufReader::new(File::open(path)?)
        .lines()
        .map(|line| {
            let trace: Trace = serde_json::from_str(&line?)?;
            ensure!(
                ids.insert(trace.id.clone()),
                "{}: duplicate {}",
                path.display(),
                trace.id
            );
            ensure!(
                trace.prefill_ms > 0. && trace.steps.iter().all(|step| step.elapsed_ms > 0.),
                "{}: invalid timing for {}",
                path.display(),
                trace.id
            );
            let width = trace.decode_width.unwrap_or(1);
            ensure!(
                (1..=4).contains(&width)
                    && (width == 1
                        || trace
                            .steps
                            .iter()
                            .skip(1)
                            .all(|step| step.batch_rows == Some(width))),
                "{}: {} has inconsistent decode width",
                path.display(),
                trace.id
            );
            Ok(trace)
        })
        .collect()
}

fn decode(trace: &Trace) -> Option<f64> {
    let mut times: Vec<f64> = trace.steps.iter().skip(1).map(|v| v.elapsed_ms).collect();
    times.sort_unstable_by(f64::total_cmp);
    let mid = times.len() / 2;
    let right = times.get(mid)?;
    let median = if times.len().is_multiple_of(2) {
        (times[mid - 1] + right) / 2.
    } else {
        *right
    };
    Some(1000. / median)
}

pub fn compare(args: &Compare) -> Result<()> {
    let base = read(&args.baseline)?;
    let candidate = read(&args.candidate)?;
    let by_id: HashMap<_, _> = candidate.iter().map(|row| (row.id.as_str(), row)).collect();
    ensure!(
        !base.is_empty() && base.len() == candidate.len(),
        "trace case sets differ"
    );
    let mut cases = Vec::with_capacity(base.len());
    let mut all_match = true;
    for left in &base {
        let right = by_id
            .get(left.id.as_str())
            .context("trace case sets differ")?;
        ensure!(
            left.input_tokens == right.input_tokens,
            "{}: input length differs",
            left.id
        );
        let decode_width = left.decode_width.unwrap_or(1);
        ensure!(
            decode_width == right.decode_width.unwrap_or(1),
            "{}: trace decode widths differ",
            left.id
        );
        for (name, a, b) in [
            ("input_sha256", &left.input_sha256, &right.input_sha256),
            (
                "forced_ids_sha256",
                &left.forced_ids_sha256,
                &right.forced_ids_sha256,
            ),
        ] {
            ensure!(
                a.is_none() || b.is_none() || a == b,
                "{}: {name} differs",
                left.id
            );
        }
        let first = left
            .steps
            .iter()
            .zip(&right.steps)
            .enumerate()
            .find(|(_, (a, b))| a.id != b.id)
            .map(|(i, (a, b))| {
                json!({
                    "position": i + 1,
                    "baseline_id": a.id,
                    "candidate_id": b.id,
                    "baseline_margin": a.margin,
                    "candidate_margin": b.margin,
                })
            });
        let greedy_match = first.is_none()
            && left.first_eos == right.first_eos
            && left.steps.len() == right.steps.len();
        all_match &= greedy_match;
        cases.push(json!({
            "id": left.id,
            "decode_width": decode_width,
            "greedy_match": greedy_match,
            "first_difference": first,
            "baseline_steps": left.steps.len(),
            "candidate_steps": right.steps.len(),
            "baseline_eos": left.first_eos,
            "candidate_eos": right.first_eos,
            "baseline_prefill_tok_s": left.input_tokens as f64 * 1000. / left.prefill_ms,
            "candidate_prefill_tok_s": right.input_tokens as f64 * 1000. / right.prefill_ms,
            "baseline_decode_tok_s": decode(left),
            "candidate_decode_tok_s": decode(right),
        }));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "all_greedy_match": all_match,
            "cases": cases,
        }))?
    );
    Ok(())
}
