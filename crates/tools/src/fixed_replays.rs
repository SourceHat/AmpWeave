use anyhow::{Context, Result, bail, ensure};
use clap::Args;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufRead, BufReader},
    path::PathBuf,
};

#[derive(Args)]
#[command(about = "Audit greedy choices and recorded logit margins on paired fixed replays")]
pub struct Compare {
    baseline: PathBuf,
    candidate: PathBuf,
}

#[derive(Deserialize)]
struct Batch {
    epoch: u64,
    // Request ID, starting position, input rows, prefill.
    work: Vec<(u64, usize, usize, bool)>,
    scores: Vec<Score>,
}

#[derive(Deserialize)]
struct Score {
    request: u64,
    captured: u32,
    best: (u32, f32),
    next: (u32, f32),
    captured_logit: f32,
    logit_sha256: String,
}

impl Score {
    fn margin(&self) -> f64 {
        f64::from(self.best.1) - f64::from(self.next.1)
    }

    fn valid(&self) -> bool {
        self.margin().is_finite()
            && self.margin() >= 0.
            && self.best.0 != self.next.0
            && self.captured_logit.is_finite()
            && self.logit_sha256.len() == 64
            && self
                .logit_sha256
                .bytes()
                .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
    }
}

#[derive(Clone, Copy, Serialize)]
struct MarginRow {
    epoch: u64,
    request: u64,
    output_index: usize,
    baseline_best: u32,
    candidate_best: u32,
    baseline_runner_up: u32,
    candidate_runner_up: u32,
    baseline_margin: f64,
    candidate_margin: f64,
    relative_narrowing: Option<f64>,
}

impl MarginRow {
    fn nearest(self) -> f64 {
        self.baseline_margin.min(self.candidate_margin)
    }
}

#[derive(Default, Serialize)]
struct Counts {
    scored: usize,
    changed_logits: usize,
    greedy_changes: usize,
    runner_up_changes: usize,
}

impl Counts {
    fn record(&mut self, left: &Score, right: &Score) {
        self.scored += 1;
        self.changed_logits += usize::from(left.logit_sha256 != right.logit_sha256);
        self.greedy_changes += usize::from(left.best.0 != right.best.0);
        self.runner_up_changes += usize::from(left.next.0 != right.next.0);
    }
}

#[derive(Default, Serialize)]
struct Report {
    matched_batches: usize,
    totals: Counts,
    requests: BTreeMap<u64, Counts>,
    first_greedy_change: Option<MarginRow>,
    closest_changed_row: Option<MarginRow>,
    most_narrowed_row: Option<MarginRow>,
    max_abs_captured_logit_shift: f64,
}

impl Report {
    fn record(&mut self, epoch: u64, left: &Score, right: &Score) {
        self.totals.record(left, right);
        let request = self.requests.entry(left.request).or_default();
        request.record(left, right);
        let output_index = request.scored;
        self.max_abs_captured_logit_shift = self
            .max_abs_captured_logit_shift
            .max((f64::from(left.captured_logit) - f64::from(right.captured_logit)).abs());
        if left.logit_sha256 == right.logit_sha256 {
            return;
        }
        let a = left.margin();
        let b = right.margin();
        let row = MarginRow {
            epoch,
            request: left.request,
            output_index,
            baseline_best: left.best.0,
            candidate_best: right.best.0,
            baseline_runner_up: left.next.0,
            candidate_runner_up: right.next.0,
            baseline_margin: a,
            candidate_margin: b,
            relative_narrowing: (a > b).then(|| (a - b) / a),
        };
        if left.best.0 != right.best.0 {
            self.first_greedy_change.get_or_insert(row);
        }
        if self
            .closest_changed_row
            .is_none_or(|prior| row.nearest() < prior.nearest())
        {
            self.closest_changed_row = Some(row);
        }
        if let Some(narrowing) = row.relative_narrowing
            && self
                .most_narrowed_row
                .is_none_or(|prior| narrowing > prior.relative_narrowing.unwrap_or(0.))
        {
            self.most_narrowed_row = Some(row);
        }
    }
}

fn audit(baseline: impl BufRead, candidate: impl BufRead) -> Result<Report> {
    let mut a = baseline.lines();
    let mut b = candidate.lines();
    let mut report = Report::default();
    loop {
        let (left, right) = match (a.next(), b.next()) {
            (None, None) => break,
            (Some(left), Some(right)) => (left?, right?),
            _ => bail!("fixed replays have different batch counts"),
        };
        let n = report.matched_batches + 1;
        let left: Batch =
            serde_json::from_str(&left).with_context(|| format!("baseline row {n}"))?;
        let right: Batch =
            serde_json::from_str(&right).with_context(|| format!("candidate row {n}"))?;
        ensure!(
            left.epoch == right.epoch
                && left.epoch == n as u64
                && !left.work.is_empty()
                && left.work == right.work
                && left.scores.len() == right.scores.len(),
            "fixed replay work differs at batch {n}"
        );
        for (i, (a, b)) in left.scores.iter().zip(&right.scores).enumerate() {
            ensure!(
                a.request == b.request
                    && a.captured == b.captured
                    && left.work.iter().any(|work| work.0 == a.request)
                    && !left.scores[..i].iter().any(|row| row.request == a.request),
                "fixed replay score key differs at batch {n}, row {i}"
            );
            ensure!(
                a.valid() && b.valid(),
                "invalid scores at batch {n}, row {i}"
            );
            ensure!(
                a.logit_sha256 != b.logit_sha256
                    || (a.best == b.best
                        && a.next == b.next
                        && a.captured_logit == b.captured_logit),
                "equal logit fingerprints have inconsistent scores at batch {n}, row {i}"
            );
            report.record(left.epoch, a, b);
        }
        report.matched_batches += 1;
    }
    ensure!(
        report.totals.scored > 0,
        "fixed replays have no scored rows"
    );
    Ok(report)
}

pub fn compare(args: &Compare) -> Result<()> {
    let baseline =
        File::open(&args.baseline).with_context(|| format!("open {}", args.baseline.display()))?;
    let candidate = File::open(&args.candidate)
        .with_context(|| format!("open {}", args.candidate.display()))?;
    let report = audit(BufReader::new(baseline), BufReader::new(candidate))?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn row(epoch: u64, start: usize, best: (u32, f64), next: (u32, f64), hash: char) -> String {
        json!({
            "epoch": epoch,
            "work": [[3, start, 1, false]],
            "scores": [{"request": 3, "captured": 7, "best": best, "next": next,
                "captured_logit": if best.0 == 7 { best.1 } else { next.1 },
                "logit_sha256": hash.to_string().repeat(64)}],
        })
        .to_string()
    }

    #[test]
    fn detects_a_narrowed_margin_before_a_greedy_flip() -> Result<()> {
        let a = [
            row(1, 8192, (7, 20.), (8, 19.5), 'a'),
            row(2, 8193, (7, 20.), (8, 19.), 'b'),
        ]
        .join("\n");
        let b = [
            row(1, 8192, (7, 20.), (8, 19.875), 'c'),
            row(2, 8193, (8, 20.), (7, 19.), 'd'),
        ]
        .join("\n");
        let report = audit(a.as_bytes(), b.as_bytes())?;
        assert_eq!(report.totals.changed_logits, 2);
        assert_eq!(report.totals.greedy_changes, 1);
        let flipped = report.first_greedy_change.unwrap();
        assert_eq!((flipped.epoch, flipped.output_index), (2, 2));
        let narrowed = report.most_narrowed_row.unwrap();
        assert_eq!(narrowed.epoch, 1);
        assert_eq!(narrowed.relative_narrowing, Some(0.75));
        Ok(())
    }

    #[test]
    fn does_not_pair_rows_from_a_different_schedule() {
        let a = row(1, 8192, (7, 20.), (8, 19.), 'a');
        let b = row(1, 8193, (7, 20.), (8, 19.), 'a');
        assert!(audit(a.as_bytes(), b.as_bytes()).is_err());
    }
}
