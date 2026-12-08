use anyhow::{Context, Result, ensure};
use clap::Args;
use serde::Serialize;
use std::{collections::BTreeMap, fs, path::PathBuf};

#[derive(Args)]
pub struct Audit {
    /// Run directory containing metrics-before.prom and metrics-after.prom.
    run: PathBuf,
    #[arg(long, default_value_t = 80.0)]
    target_ms: f64,
}

type Key = (bool, u8);
type Snapshot = BTreeMap<Key, [Option<u64>; 2]>;

fn read_metrics(text: &str) -> Result<Snapshot> {
    let mut values = Snapshot::new();
    for line in text.lines() {
        let Some(line) = line
            .strip_prefix("ampweave_forward_")
            .or_else(|| line.strip_prefix("meshify_forward_"))
        else {
            continue;
        };
        let (slot, rest) = if let Some(rest) = line.strip_prefix("batches_total{") {
            (0, rest)
        } else if let Some(rest) = line.strip_prefix("us_total{") {
            (1, rest)
        } else {
            continue;
        };
        let (label, value) = rest.split_once('}').context("bad forward counter label")?;
        let (prefill, width) = label
            .split_once(',')
            .context("missing decode width label")?;
        let prefill: bool = prefill
            .strip_prefix("prefill=\"")
            .and_then(|v| v.strip_suffix('"'))
            .context("bad prefill label")?
            .parse()?;
        let width: u8 = width
            .strip_prefix("decode_width=\"")
            .and_then(|v| v.strip_suffix('"'))
            .context("bad decode width label")?
            .parse()?;
        ensure!(
            width <= 4 && (prefill || width > 0),
            "unexpected forward shape"
        );
        let entry = values.entry((prefill, width)).or_default();
        ensure!(
            entry[slot].is_none(),
            "duplicate forward counter for {label}"
        );
        entry[slot] = Some(value.trim().parse()?);
    }
    Ok(values)
}

fn delta(before: &Snapshot, after: &Snapshot, key: Key) -> Result<(u64, f64)> {
    let get = |snapshot: &Snapshot, index: usize| {
        snapshot
            .get(&key)
            .and_then(|v| v[index])
            .context("missing forward counter")
    };
    let diff = |index| {
        get(after, index)?
            .checked_sub(get(before, index)?)
            .context("forward counter reset")
    };
    let (count, us) = (diff(0)?, diff(1)?);
    ensure!(count > 0 || us == 0, "elapsed forward time without a batch");
    Ok((count, us as f64 / 1000.))
}

#[derive(Serialize)]
struct Width {
    decode_width: u8,
    decode_only_batches: u64,
    mixed_batches: u64,
    decode_only_mean_ms: Option<f64>,
    mixed_mean_ms: Option<f64>,
    mixed_share: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    modeled_mix_share_at_target: Option<f64>,
}

#[derive(Serialize)]
struct Review {
    scope: &'static str,
    target_ms: f64,
    per_width: Vec<Width>,
    prefill_only_batches: u64,
    mean_forward_ms_per_decode_row: f64,
    mixed_share_of_decode_rows: f64,
    modeled_mixed_elapsed_reduction_pct: Option<f64>,
}

fn summarize(before: &Snapshot, after: &Snapshot, target_ms: f64) -> Result<Review> {
    ensure!(
        target_ms.is_finite() && target_ms > 0.,
        "invalid step target"
    );
    let mut rows = 0.;
    let mut mixed_rows = 0.;
    let mut decode_ms = 0.;
    let mut mixed_ms = 0.;
    let mut per_width = Vec::new();
    for width in 1..=4 {
        let (decode_batches, dms) = delta(before, after, (false, width))?;
        let (mixed_batches, mms) = delta(before, after, (true, width))?;
        let w = f64::from(width);
        let (d, m) = (decode_batches as f64, mixed_batches as f64);
        rows += w * (d + m);
        mixed_rows += w * m;
        decode_ms += w * dms;
        mixed_ms += w * mms;
        let dmean = (d > 0.).then(|| dms / d);
        let mmean = (m > 0.).then(|| mms / m);
        per_width.push(Width {
            decode_width: width,
            decode_only_batches: decode_batches,
            mixed_batches,
            decode_only_mean_ms: dmean,
            mixed_mean_ms: mmean,
            mixed_share: (d + m > 0.).then(|| m / (d + m)),
            modeled_mix_share_at_target: dmean.zip(mmean).and_then(|(base, mixed)| {
                (mixed > base && target_ms >= base)
                    .then(|| ((target_ms - base) / (mixed - base)).min(1.))
            }),
        });
    }
    ensure!(rows > 0., "no decode rows in the recorded window");
    let remaining = target_ms * rows - decode_ms;
    Ok(Review {
        scope: "server forward time and fixed observed mix; not client p95 or a score",
        target_ms,
        per_width,
        prefill_only_batches: delta(before, after, (true, 0))?.0,
        mean_forward_ms_per_decode_row: (decode_ms + mixed_ms) / rows,
        mixed_share_of_decode_rows: mixed_rows / rows,
        modeled_mixed_elapsed_reduction_pct: (remaining >= 0. && mixed_ms > 0.)
            .then(|| (100. * (1. - remaining / mixed_ms)).max(0.)),
    })
}

pub fn audit(args: &Audit) -> Result<()> {
    let read =
        |name| -> Result<Snapshot> { read_metrics(&fs::read_to_string(args.run.join(name))?) };
    let before = read("metrics-before.prom")?;
    let after = read("metrics-after.prom")?;
    println!(
        "{}",
        serde_json::to_string_pretty(&summarize(&before, &after, args.target_ms)?)?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_decreasing_forward_counters() {
        let before = read_metrics(concat!(
            "ampweave_forward_batches_total{prefill=\"true\",decode_width=\"2\"} 12\n",
            "ampweave_forward_us_total{prefill=\"true\",decode_width=\"2\"} 880000\n"
        ))
        .unwrap();
        let after = read_metrics(concat!(
            "meshify_forward_batches_total{prefill=\"true\",decode_width=\"2\"} 8\n",
            "meshify_forward_us_total{prefill=\"true\",decode_width=\"2\"} 920000\n"
        ))
        .unwrap();
        assert_eq!(
            delta(&before, &after, (true, 2)).unwrap_err().to_string(),
            "forward counter reset"
        );
    }
}
