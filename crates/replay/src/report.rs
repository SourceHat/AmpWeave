use crate::{
    fixtures::{Class, Split, Suite},
    receipt::{ArmLock, create_json},
    run::{Observation, RunReceipt},
};
use anyhow::{Context, Result, ensure};
use meshify_core::sha256_file;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet},
    fs::File,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};

fn quantile(mut values: Vec<f64>, p: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable_by(f64::total_cmp);
    let rank = ((values.len() as f64 * p).ceil() as usize).clamp(1, values.len());
    Some(values[rank - 1])
}

const COLD_CLASSES: [Class; 3] = [Class::Cold2k, Class::Cold8k, Class::Cold16k];
// Native comparators can reuse a few chat header tokens. A full AWQ page
// or more is evidence that a purported cold prompt reused work.
const COLD_CACHE_LIMIT: u64 = 16;

#[derive(Debug, Serialize)]
pub struct ClassStats {
    pub offered: usize,
    pub valid_completions: usize,
    pub p95_ttft_ms: Option<f64>,
    pub ttft_limit_ms: Option<f64>,
    pub server_queue_samples: usize,
    pub p95_server_queue_ms: Option<f64>,
    pub server_first_prefill_wait_samples: usize,
    pub p95_server_first_prefill_wait_ms: Option<f64>,
    pub server_prefill_wait_samples: usize,
    pub p95_server_prefill_wait_ms: Option<f64>,
    pub cache_samples: usize,
    pub cache_hits: usize,
    pub cached_prompt_tokens: u64,
    pub max_cached_prompt_tokens: u64,
}

#[derive(Default)]
struct ClassSamples {
    offered: usize,
    ttft_ms: Vec<f64>,
    server_queue_ms: Vec<f64>,
    server_first_prefill_wait_ms: Vec<f64>,
    server_prefill_wait_ms: Vec<f64>,
    cache_samples: usize,
    cache_hits: usize,
    cached_prompt_tokens: u64,
    max_cached_prompt_tokens: u64,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub engine: String,
    pub offered_rps: Option<f64>,
    pub offer_span_ms: u64,
    pub offered: usize,
    pub valid_completions: usize,
    pub eligible: usize,
    pub goodput_rps: Option<f64>,
    pub p95_dispatch_lag_ms: Option<f64>,
    pub p95_client_tpot_ms: Option<f64>,
    pub p95_client_stream_gap_ms: Option<f64>,
    pub steady_decode_tok_s_p50: Option<f64>,
    pub aggregate_output_tok_s: Option<f64>,
    pub computed_prompt_tok_s_p50: Option<f64>,
    pub warm_hits: usize,
    pub warm_misses: usize,
    pub warm_unknown: usize,
    pub missing_visible_intervals: usize,
    pub warm_cached_tokens: u64,
    pub observed_dispatch_peak: usize,
    pub classes: BTreeMap<Class, ClassStats>,
    pub failures: BTreeMap<String, usize>,
    pub mixed_slo_pass: bool,
    pub arm_locked: bool,
}

pub fn load(dir: &Path) -> Result<(RunReceipt, Vec<Observation>)> {
    let lock: RunReceipt = serde_json::from_reader(File::open(dir.join("lock.json"))?)?;
    let rows: Vec<Observation> = BufReader::new(File::open(dir.join("requests.jsonl"))?)
        .lines()
        .map(|row| Ok(serde_json::from_str(&row?)?))
        .collect::<Result<_>>()?;
    let mut ids = HashSet::new();
    ensure!(
        lock.schema == 1
            && lock.arrivals > 0
            && lock.arrivals == rows.len()
            && rows.iter().all(|row| ids.insert(&row.id)),
        "incomplete or duplicated run receipt"
    );
    if let Some(arm) = &lock.lock {
        arm.validate()?;
    }
    Ok((lock, rows))
}

#[derive(Serialize, Deserialize)]
struct Isolation {
    schema: u32,
    gpu_samples: usize,
    sampled_peak_mib: u64,
    lock_sha256: String,
    requests_sha256: String,
}

fn check_observations(lock: &ArmLock, samples: usize, peak: u64) -> Result<()> {
    ensure!(samples >= 2, "missing before or after GPU sample");
    ensure!(
        peak <= u64::from(lock.allocation.peak_limit_mib),
        "observed VRAM above the arm cap"
    );
    Ok(())
}

pub fn record_isolation(dir: &Path, lock: &ArmLock, samples: usize, peak: u64) -> Result<()> {
    check_observations(lock, samples, peak)?;
    create_json(
        &dir.join("isolation.json"),
        &Isolation {
            schema: 1,
            gpu_samples: samples,
            sampled_peak_mib: peak,
            lock_sha256: sha256_file(&dir.join("lock.json"))?,
            requests_sha256: sha256_file(&dir.join("requests.jsonl"))?,
        },
    )
}

pub fn load_isolated(dir: &Path) -> Result<(RunReceipt, Vec<Observation>)> {
    let (run, rows) = load(dir)?;
    let lock = run
        .lock
        .as_ref()
        .context("scored comparison requires an arm lock")?;
    let evidence: Isolation =
        serde_json::from_reader(File::open(dir.join("isolation.json")).with_context(|| {
            format!(
                "scored comparison requires completed sweep isolation evidence in {}",
                dir.display()
            )
        })?)?;
    ensure!(
        evidence.schema == 1,
        "unsupported isolation evidence schema"
    );
    check_observations(lock, evidence.gpu_samples, evidence.sampled_peak_mib)?;
    ensure!(
        evidence.lock_sha256 == sha256_file(&dir.join("lock.json"))?
            && evidence.requests_sha256 == sha256_file(&dir.join("requests.jsonl"))?,
        "isolation evidence does not match the run files"
    );
    Ok((run, rows))
}

pub fn summarize(receipt: &RunReceipt, rows: &[Observation]) -> Report {
    let mixed = receipt.header.suite == Suite::Mixed;
    let mut samples: BTreeMap<Class, ClassSamples> = BTreeMap::new();
    let mut failures = BTreeMap::new();
    let (mut successes, mut eligible, mut warm_hits, mut warm_misses, mut warm_unknown) =
        (0, 0, 0, 0, 0);
    let mut warm_cached_tokens = 0;
    let mut missing_visible_intervals = 0;
    let (mut tpot, mut gaps, mut prefill, mut decode, mut lag) =
        (vec![], vec![], vec![], vec![], vec![]);
    let (mut timeline, mut output_total) = (Vec::with_capacity(rows.len() * 2), 0);
    let mut first_dispatch = f64::INFINITY;
    let mut last_finished = 0_f64;
    for row in rows {
        lag.push((row.dispatched_ms - row.scheduled_ms as f64).max(0.));
        timeline.push((row.dispatched_ms, 1));
        timeline.push((row.finished_ms, -1));
        first_dispatch = first_dispatch.min(row.dispatched_ms);
        last_finished = last_finished.max(row.finished_ms);
        let cell = samples.entry(row.class).or_default();
        cell.offered += 1;
        if !row.success() {
            *failures
                .entry(row.error.clone().unwrap_or_else(|| "invalid result".into()))
                .or_insert(0) += 1;
            continue;
        }
        if let Some(tokens) = row.cached_tokens {
            cell.cache_samples += 1;
            cell.cache_hits += usize::from(tokens > 0);
            cell.cached_prompt_tokens += tokens;
            cell.max_cached_prompt_tokens = cell.max_cached_prompt_tokens.max(tokens);
        }
        if row.class == Class::Warm {
            match row.cached_tokens {
                Some(tokens) => {
                    warm_cached_tokens += tokens;
                    if tokens >= 8192 {
                        warm_hits += 1;
                    } else {
                        warm_misses += 1;
                    }
                }
                None => warm_unknown += 1,
            }
        }
        successes += 1;
        let ttft = row.ttft_ms().unwrap_or(f64::INFINITY);
        cell.ttft_ms.push(ttft);
        if let Some(ms) = row.server_queue_ms {
            cell.server_queue_ms.push(ms);
        }
        if let Some(ms) = row.server_first_prefill_wait_ms {
            cell.server_first_prefill_wait_ms.push(ms);
        }
        if let Some(ms) = row.server_prefill_wait_ms {
            cell.server_prefill_wait_ms.push(ms);
        }
        let output = row.output_tokens.unwrap_or(0);
        output_total += output;
        if let Some(dt) = row.tpot_ms().filter(|x| *x > 0.) {
            decode.push(1000. / dt);
        }
        if let (Some(n), Some(cached), Some(dt)) =
            (row.prompt_tokens, row.cached_tokens, row.server_prefill_ms)
            && n >= cached
            && dt > 0.
        {
            prefill.push(1000. * (n - cached) as f64 / dt);
        }
        let mut streaming_ok = true;
        if output >= 32 {
            let dt = row.tpot_ms().unwrap_or(f64::INFINITY);
            if dt.is_finite() {
                tpot.push(dt);
            }
            if !dt.is_finite() || row.visible_gaps_ms.is_empty() {
                missing_visible_intervals += 1;
            }
            gaps.extend(&row.visible_gaps_ms);
            streaming_ok =
                dt <= 80. && quantile(row.visible_gaps_ms.clone(), 0.95).is_some_and(|v| v <= 200.);
        }
        let cache_ok = !mixed
            || !COLD_CLASSES.contains(&row.class)
            || row
                .cached_tokens
                .is_some_and(|tokens| tokens < COLD_CACHE_LIMIT);
        if row.class.ttft_slo_ms().is_none_or(|slo| ttft <= slo) && streaming_ok && cache_ok {
            eligible += 1;
        }
    }
    timeline.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let (mut active, mut peak) = (0i32, 0i32);
    for (_, change) in timeline {
        active += change;
        peak = peak.max(active);
    }
    let classes: BTreeMap<_, _> = samples
        .into_iter()
        .map(|(class, samples)| {
            (
                class,
                ClassStats {
                    offered: samples.offered,
                    valid_completions: samples.ttft_ms.len(),
                    p95_ttft_ms: quantile(samples.ttft_ms, 0.95),
                    ttft_limit_ms: class.ttft_slo_ms(),
                    server_queue_samples: samples.server_queue_ms.len(),
                    p95_server_queue_ms: quantile(samples.server_queue_ms, 0.95),
                    server_first_prefill_wait_samples: samples.server_first_prefill_wait_ms.len(),
                    p95_server_first_prefill_wait_ms: quantile(
                        samples.server_first_prefill_wait_ms,
                        0.95,
                    ),
                    server_prefill_wait_samples: samples.server_prefill_wait_ms.len(),
                    p95_server_prefill_wait_ms: quantile(samples.server_prefill_wait_ms, 0.95),
                    cache_samples: samples.cache_samples,
                    cache_hits: samples.cache_hits,
                    cached_prompt_tokens: samples.cached_prompt_tokens,
                    max_cached_prompt_tokens: samples.max_cached_prompt_tokens,
                },
            )
        })
        .collect();
    let p95_tpot = quantile(tpot, 0.95);
    let p95_gap = quantile(gaps, 0.95);
    let pass = mixed
        && !rows.is_empty()
        && successes * 100 >= rows.len() * 99
        && [Class::Cold2k, Class::Cold8k, Class::Cold16k, Class::Warm]
            .into_iter()
            .all(|class| {
                classes
                    .get(&class)
                    .and_then(|c| c.p95_ttft_ms)
                    .is_some_and(|v| v <= class.ttft_slo_ms().unwrap())
            })
        && p95_tpot.is_some_and(|v| v <= 80.)
        && p95_gap.is_some_and(|v| v <= 200.)
        && COLD_CLASSES.iter().all(|class| {
            classes.get(class).is_some_and(|c| {
                c.cache_samples == c.valid_completions
                    && c.max_cached_prompt_tokens < COLD_CACHE_LIMIT
            })
        })
        && warm_unknown == 0
        && missing_visible_intervals == 0;
    let duration = last_finished - first_dispatch;
    Report {
        engine: receipt.engine_label.clone(),
        offered_rps: receipt.header.offered_rps,
        offer_span_ms: receipt.header.offer_window_ms,
        offered: rows.len(),
        valid_completions: successes,
        eligible,
        goodput_rps: (mixed && receipt.header.offer_window_ms > 0)
            .then(|| eligible as f64 * 1000. / receipt.header.offer_window_ms as f64),
        p95_dispatch_lag_ms: quantile(lag, 0.95),
        p95_client_tpot_ms: p95_tpot,
        p95_client_stream_gap_ms: p95_gap,
        steady_decode_tok_s_p50: quantile(decode, 0.5),
        aggregate_output_tok_s: (duration > 0.).then(|| output_total as f64 * 1000. / duration),
        computed_prompt_tok_s_p50: quantile(prefill, 0.5),
        warm_hits,
        warm_misses,
        warm_unknown,
        missing_visible_intervals,
        warm_cached_tokens,
        observed_dispatch_peak: peak as usize,
        classes,
        failures,
        mixed_slo_pass: pass,
        arm_locked: receipt.lock.is_some(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::{fs, io::Write};

    fn mixed_fixture() -> Result<(RunReceipt, Vec<Observation>)> {
        let receipt: RunReceipt = serde_json::from_value(json!({
            "schema": 1, "started_unix_ms": 0, "manifest_sha256": "", "replay_artifact_sha256": "",
            "engine_label": "test", "model": "test", "route": "rendered", "endpoint": "",
            "chat_template_kwargs": false, "deadline_ms": 90_000, "arrivals": 4,
            "header": {
                "schema": 1, "suite":"mixed", "split":"dev", "seed": 0,
                "tokenizer_sha256":"", "template_sha256":"", "primers": [],
                "offer_window_ms": 4000, "offered_rps": 1.0,
            }
        }))?;
        let rows = [Class::Cold2k, Class::Cold8k, Class::Cold16k, Class::Warm]
            .into_iter()
            .enumerate()
            .map(|(i, class)| {
                serde_json::from_value::<Observation>(json!({
                    "id": i.to_string(), "class": class, "correct": true, "status": 200,
                    "scheduled_ms": 0, "dispatched_ms": 0.0, "finished_ms": 600.0,
                    "first_visible_ms": 200.0, "last_visible_ms": 590.0,
                    "visible_events": 40, "visible_gaps_ms": vec![10.0; 39], "output_tokens": 40,
                    "cached_tokens": if class == Class::Warm { 8192 } else { 0 },
                }))
            })
            .collect::<serde_json::Result<Vec<_>>>()?;
        Ok((receipt, rows))
    }

    #[test]
    fn mixed_pass_requires_observed_cold_prompts() -> Result<()> {
        let (receipt, mut rows) = mixed_fixture()?;
        let control = summarize(&receipt, &rows);
        assert!(control.mixed_slo_pass);
        assert_eq!(control.goodput_rps, Some(1.0));

        rows[1].cached_tokens = Some(4);
        assert!(summarize(&receipt, &rows).mixed_slo_pass);
        rows[1].cached_tokens = Some(16);
        assert!(!summarize(&receipt, &rows).mixed_slo_pass);

        rows[1].cached_tokens = Some(1792);
        let partial = summarize(&receipt, &rows);
        assert!(!partial.mixed_slo_pass);
        assert_eq!(partial.valid_completions, 4);
        assert_eq!(partial.goodput_rps, Some(0.75));
        assert_eq!(partial.classes[&Class::Cold8k].cached_prompt_tokens, 1792);

        rows[1].cached_tokens = None;
        let unknown = summarize(&receipt, &rows);
        assert!(!unknown.mixed_slo_pass);
        assert_eq!(unknown.classes[&Class::Cold8k].cache_samples, 0);
        Ok(())
    }

    fn locked_run(dir: &Path, rate: usize) -> Result<ArmLock> {
        let (mut receipt, rows) = mixed_fixture()?;
        let lock: ArmLock = serde_json::from_value(json!({
            "schema": 1, "lane": "awq", "engine": "meshify", "version": "test",
            "source_revision": "a".repeat(40), "artifact_sha256": "a".repeat(64),
            "dependencies_sha256": "b".repeat(64), "launch_config_sha256": "c".repeat(64),
            "allocation_evidence_sha256": "d".repeat(64), "launch_argv": ["meshify-engine"],
            "pack": {
                "repo": "Qwen/Qwen3-14B-AWQ", "revision": "31c69efc29464b6bb0aee1398b5a7b50a99340c3",
                "files_sha256": "e".repeat(64),
            },
            "device": {"uuid": "GPU-test", "name": "CMP", "driver": "test", "sm_count": 74,
                       "memory_mib": 65536, "power_limit_w": 180.0},
            "allocation": {"context": 32768, "slots": 4, "kv_tokens": 49152,
                           "kv_dtype": "bf16", "page_tokens": 16, "peak_limit_mib": 22528},
        }))?;
        receipt.manifest_sha256 = rate.to_string();
        receipt.header.offered_rps = Some(rate as f64);
        receipt.header.offer_window_ms = 4000 / rate as u64;
        receipt.lock = Some(lock.clone());
        fs::create_dir(dir)?;
        create_json(&dir.join("lock.json"), &receipt)?;
        let mut requests = File::create_new(dir.join("requests.jsonl"))?;
        for row in rows {
            serde_json::to_writer(&mut requests, &row)?;
            writeln!(requests)?;
        }
        Ok(lock)
    }

    #[test]
    fn scoring_requires_completed_isolation() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let design = temp.path().join("design.json");
        let paths: Vec<_> = (0..8).map(|i| temp.path().join(i.to_string())).collect();
        create_json(
            &design,
            &json!({"blocks": [{"session": "test", "points": paths.chunks(4).collect::<Vec<_>>()}]}),
        )?;
        let arms = paths
            .iter()
            .enumerate()
            .map(|(i, dir)| locked_run(dir, 1 + i / 4))
            .collect::<Result<Vec<_>>>()?;
        let (run, rows) = load(&paths[0])?;
        assert!(summarize(&run, &rows).mixed_slo_pass);
        assert!(
            matched(&paths[..4])
                .err()
                .unwrap()
                .to_string()
                .contains("isolation evidence")
        );
        assert!(
            crate::boundary::evaluate(&design)
                .err()
                .unwrap()
                .to_string()
                .contains("isolation evidence")
        );

        for (dir, arm) in paths.iter().zip(&arms) {
            record_isolation(dir, arm, 2, u64::from(arm.allocation.peak_limit_mib))?;
        }
        assert_eq!(matched(&paths[..4])?.median_gain_pct, 0.);
        crate::boundary::evaluate(&design)?;
        Ok(())
    }

    #[test]
    fn isolation_evidence_rejects_invalid_samples_and_edited_receipts() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let dir = temp.path().join("run");
        let arm = locked_run(&dir, 1)?;
        let evidence_path = dir.join("isolation.json");
        let peak = u64::from(arm.allocation.peak_limit_mib);
        assert!(record_isolation(&dir, &arm, 1, peak).is_err());
        assert!(record_isolation(&dir, &arm, 2, peak + 1).is_err());
        assert!(!evidence_path.exists());

        record_isolation(&dir, &arm, 2, peak)?;
        load_isolated(&dir)?;
        for name in ["lock.json", "requests.jsonl"] {
            let path = dir.join(name);
            let original = fs::read(&path)?;
            let mut changed = original.clone();
            changed.insert(changed.len() - 1, b' ');
            fs::write(&path, changed)?;
            load(&dir)?;
            assert!(
                load_isolated(&dir)
                    .unwrap_err()
                    .to_string()
                    .contains("does not match")
            );
            fs::write(&path, original)?;
        }
        let mut evidence: Isolation = serde_json::from_reader(File::open(&evidence_path)?)?;
        evidence.gpu_samples = 1;
        fs::write(&evidence_path, serde_json::to_vec(&evidence)?)?;
        assert!(
            load_isolated(&dir)
                .unwrap_err()
                .to_string()
                .contains("GPU sample")
        );
        evidence.gpu_samples = 2;
        evidence.sampled_peak_mib = peak + 1;
        fs::write(&evidence_path, serde_json::to_vec(&evidence)?)?;
        assert!(
            load_isolated(&dir)
                .unwrap_err()
                .to_string()
                .contains("above the arm cap")
        );
        Ok(())
    }
}

#[derive(Serialize)]
pub struct MatchedComparison {
    pub paired_pct: Vec<[f64; 2]>,
    pub median_gain_pct: f64,
    pub max_control_drift_pct: f64,
    pub paired_block_95_pct: Option<[f64; 2]>,
    pub primary_screen_pass: bool,
    pub primary_release_pass: bool,
}

// This compares primary goodput at one common offered rate. A boundary claim
// also needs adjacent rate runs and separate feature/secondary/soak receipts.
pub fn matched(paths: &[PathBuf]) -> Result<MatchedComparison> {
    ensure!(
        paths.len() >= 4 && paths.len().is_multiple_of(4),
        "supply ordered A B B A run dirs per block"
    );
    let mut pairs = Vec::new();
    let mut block_effects = Vec::new();
    let mut drift = 0_f64;
    let mut control: Option<RunReceipt> = None;
    let mut candidate: Option<RunReceipt> = None;
    let mut ref_header = None;
    let mut counts = BTreeMap::<(bool, Class), usize>::new();
    let mut run_ids = HashSet::new();
    for paths in paths.chunks_exact(4) {
        let mut metrics = Vec::new();
        for (position, path) in paths.iter().enumerate() {
            ensure!(
                run_ids.insert(path.canonicalize()?),
                "duplicate run directory"
            );
            let (run, rows) = load_isolated(path)?;
            let arm = run
                .lock
                .as_ref()
                .context("matched comparison requires arm lock")?;
            ensure!(
                run.header.suite == Suite::Mixed && run.deadline_ms == 90_000,
                "matched mixed run requires 90-second request deadline"
            );
            if let Some(header) = ref_header.as_ref() {
                ensure!(
                    &run.manifest_sha256 == header,
                    "comparison uses different manifests"
                );
            } else {
                ref_header = Some(run.manifest_sha256.clone());
            }
            let incumbent = matches!(position, 0 | 3);
            let key = if incumbent {
                &mut control
            } else {
                &mut candidate
            };
            if let Some(reference) = key.as_ref() {
                let r = reference.lock.as_ref().unwrap();
                r.require_match(arm)?;
                ensure!(
                    r.engine == arm.engine
                        && r.artifact_sha256 == arm.artifact_sha256
                        && r.dependencies_sha256 == arm.dependencies_sha256
                        && r.launch_config_sha256 == arm.launch_config_sha256
                        && r.launch_argv == arm.launch_argv
                        && reference.model == run.model
                        && reference.route == run.route
                        && reference.chat_template_kwargs == run.chat_template_kwargs
                        && reference.replay_artifact_sha256 == run.replay_artifact_sha256,
                    "arm changed between loads"
                );
            } else {
                *key = Some(run.clone());
            }
            if let (Some(a), Some(b)) = (&control, &candidate) {
                a.lock
                    .as_ref()
                    .unwrap()
                    .require_match(b.lock.as_ref().unwrap())?;
                ensure!(
                    a.replay_artifact_sha256 == b.replay_artifact_sha256 && a.route == b.route,
                    "replay client or HTTP route changed between arms"
                );
            }
            let r = summarize(&run, &rows);
            for (class, stats) in &r.classes {
                *counts.entry((incumbent, *class)).or_default() += stats.valid_completions;
            }
            ensure!(
                r.mixed_slo_pass,
                "arm {} did not pass mixed SLOs",
                path.display()
            );
            metrics.push(r.goodput_rps.filter(|v| *v > 0.).context("no goodput")?);
        }
        let gain = |a: f64, b: f64| 100. * (b / a - 1.);
        let pair = [gain(metrics[0], metrics[1]), gain(metrics[3], metrics[2])];
        drift = drift.max(gain(metrics[0].min(metrics[3]), metrics[0].max(metrics[3])));
        block_effects.push((pair[0] + pair[1]) / 2.);
        pairs.push(pair);
    }
    let mut effects = pairs.iter().flatten().copied().collect::<Vec<_>>();
    effects.sort_unstable_by(f64::total_cmp);
    let median = (effects[effects.len() / 2 - 1] + effects[effects.len() / 2]) / 2.;
    let screen = effects[0] > 0. && median >= 2. && median > drift;
    let interval = if block_effects.len() >= 3 {
        let mut rng = ChaCha8Rng::seed_from_u64(8297);
        let resampled = (0..10_000)
            .map(|_| {
                block_effects
                    .iter()
                    .map(|_| block_effects[rng.random_range(0..block_effects.len())])
                    .sum::<f64>()
                    / block_effects.len() as f64
            })
            .collect::<Vec<_>>();
        Some([
            quantile(resampled.clone(), 0.025).unwrap(),
            quantile(resampled, 0.975).unwrap(),
        ])
    } else {
        None
    };
    let enough = [Class::Cold2k, Class::Cold8k, Class::Cold16k, Class::Warm]
        .into_iter()
        .all(|c| {
            [true, false]
                .into_iter()
                .all(|arm| counts.get(&(arm, c)).copied().unwrap_or(0) >= 100)
        });
    let a = control.expect("nonempty block");
    Ok(MatchedComparison {
        paired_pct: pairs,
        median_gain_pct: median,
        max_control_drift_pct: drift,
        paired_block_95_pct: interval,
        primary_screen_pass: screen,
        primary_release_pass: screen
            && enough
            && interval.is_some_and(|[lower, _]| lower > 0.)
            && a.header.split == Split::HeldOut
            && a.header.offer_window_ms >= 180_000,
    })
}
