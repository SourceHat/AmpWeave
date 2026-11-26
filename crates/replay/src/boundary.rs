use crate::{
    fixtures::{Class, Split, Suite},
    receipt::ArmLock,
    report::{self, Report},
    run::RunReceipt,
};
use anyhow::{Context, Result, ensure};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet},
    fs::File,
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
struct Design {
    blocks: Vec<Block>,
}

#[derive(Deserialize)]
struct Block {
    session: String,
    // Each point is the four independent A, B, B, A loads at a common rate.
    points: Vec<[PathBuf; 4]>,
}

#[derive(Serialize)]
struct Point {
    offered_rps: f64,
    arms: Vec<Report>,
}

#[derive(Serialize)]
struct Limit {
    best_passing_offered_rps: f64,
    best_passing_goodput_rps: f64,
    next_failed_offered_rps: Option<f64>,
}

#[derive(Serialize)]
struct BlockReport {
    session: String,
    curve: Vec<Point>,
    arms: Vec<Option<Limit>>,
    paired_gain_pct: Option<[f64; 2]>,
}

#[derive(Serialize)]
pub struct Review {
    blocks: Vec<BlockReport>,
    median_gain_pct: Option<f64>,
    max_control_drift_pct: Option<f64>,
    minimum_resolved_gain_pct: Option<f64>,
    paired_block_95_pct: Option<[f64; 2]>,
    primary_screen_pass: bool,
    primary_repeatability_pass: bool,
}

fn compare_arm(reference: &RunReceipt, run: &RunReceipt) -> Result<()> {
    let a = reference.lock.as_ref().unwrap();
    let b = run.lock.as_ref().unwrap();
    a.require_match(b)?;
    ensure!(
        a.engine == b.engine
            && a.artifact_sha256 == b.artifact_sha256
            && a.dependencies_sha256 == b.dependencies_sha256
            && a.launch_config_sha256 == b.launch_config_sha256
            && a.launch_argv == b.launch_argv
            && a.source_revision == b.source_revision
            && a.allocation.page_tokens == b.allocation.page_tokens
            && reference.model == run.model
            && reference.chat_template_kwargs == run.chat_template_kwargs,
        "arm changed between load points"
    );
    Ok(())
}

pub fn evaluate(path: &Path) -> Result<Review> {
    let design: Design = serde_json::from_reader(File::open(path)?)?;
    let parent = path
        .parent()
        .context("comparison file has no parent directory")?;
    ensure!(!design.blocks.is_empty(), "no boundary comparison blocks");
    let mut base: Option<RunReceipt> = None;
    let mut references = [None, None];
    let mut reports = vec![];
    let mut visited = HashSet::new();
    let mut sessions = HashSet::new();
    let mut points_in_first_block = vec![];
    let mut counts = BTreeMap::new();
    let mut held_out = true;
    let mut measured_pairs = vec![];
    let mut controls = vec![];
    let mut resolved_gains = vec![];
    let mut bracketed = true;
    for block in design.blocks {
        ensure!(
            !block.session.is_empty() && block.points.len() >= 2,
            "block needs a session and at least two rates"
        );
        sessions.insert(block.session.clone());
        let mut curve: Vec<Point> = vec![];
        for paths in block.points {
            let mut arms = vec![];
            let mut rate = 0.;
            let mut manifest = String::new();
            for (i, dir) in paths.iter().enumerate() {
                let dir = parent.join(dir).canonicalize()?;
                ensure!(visited.insert(dir.clone()), "the same run appears twice");
                let (run, rows) = report::load_isolated(&dir)?;
                let locked = run
                    .lock
                    .as_ref()
                    .context("boundary claims require locked arms")?;
                ensure!(
                    run.header.suite == Suite::Mixed && run.deadline_ms == 90_000,
                    "boundary runs need the mixed suite and 90-second deadline"
                );
                let rps = run.header.offered_rps.context("missing offered rate")?;
                ensure!(rps.is_finite() && rps > 0., "invalid offered rate");
                if i == 0 {
                    rate = rps;
                    manifest = run.manifest_sha256.clone();
                }
                ensure!(
                    rps == rate && run.manifest_sha256 == manifest,
                    "four loads at a rate must use the same manifest"
                );
                held_out &=
                    run.header.split == Split::HeldOut && run.header.offer_window_ms >= 180_000;
                if let Some(first) = &base {
                    let other: &ArmLock = first.lock.as_ref().unwrap();
                    locked.require_match(other)?;
                    ensure!(
                        first.route == run.route
                            && first.replay_artifact_sha256 == run.replay_artifact_sha256,
                        "client binary or HTTP route changed"
                    );
                } else {
                    base = Some(run.clone());
                }
                let arm = usize::from(matches!(i, 1 | 2));
                if let Some(reference) = &references[arm] {
                    compare_arm(reference, &run)?;
                } else {
                    references[arm] = Some(run.clone());
                }
                arms.push(report::summarize(&run, &rows));
            }
            ensure!(
                curve.last().is_none_or(|p| rate > p.offered_rps),
                "rates must increase within a block"
            );
            curve.push(Point {
                offered_rps: rate,
                arms,
            });
        }
        let rates = curve.iter().map(|p| p.offered_rps).collect::<Vec<_>>();
        if points_in_first_block.is_empty() {
            points_in_first_block = rates;
        } else {
            ensure!(
                points_in_first_block == rates,
                "every block needs the same tested rate grid"
            );
        }
        let mut limits = vec![];
        for i in 0..4 {
            let passing = curve.iter().rposition(|p| p.arms[i].mixed_slo_pass);
            let Some(at) = passing else {
                limits.push(None);
                bracketed = false;
                continue;
            };
            let next = curve.get(at + 1).map(|next| next.offered_rps);
            bracketed &= next.is_some();
            let best = &curve[at];
            let arm = usize::from(matches!(i, 1 | 2));
            for (&class, stats) in &best.arms[i].classes {
                *counts.entry((arm, class)).or_insert(0) += stats.valid_completions;
            }
            limits.push(Some(Limit {
                best_passing_offered_rps: best.offered_rps,
                best_passing_goodput_rps: best.arms[i]
                    .goodput_rps
                    .context("passing rate has no goodput")?,
                next_failed_offered_rps: next,
            }));
        }
        let gain = |a: f64, b: f64| 100. * (b / a - 1.);
        let rates = limits
            .iter()
            .map(|l| l.as_ref().map(|x| x.best_passing_goodput_rps))
            .collect::<Option<Vec<_>>>();
        let paired_gain_pct = if let Some(r) = rates
            && r.iter().all(|&n| n > 0.)
        {
            controls.push(gain(r[0].min(r[3]), r[0].max(r[3])));
            for (a, b) in [(0, 1), (3, 2)] {
                if let Some(upper) = limits[a].as_ref().and_then(|x| x.next_failed_offered_rps) {
                    resolved_gains.push(gain(upper, r[b]));
                }
            }
            let effects = [gain(r[0], r[1]), gain(r[3], r[2])];
            measured_pairs.push(effects);
            Some(effects)
        } else {
            None
        };
        reports.push(BlockReport {
            session: block.session,
            curve,
            arms: limits,
            paired_gain_pct,
        });
    }
    let mut effects = measured_pairs.iter().flatten().copied().collect::<Vec<_>>();
    effects.sort_unstable_by(f64::total_cmp);
    let median = (!effects.is_empty())
        .then(|| (effects[effects.len() / 2 - 1] + effects[effects.len() / 2]) / 2.);
    let drift = controls.into_iter().max_by(f64::total_cmp);
    let lower = resolved_gains.into_iter().min_by(f64::total_cmp);
    let all_measured = reports.len() == measured_pairs.len();
    let screen = all_measured
        && bracketed
        && effects.first().is_some_and(|&v| v > 0.)
        && lower.is_some_and(|v| v >= 2.)
        && median.zip(drift).is_some_and(|(g, d)| g >= 2. && g > d);
    let interval = if all_measured && measured_pairs.len() >= 3 {
        let effects = measured_pairs
            .iter()
            .map(|p| (p[0] + p[1]) / 2.)
            .collect::<Vec<_>>();
        let mut rng = ChaCha8Rng::seed_from_u64(8297);
        let mut draws = (0..10_000)
            .map(|_| {
                effects
                    .iter()
                    .map(|_| effects[rng.random_range(0..effects.len())])
                    .sum::<f64>()
                    / effects.len() as f64
            })
            .collect::<Vec<_>>();
        draws.sort_unstable_by(f64::total_cmp);
        Some([draws[249], draws[9749]])
    } else {
        None
    };
    let enough = [Class::Cold2k, Class::Cold8k, Class::Cold16k, Class::Warm]
        .into_iter()
        .all(|c| {
            [0, 1]
                .into_iter()
                .all(|a| counts.get(&(a, c)).copied().unwrap_or(0) >= 100)
        });
    Ok(Review {
        blocks: reports,
        median_gain_pct: median,
        max_control_drift_pct: drift,
        minimum_resolved_gain_pct: lower,
        paired_block_95_pct: interval,
        primary_screen_pass: screen,
        primary_repeatability_pass: screen
            && held_out
            && enough
            && sessions.len() >= 2
            && interval.is_some_and(|p| p[0] > 0.),
    })
}
