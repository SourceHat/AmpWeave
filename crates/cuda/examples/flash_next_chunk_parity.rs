//! Compare the same prefix and suffix with different forward shapes.
use ampweave_core::ampweave::PAGE;
use ampweave_core::flash_next::DecoderLayout;
use ampweave_cuda::native::flash_next::pipeline::{
    Limits, Observation, Pipeline, ProbeOutput, Segment,
};
use ampweave_cuda::native::inkling_q8::Encoding;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{env, io, path::Path, time::Instant};

fn compare(a: &[Observation], b: &[Observation]) -> Result<Vec<Value>> {
    ensure!(
        !a.is_empty() && a.len() == b.len(),
        "invalid Flash Next traces"
    );
    a.iter().zip(b).map(|(a,b)| {
        ensure!(a.layer == b.layer && a.residual.len() == b.residual.len(), "trace shape mismatch");
        let (rms, exact) = error(&a.residual, &b.residual)?;
        Ok(json!({"layer": a.layer, "residual_rms": rms, "bitwise_equal": exact,
                  "expert_differences": a.experts.iter().filter(|id| !b.experts.contains(id)).count()}))
    }).collect()
}

fn error(a: &[f32], b: &[f32]) -> Result<(f64, bool)> {
    ensure!(
        !a.is_empty() && a.len() == b.len(),
        "misaligned probe vectors"
    );
    let (mut diff, mut sq, mut exact) = (0_f64, 0_f64, true);
    for (&x, &y) in a.iter().zip(b) {
        ensure!(x.is_finite() && y.is_finite(), "nonfinite probe output");
        diff += (f64::from(x) - f64::from(y)).powi(2);
        sq += f64::from(y).powi(2);
        exact &= x.to_bits() == y.to_bits();
    }
    Ok(((diff / sq.max(1e-20)).sqrt(), exact))
}

fn main() -> Result<()> {
    let name = env::args_os()
        .nth(1)
        .context("expected Flash Next checkpoint")?;
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one GPU UUID"
    );
    let input: Vec<Vec<u32>> = serde_json::from_reader(io::stdin().lock())?;
    let tokens = input.first().context("expected long fixture")?;
    ensure!(
        (PAGE + 1..=2 * PAGE).contains(&tokens.len()),
        "invalid fixture size"
    );
    let dir = Path::new(&name);
    let mut limits = Limits {
        context: 2 * PAGE,
        pool: 8 * PAGE,
        rows: 2 * PAGE,
        slots: 2,
        rewind: 2,
        cache_encoding: if env::args_os().any(|v| v == "--rotated-q8") {
            Encoding::Rotated
        } else {
            Encoding::Direct
        },
        partitioned_projections: false,
        vision: false,
        draft: None,
        vram_limit_bytes: None,
        reserve_bytes: 2 << 30,
        workspace_bytes: 1 << 30,
    };
    if env::args_os().any(|v| v == "--staged-trunk") {
        limits.pool = 12 * PAGE;
        limits.slots = 5;
        return staged(
            dir,
            &uuid,
            limits,
            tokens,
            input.get(1).context("missing second fixture")?,
        );
    }
    let mut m = Pipeline::load_prefix_probe(dir, &uuid, limits, 8)?;
    let split = if env::args_os().any(|v| v == "--single-tail") {
        tokens.len() - 1
    } else {
        PAGE
    };
    let mut cases = Vec::new();
    for stable in [false, true, false] {
        m.set_stable_matmul(stable);
        let prefix = [Segment {
            preceding: &[],
            tokens: &tokens[..split],
            position: 0,
            slot: 0,
            pages: [2, 1][..split.div_ceil(PAGE)].to_vec().into(),
            reset: true,
            score: false,
        }];
        let tail = [Segment {
            preceding: &tokens[..split],
            tokens: &tokens[split..],
            position: split,
            slot: 0,
            pages: vec![2, 1].into(),
            reset: false,
            score: false,
        }];
        let whole = [Segment {
            preceding: &[],
            tokens,
            position: 0,
            slot: 1,
            pages: vec![5, 4].into(),
            reset: true,
            score: false,
        }];
        // Both storage assignments and the two causal chunk shapes stay fixed.
        m.forward(&whole)?;
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let start = Instant::now();
        m.forward(&prefix)?;
        m.forward_trace(&tail, &mut a)?;
        m.forward_trace(&whole, &mut b)?;
        cases.push(
            json!({"stable": stable, "elapsed_ms": start.elapsed().as_secs_f64() * 1e3,
                          "layers": compare(&a,&b)?}),
        );
    }
    println!("{}", json!({"cases": cases, "tokens": tokens.len()}));
    Ok(())
}

fn staged(dir: &Path, uuid: &str, limits: Limits, long: &[u32], short: &[u32]) -> Result<()> {
    ensure!(short.len() >= 2, "missing second Flash Next fixture");
    fn segment<'a>(
        history: &'a [u32],
        start: usize,
        slot: usize,
        pages: &'a [u32],
        reset: bool,
        score: bool,
    ) -> Segment<'a> {
        Segment {
            preceding: &history[..start],
            tokens: &history[start..],
            position: start,
            slot,
            pages: pages[..history.len().div_ceil(PAGE)].to_vec().into(),
            reset,
            score,
        }
    }
    let last = long.len() - 1;
    let phases: &[&[Segment<'_>]] = &[
        &[segment(long, 0, 0, &[0, 1], true, true)],
        &[segment(&long[..PAGE], 0, 1, &[2], true, false)],
        &[segment(long, PAGE, 1, &[2, 3], false, true)],
        &[segment(&long[..last], 0, 2, &[4, 5], true, false)],
        &[segment(long, last, 2, &[4, 5], false, true)],
        &[segment(&long[..last], 0, 3, &[6, 7], true, false)],
        &[segment(&short[..1], 0, 4, &[8], true, false)],
        &[
            segment(&short[..2], 1, 4, &[8], false, false),
            segment(long, last, 3, &[6, 7], false, true),
        ],
    ];
    let layer_count = DecoderLayout::read(dir)?.text.num_hidden_layers;
    let mut traces: [Vec<Vec<Observation>>; 2] =
        std::array::from_fn(|_| (0..phases.len()).map(|_| Vec::new()).collect());
    let mut residuals: [Vec<Option<Vec<f32>>>; 2] =
        std::array::from_fn(|_| vec![None; phases.len()]);
    let mut logits: [Vec<Vec<Vec<f32>>>; 2] =
        std::array::from_fn(|_| vec![Vec::new(); phases.len()]);
    let mut loads = Vec::new();
    for start in (0..layer_count).step_by(16) {
        let end = (start + 16).min(layer_count);
        let begin = Instant::now();
        let mut m = Pipeline::load_probe_stage(dir, uuid, limits, start..end)?;
        loads.push(json!({
            "layers": [start,end], "load_seconds": begin.elapsed().as_secs_f64(),
            "resident_bytes": m.resident_bytes()?,
        }));
        for arm in 0..2 {
            m.set_stable_matmul(arm == 1);
            for (j, jobs) in phases.iter().enumerate() {
                let trace = jobs.iter().any(|s| s.score).then_some(&mut traces[arm][j]);
                match m.forward_probe_stage(jobs, residuals[arm][j].take().as_deref(), trace)? {
                    ProbeOutput::Residual(values) => residuals[arm][j] = Some(values),
                    ProbeOutput::Scores(values) => logits[arm][j] = values,
                }
            }
        }
    }
    let mut arms = Vec::new();
    for arm in 0..2 {
        let mut geometry = Vec::new();
        for (name, phase) in [("page_tail", 2), ("single_row", 4), ("two_rows", 7)] {
            let (a, b) = (&logits[arm][0], &logits[arm][phase]);
            ensure!(
                a.len() == 1 && b.len() == 1 && a[0].len() == b[0].len(),
                "invalid probe scores"
            );
            let (rms, exact) = error(&a[0], &b[0])?;
            let layers = compare(&traces[arm][0], &traces[arm][phase])?;
            let top = |x: &[f32]| {
                x.iter()
                    .enumerate()
                    .max_by(|x, y| x.1.total_cmp(y.1))
                    .map(|(i, _)| i)
            };
            geometry.push(json!({"shape": name,
                "top_matches": top(&a[0]) == top(&b[0]),
                "score_count": a[0].len(),
                "logit_rms": rms,
                "logits_exact": exact,
                "layers": layers}));
        }
        arms.push(json!({"stable": arm == 1, "geometry": geometry}));
    }
    println!(
        "{}",
        json!({"tokens": long.len(), "loads": loads, "arms": arms})
    );
    Ok(())
}
