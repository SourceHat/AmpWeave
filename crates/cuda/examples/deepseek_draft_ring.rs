//! Compare DSpark prefix forks and updates against freshly projected context.
use ampweave_core::{
    deepseek::{DraftRequest, ResidualLayout, WindowSequence},
    model::WeightArchive,
};
use ampweave_cuda::native::{
    Gpu,
    deepseek::{
        Input, Output,
        draft::{Draft, PreparedContext},
    },
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::json;
use std::{env, path::Path, time::Instant};

fn features(
    width: usize,
    start: usize,
    end: usize,
    split: usize,
    salt: usize,
) -> impl Iterator<Item = u16> {
    (start..end).flat_map(move |row| {
        let salt = if row >= split { salt } else { 0 };
        (0..width).map(move |col| {
            let i = row * width + col;
            let pattern = (i * 53 + i / 41 * 13 + salt * (1 + col % 31)) % 257;
            bf16::from_f32((pattern as f32 - 128.) / 128.).to_bits()
        })
    })
}

fn score(
    prepared: &mut PreparedContext<'_>,
    g: &Gpu,
    input: &Input,
    output: &Output,
    anchors: &[u32],
) -> Result<(Vec<Vec<u32>>, Vec<f32>)> {
    let mut scores = Vec::new();
    let proposals = prepared.propose_observed(
        g,
        input,
        output,
        anchors,
        |_, _| Ok(()),
        |layer, p| {
            if layer.is_none() {
                scores = g.download(p)?;
            }
            Ok(())
        },
    )?;
    ensure!(
        !scores.is_empty() && scores.iter().all(|s| s.is_finite()),
        "invalid DSpark scores"
    );
    Ok((proposals, scores))
}

fn main() -> Result<()> {
    let arg = env::args_os()
        .nth(1)
        .context("expected DeepSeek model directory")?;
    let model = Path::new(&arg);
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one admitted GPU UUID"
    );
    let mut g = Gpu::open_ampweave(&uuid)?;
    g.full_precision_reduction(true)?;
    g.set_stable_fp16_matmul(true);
    let start = Instant::now();
    let weights = WeightArchive::open(model)?;
    let residual = ResidualLayout::open(model)?;
    let draft = Draft::load(&g, model, &weights)?;
    let input = Input::load(&g, &weights, residual)?;
    let output = Output::load(&g, &weights, residual)?;
    let mut live = draft.workspace_with_slots(&g, 2, 3)?;
    let mut fresh = draft.workspace(&g, 2)?;
    let d = draft.layout();
    let width = d.context_width();
    let prefix = d.window + 29;
    let initial = [
        WindowSequence {
            slot: 0,
            start: 0,
            rows: 16,
        },
        WindowSequence {
            slot: 0,
            start: 16,
            rows: prefix - 16,
        },
    ];
    for s in initial {
        let f = features(
            width,
            s.start.max(s.start + s.rows - s.rows.min(d.window)),
            s.start + s.rows,
            prefix,
            0,
        )
        .collect::<Vec<_>>();
        draft.commit(&g, &mut live, &[s], &g.upload(&f)?)?;
    }
    live.fork_slot(&g, 0, 2)?;
    live.fork_slot(&g, 2, 1)?;
    let branches = [
        WindowSequence {
            slot: 1,
            start: prefix,
            rows: 9,
        },
        WindowSequence {
            slot: 0,
            start: prefix,
            rows: 3,
        },
    ];
    let new = branches
        .iter()
        .flat_map(|s| features(width, s.start, s.start + s.rows, prefix, s.slot + 7))
        .collect::<Vec<_>>();
    draft.commit(&g, &mut live, &branches, &g.upload(&new)?)?;

    let slots = branches
        .iter()
        .map(|s| (s.slot, s.start + s.rows))
        .collect::<Vec<_>>();
    let recomputed = slots
        .iter()
        .flat_map(|&(slot, end)| features(width, end - d.window, end, prefix, slot + 7))
        .collect::<Vec<_>>();
    let positions = slots.iter().map(|&(_, pos)| pos).collect::<Vec<_>>();
    let recomputed = g.upload(&recomputed)?;
    let mut cached = draft.prepare_cached(&mut live, &slots)?;
    let mut control = draft.prepare(&g, &mut fresh, &positions, Some(&recomputed))?;
    let mut rms: f64 = 0.;
    let mut score_values = 0;
    for anchors in [[373, 1449], [612, 1071]] {
        let (a, av) = score(&mut cached, &g, &input, &output, &anchors)?;
        let (b, bv) = score(&mut control, &g, &input, &output, &anchors)?;
        ensure!(a == b && a[0] != a[1], "rolling DSpark changed a proposal");
        ensure!(
            av.len() == bv.len()
                && (a, av.clone()) == score(&mut cached, &g, &input, &output, &anchors)?,
            "proposal writes changed the committed context"
        );
        let delta = av
            .iter()
            .zip(&bv)
            .map(|(&a, &b)| f64::from(a - b).powi(2))
            .sum::<f64>();
        let energy = bv.iter().map(|&b| f64::from(b).powi(2)).sum::<f64>();
        rms = rms.max((delta / energy).sqrt());
        score_values += av.len();
    }
    drop(cached);
    live.fork_slot(&g, 2, 0)?;
    let cols = features(width, prefix - d.window, prefix, prefix, 0).collect::<Vec<_>>();
    let history = g.upload(&cols)?;
    let before = draft.propose(
        &g,
        &mut fresh,
        &input,
        &output,
        &[DraftRequest {
            anchor: 373,
            position: prefix,
        }],
        Some(&history),
    )?;
    let restored =
        draft
            .prepare_cached(&mut live, &[(0, prefix)])?
            .propose(&g, &input, &output, &[373])?;
    ensure!(
        restored == before,
        "rolling DSpark prefix fork changed the saved context"
    );
    live.reset_slot(0)?;
    ensure!(
        draft.prepare_cached(&mut live, &[(0, prefix)]).is_err()
            && draft
                .prepare_cached(&mut live, &[(0, 0)])?
                .propose(&g, &input, &output, &[612])?
                == draft.propose(
                    &g,
                    &mut fresh,
                    &input,
                    &output,
                    &[DraftRequest {
                        anchor: 612,
                        position: 0
                    }],
                    None
                )?,
        "reset DSpark exposed stale context"
    );
    ensure!(
        rms.is_finite() && rms <= 0.001,
        "rolling DSpark numerical mismatch"
    );
    println!(
        "{}",
        json!({
            "passed": true, "prefix_fork": true, "reset": true, "branches": 2,
            "window": d.window, "depth": d.depth, "score_values": score_values,
            "max_relative_score_rms": rms, "elapsed_s": start.elapsed().as_secs_f64(),
        })
    );
    Ok(())
}
