use ampweave_core::{
    deepseek::{DraftRequest, ResidualLayout},
    model::WeightArchive,
};
use ampweave_cuda::native::{
    Gpu,
    deepseek::{
        Input, Output,
        draft::{Draft, Sample},
    },
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::json;
use std::{env, io, path::PathBuf, time::Instant};

fn main() -> Result<()> {
    let root = PathBuf::from(
        env::args_os()
            .nth(1)
            .context("expected DeepSeek model directory")?,
    );
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one admitted GPU UUID"
    );
    let mut g = Gpu::open_ampweave(&uuid)?;
    g.full_precision_reduction(true)?;
    g.set_stable_fp16_matmul(true);
    let started = Instant::now();
    let weights = WeightArchive::open(&root)?;
    let residual = ResidualLayout::open(&root)?;
    let draft = Draft::load(&g, &root, &weights)?;
    let input = Input::load(&g, &weights, residual)?;
    let output = Output::load(&g, &weights, residual)?;
    let mut ws = draft.workspace(&g, 2)?;
    let mut reuse = draft.workspace(&g, 2)?;
    g.synchronize()?;
    let load_s = started.elapsed().as_secs_f64();
    let d = draft.layout();
    let left = DraftRequest {
        anchor: 373,
        position: d.window + 13,
    };
    let right = DraftRequest {
        anchor: 1449,
        position: 19,
    };
    let empty = DraftRequest {
        anchor: 612,
        position: 0,
    };
    let mut cases = Vec::new();
    for reqs in [vec![left], vec![left, right], vec![empty]] {
        let mut context = Vec::new();
        for req in &reqs {
            for pos in req.position.saturating_sub(d.window)..req.position {
                for col in 0..d.context_width() {
                    let i = pos * d.context_width() + col;
                    let v = (i * 53 + i / 41 * 13 + req.anchor as usize * 37) % 257;
                    context.push(bf16::from_f32((v as f32 - 128.) / 128.).to_bits());
                }
            }
        }
        let ctx = (!context.is_empty())
            .then(|| g.upload(&context))
            .transpose()?;
        let mut hidden = Vec::new();
        let mut scores = Vec::new();
        let mut experts = Vec::new();
        let tokens = draft.propose_observed(
            &g,
            &mut ws,
            &input,
            &output,
            &reqs,
            ctx.as_ref(),
            |op, p| {
                let name = match op {
                    Sample::Context => "context".to_owned(),
                    Sample::Layer(i) => format!("layer{i}"),
                    Sample::Normalized => "normalized".to_owned(),
                    Sample::AttentionInput(i) => format!("attention_input{i}"),
                    Sample::AttentionOutput(i) => format!("attention_output{i}"),
                    Sample::ExpertInput(i) => format!("expert_input{i}"),
                };
                let mut data = g.download(p)?;
                if matches!(op, Sample::AttentionInput(_) | Sample::ExpertInput(_)) {
                    data.truncate(reqs.len() * d.depth * d.hidden);
                }
                hidden.push((name, data));
                Ok(())
            },
            |layer, p| {
                if let Some(i) = layer {
                    let mut values = g.download(p)?;
                    values.truncate(reqs.len() * d.depth * d.hidden);
                    experts.push((i, values));
                } else {
                    scores = g.download(p)?;
                }
                Ok(())
            },
        )?;
        ensure!(
            scores.iter().all(|x| x.is_finite()),
            "non-finite DSpark base scores"
        );
        let mut timing = Vec::new();
        let mut after = Vec::new();
        let mut cache_seconds = Vec::new();
        let mut repeat_exact = true;
        let positions = reqs.iter().map(|r| r.position).collect::<Vec<_>>();
        let anchors = reqs.iter().map(|r| r.anchor).collect::<Vec<_>>();
        let mut prepared = draft.prepare(&g, &mut reuse, &positions, ctx.as_ref())?;
        let prepared_exact = prepared.propose_observed(
            &g,
            &input,
            &output,
            &anchors,
            |_, _| Ok(()),
            |layer, p| {
                if layer.is_none() {
                    ensure!(g.download(p)? == scores, "DSpark cached scores differ");
                }
                Ok(())
            },
        )? == tokens;
        for _ in 0..6 {
            let clock = Instant::now();
            let before = draft.propose(&g, &mut ws, &input, &output, &reqs, ctx.as_ref())?;
            timing.push(clock.elapsed().as_secs_f64());
            let clock = Instant::now();
            let warm = prepared.propose(&g, &input, &output, &anchors)?;
            cache_seconds.push(clock.elapsed().as_secs_f64());
            let clock = Instant::now();
            let repeat = draft.propose(&g, &mut ws, &input, &output, &reqs, ctx.as_ref())?;
            after.push(clock.elapsed().as_secs_f64());
            repeat_exact &= tokens == before && tokens == repeat && tokens == warm;
        }
        // Test a new query block on the same context after several temporary
        // rows have been overwritten by the preceding proposal calls.
        let alternate = reqs
            .iter()
            .map(|r| DraftRequest {
                anchor: (r.anchor + 1) % d.vocab as u32,
                position: r.position,
            })
            .collect::<Vec<_>>();
        let alt_anchors = alternate.iter().map(|r| r.anchor).collect::<Vec<_>>();
        let independent_anchor = prepared.propose(&g, &input, &output, &alt_anchors)?
            == draft.propose(&g, &mut ws, &input, &output, &alternate, ctx.as_ref())?;
        cases.push(json!({
            "requests": reqs.iter().map(|r| [r.position as u32,r.anchor]).collect::<Vec<_>>(),
            "proposals": tokens, "samples_s":timing, "fresh_after_s":after,
            "cached_samples_s":cache_seconds,
            "repeat_exact":repeat_exact, "prepared_exact":prepared_exact,
            "independent_anchor":independent_anchor,
            "observed":hidden, "base_scores":scores, "expert_results":experts,
        }));
    }
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({"layout":d,"load_s":load_s,"cases":cases}),
    )?;
    Ok(())
}
