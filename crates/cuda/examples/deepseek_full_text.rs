//! Run all target layers on one device by loading one stage at a time.
use ampweave_core::{
    deepseek::{
        AttentionLayout, CacheBatch, CachePool, CacheSequence, DraftLayout, EngramHash,
        EngramTable, ExpertLayout, ResidualLayout, Rotary, WindowSequence, WindowShape,
    },
    glm5::placement::Budget,
    model::WeightArchive,
};
use ampweave_cuda::native::{
    Gpu,
    deepseek::{DraftFeatures, Engram, EngramBatch, Input, Output, Stage, StageLink, draft::Draft},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::json;
use std::{
    env,
    fs::OpenOptions,
    io::{self, Write},
    path::Path,
    time::Instant,
};

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    let dspark = args.get(3).is_some_and(|arg| arg == "--dspark");
    ensure!(
        args.len() == 3 || args.len() == 4 && dspark,
        "expected MODEL ENGRAM PROGRESS [--dspark]"
    );
    let (model, table_dir) = (Path::new(&args[0]), Path::new(&args[1]));
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        device.starts_with("GPU-") && !device.contains(','),
        "expected one managed GPU"
    );
    let mut gpu = Gpu::open_ampweave(&device)?;
    gpu.full_precision_reduction(true)?;
    gpu.set_stable_fp16_matmul(true);
    let g = &gpu;
    let mut progress = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[2])?;

    let weights = WeightArchive::open(model)?;
    let attention = AttentionLayout::open(model)?;
    let experts = ExpertLayout::open(model)?;
    let rotary = Rotary::open(model)?;
    let residual = ResidualLayout::open(model)?;
    let hash = EngramHash::open(model)?;
    let tables = EngramTable::open(model, table_dir)?;
    let sequences = [
        (0..35).map(|i| 200 + 157 * i).collect::<Vec<u32>>(),
        (0..19).map(|i| 331 + 163 * i).collect::<Vec<u32>>(),
    ];
    let tokens = sequences.concat();
    let rows = tokens.len();
    let d = dspark
        .then(|| DraftLayout::inspect(model, &weights))
        .transpose()?;
    let selected = (0..rows as u32).collect::<Vec<_>>();
    let capture_after = d.as_ref().map_or_else(Vec::new, DraftLayout::capture_after);
    let mut captures = d
        .as_ref()
        .map(|_| -> Result<_> {
            let open = || DraftFeatures::new(g, residual, &capture_after, &selected, rows);
            Ok([open()?, open()?])
        })
        .transpose()?;
    let mut cpu_features = Vec::new();
    let marked = sequences
        .iter()
        .map(|s| s.iter().copied().map(Some).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let shape = WindowShape::new(attention.window, 2, rows, attention.context.min(4096))?;
    let pool = CachePool::new(4 * 32, 32)?;
    let requests = [
        CacheSequence {
            pages: &[2, 0],
            window: WindowSequence {
                slot: 0,
                start: 0,
                rows: sequences[0].len(),
            },
        },
        CacheSequence {
            pages: &[1],
            window: WindowSequence {
                slot: 1,
                start: 0,
                rows: sequences[1].len(),
            },
        },
    ];
    let cache = CacheBatch::new(shape, pool, &requests)?;
    let capacity = (g.memory()?.0 as u64).min(46000 << 20);
    let budgets = [Budget {
        available: capacity,
        fixed: 1024 << 20,
    }; 5];
    let plan = attention.place(&weights, pool, shape, 32, &budgets)?;
    let ranges = plan
        .iter()
        .map(|rank| rank.stage.layers.clone())
        .collect::<Vec<_>>();
    let mut links = [
        StageLink::new(&cache, &attention, &ranges)?,
        StageLink::new(&cache, &attention, &ranges)?,
    ];
    let mut batches = {
        let input = Input::load(g, &weights, residual)?;
        [input.forward(g, &tokens)?, input.forward(g, &tokens)?]
    };
    g.synchronize()?;

    for (rank, range) in ranges.iter().enumerate() {
        writeln!(
            progress,
            "{}",
            json!({"rank":rank, "range":range, "phase":"load"})
        )?;
        let before = g.memory()?.0;
        let load = Instant::now();
        {
            let stage = Stage::load(
                g,
                &weights,
                &attention,
                experts,
                residual,
                &rotary,
                range.clone(),
            )?;
            let mut work = stage.workspace(g, rows)?;
            let mut engrams = tables
                .iter()
                .filter(|t| range.contains(&t.geometry.layer))
                .map(|table| {
                    let op = Engram::load(g, model, &weights, table.geometry.layer)?;
                    let scratch = op.scratch(g, rows)?;
                    Ok((table, op, scratch))
                })
                .collect::<Result<Vec<_>>>()?;
            g.synchronize()?;
            let load_s = load.elapsed().as_secs_f64();
            let run = Instant::now();
            for (arm, (link, batch)) in links.iter_mut().zip(&mut batches).enumerate() {
                let mut state = stage.state(g, pool, &rotary, shape, 32)?;
                link.advance_observed(
                    &stage,
                    g,
                    &mut work,
                    &mut state,
                    batch,
                    None,
                    |layer, state| {
                        if let Some((table, op, scratch)) = engrams
                            .iter_mut()
                            .find(|(t, _, _)| t.geometry.layer == layer)
                        {
                            let lookup = marked
                                .iter()
                                .map(|chunk| EngramBatch {
                                    table,
                                    hash: &hash,
                                    preceding: &[],
                                    tokens: chunk,
                                    active: None,
                                })
                                .collect::<Vec<_>>();
                            op.apply_batch(g, scratch, &lookup, state.stream_values_mut())?;
                        }
                        Ok(())
                    },
                    |layer, block| {
                        if let Some(capture) = &mut captures {
                            capture[arm].observe(g, layer, block)?;
                            if arm == 0 && capture_after.contains(&layer) {
                                let data = g.download(block.parts().0)?;
                                let h = residual.hidden();
                                let count = residual.streams();
                                let mut means = Vec::with_capacity(rows * h);
                                for row in data[..rows * h * count].chunks_exact(h * count) {
                                    for col in 0..h {
                                        let total = row
                                            .chunks_exact(h)
                                            .map(|s| bf16::from_bits(s[col]).to_f64())
                                            .sum::<f64>();
                                        means.push(bf16::from_f64(total / count as f64).to_bits());
                                    }
                                }
                                cpu_features.push(means);
                            }
                        }
                        Ok(())
                    },
                )?;
                g.synchronize()?;
            }
            writeln!(
                progress,
                "{}",
                json!({
                    "rank":rank, "phase":"done", "load_s":load_s, "forward_s":run.elapsed().as_secs_f64(),
                    "allocated_bytes":before.saturating_sub(g.memory()?.0),
                })
            )?;
        }
        g.synchronize()?;
    }
    for link in links {
        link.finish()?;
    }
    let output = Output::load(g, &weights, residual)?;
    let score_rows = [(sequences[0].len() - 1) as i32, (rows - 1) as i32];
    let first = output.score(g, &batches[0], &score_rows)?;
    let second = output.score(g, &batches[1], &score_rows)?;
    let finite = first.iter().flatten().all(|v| v.is_finite());
    let exact = first == second;
    let scores = first
        .iter()
        .map(|v| {
            let mut top = v.iter().copied().collect::<Vec<_>>();
            top.sort_unstable_by(|a, b| b.total_cmp(a));
            let (best, next, tail) = (
                *top.first().context("no scores")?,
                top[1],
                *top.last().unwrap(),
            );
            Ok(json!({"count":top.len(), "top_margin":best-next, "score_range":best-tail}))
        })
        .collect::<Result<Vec<_>>>()?;
    let independent = first[0] != first[1];
    let draft_report = if let Some([a, b]) = captures {
        writeln!(progress, "{}", json!({"phase":"draft_load"}))?;
        let data = a.finish()?;
        let observed = g.download(&data)?;
        let repeat = g.download(&b.finish()?)?;
        let d = d.context("missing DSpark metadata")?;
        ensure!(
            cpu_features.len() == d.target_layers.len(),
            "missing DeepSeek reference tap"
        );
        let expected = (0..rows)
            .flat_map(|row| {
                cpu_features.iter().flat_map(move |plane| {
                    plane[row * d.hidden..(row + 1) * d.hidden].iter().copied()
                })
            })
            .collect::<Vec<_>>();
        let mismatch = observed
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a != b)
            .count();
        let anchors = first
            .iter()
            .map(|scores| -> Result<u32> {
                let (id, _) = scores
                    .iter()
                    .enumerate()
                    .max_by(|(i, a), (j, b)| a.total_cmp(b).then_with(|| j.cmp(i)))
                    .context("missing target score for an anchor")?;
                Ok(id.try_into()?)
            })
            .collect::<Result<Vec<_>>>()?;
        let positions = sequences.iter().map(Vec::len).collect::<Vec<_>>();
        let start = Instant::now();
        let draft = Draft::load(g, model, &weights)?;
        let embed = Input::load(g, &weights, residual)?;
        let mut work = draft.workspace(g, 2)?;
        g.synchronize()?;
        let load_s = start.elapsed().as_secs_f64();
        let mut prep = draft.prepare(g, &mut work, &positions, Some(&data))?;
        let a = prep.propose(g, &embed, &output, &anchors)?;
        let b = prep.propose(g, &embed, &output, &anchors)?;
        let valid = a.len() == 2
            && a.iter()
                .all(|v| v.len() == d.depth && v.iter().all(|&id| (id as usize) < d.vocab));
        let different = a.first().zip(a.get(1)).is_some_and(|(a, b)| a != b);
        let passed = observed.len() == expected.len()
            && mismatch == 0
            && observed == repeat
            && a == b
            && valid
            && different;
        Some(json!({
            "passed":passed, "target_input_layers":d.target_layers,
            "captured_after_layers":capture_after, "context_rows":positions,
            "captured_values":observed.len(), "cpu_mean_mismatches":mismatch,
            "target_feature_repeat_exact":observed==repeat, "proposal_repeat_exact":a==b,
            "drafts_differ":different, "proposal_depth":d.depth, "load_s":load_s,
        }))
    } else {
        None
    };
    let passed =
        finite && exact && independent && draft_report.as_ref().is_none_or(|d| d["passed"] == true);
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({
            "passed":passed, "physical_gpus":1, "logical_stages":plan.len(), "layers":attention.layers.len(),
            "score_rows":scores, "finite":finite, "repeat_exact":exact, "request_scores_differ":independent,
            "engram_layers":tables.len(), "input_rows":rows,
            "draft":draft_report,
        }),
    )?;
    ensure!(passed, "DeepSeek full text score validation failed");
    Ok(())
}
