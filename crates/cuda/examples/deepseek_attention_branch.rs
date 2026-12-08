use ampweave_core::{
    deepseek::{
        AttentionLayout, Fp8IndexPages, Fp8MlaPages, IndexPlan, IndexSequence, Rotary, WindowPlan,
        WindowSequence, WindowShape,
    },
    model::WeightArchive,
};
use ampweave_cuda::native::{
    Gpu,
    deepseek::{
        AttentionInput, Candidates, IndexBatch, IndexOps, LatentPages, PackedAttention,
        PackedCompressor, PackedIndexLayer,
    },
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use half::bf16;
use serde_json::{Value, json};
use std::{io, path::PathBuf};

fn input(
    gpu: &Gpu,
    hidden: usize,
    requests: &[WindowSequence],
    seeds: &[usize],
) -> Result<CudaSlice<u16>> {
    ensure!(requests.len() == seeds.len(), "missing fixture seed");
    let values = requests
        .iter()
        .zip(seeds)
        .flat_map(|(seq, &seed)| {
            (seq.start..seq.start + seq.rows).flat_map(move |position| {
                (0..hidden).map(move |col| {
                    let i = position * hidden + col;
                    let v = (i * 37 + position * 127 + i / 29 * seed + seed * 19) % 271;
                    bf16::from_f32((v as f32 - 135.) / 128.).to_bits()
                })
            })
        })
        .collect::<Vec<_>>();
    gpu.upload(&values)
}

fn select(gpu: &Gpu, x: &CudaSlice<u16>, dims: usize, probes: &[usize]) -> Result<Vec<u16>> {
    let values = gpu.download(x)?;
    Ok(probes
        .iter()
        .flat_map(|&r| values[r * dims..(r + 1) * dims].iter().copied())
        .collect())
}

fn trace(
    gpu: &Gpu,
    config: &AttentionLayout,
    q: &AttentionInput<'_>,
    y: &CudaSlice<u16>,
    probes: &[usize],
) -> Result<Value> {
    Ok(json!({
        "probes": probes,
        "low_rank": select(gpu, q.normalized_query(), config.query_rank, probes)?,
        "query": select(gpu, q.rotated_query(), config.query_heads * config.head_dim, probes)?,
        "key": select(gpu, q.normalized_key(), config.head_dim, probes)?,
        "output": select(gpu, y, config.hidden, probes)?,
    }))
}

fn window_case(
    gpu: &Gpu,
    a: &WeightArchive,
    cfg: &AttentionLayout,
    rope: &Rotary,
) -> Result<Value> {
    let l = PackedAttention::load(gpu, a, cfg, rope, 0)?;
    let first = cfg.window + 5;
    let shape = WindowShape::new(cfg.window, 2, first, rope.context())?;
    let mut w = l.window(gpu, shape, 32, rope)?;
    let mut scratch = PackedAttention::scratch(gpu, &[&l], first)?;
    let mut checks = Vec::new();
    for (n, (requests, seeds, accepted, probes)) in [
        (
            vec![WindowSequence {
                slot: 0,
                start: 0,
                rows: first,
            }],
            vec![11],
            vec![first],
            vec![0, cfg.window - 1, first - 1],
        ),
        (
            vec![
                WindowSequence {
                    slot: 0,
                    start: first,
                    rows: 4,
                },
                WindowSequence {
                    slot: 1,
                    start: first,
                    rows: 3,
                },
            ],
            vec![13, 17],
            vec![2, 3],
            (0..7).collect(),
        ),
        (
            vec![
                WindowSequence {
                    slot: 0,
                    start: first + 2,
                    rows: 1,
                },
                WindowSequence {
                    slot: 1,
                    start: first + 3,
                    rows: 1,
                },
            ],
            vec![19, 23],
            vec![1, 1],
            vec![0, 1],
        ),
    ]
    .into_iter()
    .enumerate()
    {
        if n == 1 {
            w.fork(gpu, 0, 1)?;
        }
        let plan = WindowPlan::new(shape, &requests)?;
        let x = input(gpu, cfg.hidden, &requests, &seeds)?;
        let q = l.project_input(gpu, &mut scratch, &plan, &x)?;
        let y = l.finish(gpu, &mut scratch, &q, &mut w, None, &accepted)?;
        checks.push(trace(gpu, cfg, &q, &y, &probes)?);
    }
    ensure!(
        w.position(0) == Some(first + 3) && w.position(1) == Some(first + 4),
        "window positions not committed"
    );
    Ok(json!({"layer":0,"checks":checks,"window_positions_exact":true}))
}

fn compressed_case(
    gpu: &Gpu,
    a: &WeightArchive,
    cfg: &AttentionLayout,
    rope: &Rotary,
    layer: usize,
) -> Result<Value> {
    let l = PackedAttention::load(gpu, a, cfg, rope, layer)?;
    let owner = l.layout().shared.context("expected compressed attention")?;
    let comp = PackedCompressor::load(gpu, a, cfg, layer)?;
    let index = PackedIndexLayer::load(gpu, a, cfg, layer)?;
    let ops = IndexOps::new(gpu, rope)?;
    let windows = WindowShape::new(cfg.window, 1, 24, rope.context())?;
    let mut window = l.window(gpu, windows, 32, rope)?;
    let mut latent_cache = LatentPages::new(gpu, Fp8MlaPages::new(2, 16)?, rope, true)?;
    let mut keys = index.cache(gpu, Fp8IndexPages::new(2, 16)?)?;
    let mut work = PackedAttention::scratch(gpu, &[&l], 24)?;
    let mut comp_work = comp.scratch(gpu, 24)?;
    let mut index_work = index.scratch(gpu, 24)?;
    let mut cursor = comp.cursor(gpu, 0)?;
    let table = [1, 0];
    let counts = if owner.compression.stride() == 2 {
        vec![1, 3, 1, 9, 4]
    } else {
        vec![3, 14, 3]
    };
    let mut checks = Vec::new();
    let mut base = 0;
    for count in counts {
        let s = [WindowSequence {
            slot: 0,
            start: base,
            rows: count,
        }];
        let plan = WindowPlan::new(windows, &s)?;
        let hidden = input(gpu, cfg.hidden, &s, &[29])?;
        let q = l.project_input(gpu, &mut work, &plan, &hidden)?;
        let current = comp.append(gpu, &mut comp_work, &mut cursor, &hidden)?;
        let physical = current
            .span
            .rows
            .clone()
            .map(|p| table[p / 16] as usize * 16 + p % 16)
            .collect::<Vec<_>>();
        current.publish(
            gpu,
            &physical,
            &mut latent_cache,
            &index,
            &mut index_work,
            &ops,
            &mut keys,
        )?;
        let positions = (base..base + count).collect::<Vec<_>>();
        let idx = IndexPlan::new(
            keys.layout(),
            owner.compression,
            rope.context(),
            &[IndexSequence {
                pages: &table,
                positions: &positions,
            }],
        )?;
        let idx = IndexBatch::upload(gpu, &idx)?;
        let iq = index.prepare(
            gpu,
            &mut index_work,
            &ops,
            &idx,
            q.normalized_query(),
            &hidden,
        )?;
        let mode = match cfg.candidates.filter(|c| c.source == layer) {
            Some(c) => Candidates::Publish(c),
            None => Candidates::None,
        };
        let picked = ops.select(gpu, &keys, &iq, cfg.index_top, mode, false)?;
        let chosen = gpu.download(picked.logical())?;
        for (&token, row) in positions.iter().zip(chosen.chunks_exact(cfg.index_top)) {
            let n = (token + 1) / owner.compression.stride();
            ensure!(
                row.iter()
                    .copied()
                    .eq((0..n as i32).chain(std::iter::repeat(-1)).take(row.len())),
                "short-context DeepSeek index choice is wrong"
            );
        }
        let y = l.finish(
            gpu,
            &mut work,
            &q,
            &mut window,
            Some((&latent_cache, &picked)),
            &[count],
        )?;
        let probes = if count <= 3 {
            (0..count).collect::<Vec<_>>()
        } else {
            vec![0, count - 1]
        };
        let mut out = trace(gpu, cfg, &q, &y, &probes)?;
        out["compressor"] = json!(current.latents().map(|x| gpu.download(x)).transpose()?);
        checks.push(out);
        base += count;
    }
    ensure!(
        window.position(0) == Some(base) && cursor.position() == base,
        "compressed state diverged"
    );
    Ok(
        json!({"layer":layer,"ratio":owner.compression.stride(),"checks":checks,
              "window_positions_exact":true,"short_index_exact":true}),
    )
}

fn main() -> Result<()> {
    let model = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .context("missing DeepSeek model path")?,
    );
    let cfg = AttentionLayout::open(&model)?;
    let a = WeightArchive::open(&model)?;
    let rope = Rotary::open(&model)?;
    let gpu = Gpu::open_ampweave(&std::env::var("CUDA_VISIBLE_DEVICES")?)?;
    gpu.full_precision_reduction(true)?;
    let mut cases = vec![window_case(&gpu, &a, &cfg, &rope)?];
    for layer in [2, 20] {
        cases.push(compressed_case(&gpu, &a, &cfg, &rope, layer)?);
    }
    serde_json::to_writer(io::stdout().lock(), &cases)?;
    Ok(())
}
