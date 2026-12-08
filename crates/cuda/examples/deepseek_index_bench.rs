//! Time the CUDA index selection at the requested compressed context.
use ampweave_core::{
    deepseek::{AttentionLayout, Compression, Fp8IndexPages, IndexPlan, IndexSequence, Rotary},
    model::WeightArchive,
    sha256,
};
use ampweave_cuda::native::{
    Gpu,
    deepseek::{CacheWrite, Candidates, IndexBatch, IndexOps, PackedIndexLayer},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::json;
use std::{io, path::PathBuf};

fn median(a: &[f64]) -> f64 {
    let mut a = a.to_vec();
    a.sort_by(f64::total_cmp);
    (a[(a.len() - 1) / 2] + a[a.len() / 2]) * 0.5
}

fn run_samples(gpu: &Gpu, run: impl Fn() -> Result<()>) -> Result<serde_json::Value> {
    for _ in 0..2 {
        run()?;
    }
    gpu.synchronize()?;
    let samples = (0..8)
        .map(|_| gpu.elapsed_ms(&run))
        .collect::<Result<Vec<_>>>()?;
    let mid = median(&samples);
    let absolute = samples.iter().map(|&t| (mid - t).abs()).collect::<Vec<_>>();
    Ok(json!({"median_ms": mid, "mad_ms": median(&absolute), "samples": samples}))
}

fn samples(n: usize, seed: usize) -> Vec<u16> {
    (0..n)
        .map(|k| {
            // Inputs are synthetic but include distinct positions and channel rows.
            let c = (k.wrapping_mul(1103515245).wrapping_add(seed) ^ (k >> 7).wrapping_mul(12345))
                % 443;
            bf16::from_f32((c as f32 - 221.) / 128.).to_bits()
        })
        .collect()
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let root = PathBuf::from(args.next().context("missing DeepSeek model directory")?);
    let context: usize = args
        .next()
        .context("missing context")?
        .to_str()
        .context("invalid context")?
        .parse()?;
    let rotary = Rotary::open(&root)?;
    let config = AttentionLayout::open(&root)?;
    let publisher = config
        .candidates
        .context("missing DeepSeek candidate source")?;
    let g = Gpu::open_ampweave(&std::env::var("CUDA_VISIBLE_DEVICES")?)?;
    g.full_precision_reduction(true)?;
    ensure!(
        context >= 512 && context <= rotary.context(),
        "invalid benchmark context"
    );
    let page = 64;
    let geometry = Fp8IndexPages::new(context.div_ceil(page), page)?;
    let archive = WeightArchive::open(&root)?;
    let layer = PackedIndexLayer::load(&g, &archive, &config, publisher.source)?;
    let mut cache = layer.cache(&g, geometry)?;
    let ops = IndexOps::new(&g, &rotary)?;
    let pages: Vec<u32> = (0..geometry.page_count().try_into()?).rev().collect();
    for begin in (0..context).step_by(4096) {
        let end = (begin + 4096).min(context);
        let writes = (begin..end)
            .map(|position| {
                let slot = pages[position / page] as usize * page + position % page;
                Some(CacheWrite { slot, position })
            })
            .collect::<Vec<_>>();
        let keys = g.upload(&samples(writes.len() * 128, begin + 91))?;
        ops.insert(&g, &mut cache, &keys, &writes)?;
    }
    g.synchronize()?;
    let mut results = Vec::new();
    for rows in [1usize, 4] {
        let positions = (0..rows).map(|r| context - 1 - r * 129).collect::<Vec<_>>();
        let requests = positions
            .iter()
            .map(|p| IndexSequence {
                pages: &pages,
                positions: std::slice::from_ref(p),
            })
            .collect::<Vec<_>>();
        let plan = IndexPlan::new(geometry, Compression::PerToken, rotary.context(), &requests)?;
        let batch = IndexBatch::upload(&g, &plan)?;
        let q = g.upload(&samples(rows * 128 * config.index_heads, 53))?;
        let weights = g.upload(
            &(0..rows * config.index_heads)
                .map(|n| ((n * 37 % 89) as f32 - 4.) / 128.)
                .collect::<Vec<_>>(),
        )?;
        let q = ops.prepare(&g, &batch, &q, &weights, config.index_heads)?;
        let publish = || {
            ops.select(
                &g,
                &cache,
                &q,
                config.index_top,
                Candidates::Publish(publisher),
                false,
            )
        };
        let p = publish()?;
        let shortlist = p.candidates().context("missing published blocks")?;
        let later = || {
            ops.select(
                &g,
                &cache,
                &q,
                config.index_top,
                Candidates::Refine(shortlist),
                false,
            )
        };
        let block_values = g.download(shortlist.indices())?;
        for (n, line) in positions
            .iter()
            .zip(block_values.chunks_exact(publisher.top))
        {
            ensure!(
                line[0] == (*n / publisher.size) as i32,
                "latest block missing at full context"
            );
        }
        let slots = g.download(later()?.slots())?;
        ensure!(
            slots == g.download(later()?.slots())?,
            "full-context selection is not repeatable"
        );
        let evidence = slots
            .iter()
            .chain(&block_values)
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        results.push(json!({
            "rows": rows, "context": context, "cache_bytes": geometry.bytes(),
            "publish": run_samples(&g, || publish().map(drop))?,
            "refine": run_samples(&g, || later().map(drop))?,
            "selection_sha256": sha256(&evidence),
        }));
    }
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({"passed":true, "cases":results}),
    )?;
    Ok(())
}
