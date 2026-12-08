use ampweave_core::{
    deepseek::{
        AttentionLayout, CandidateBlocks, Compression, Fp8IndexPages, Fp8MlaPages, IndexPlan,
        IndexSequence, Rotary,
    },
    model::WeightArchive,
    sha256,
};
use ampweave_cuda::native::{
    Gpu,
    deepseek::{
        CacheWrite, Candidates, IndexBatch, IndexCache, IndexOps, IndexResult, LatentPages,
        SparseKey,
    },
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::{Value, json};
use std::{
    io,
    path::{Path, PathBuf},
    time::Instant,
};

fn sample(count: usize, seed: usize) -> Vec<u16> {
    (0..count)
        .map(|i| {
            let a = (i * 109 + (i / 128) * 271 + ((i / 128) >> 5) * 91 + seed * (i / 17 + 1)) % 233;
            bf16::from_f32((a as f32 - 116.) / 64.).to_bits()
        })
        .collect()
}

fn packed_result(g: &Gpu, result: &IndexResult<'_>) -> Result<Value> {
    Ok(json!({
        "logical": g.download(result.logical())?, "slots": g.download(result.slots())?,
        "scores": result.scores().map(|v| g.download(v)).transpose()?,
        "blocks": result.candidates().map(|v| g.download(v.indices())).transpose()?,
    }))
}

fn compare_attention(
    g: &Gpu,
    rotary: &Rotary,
    layout: Fp8IndexPages,
    last: &IndexResult<'_>,
    writes: &[Option<CacheWrite>],
) -> Result<bool> {
    let pg = Fp8MlaPages::new(layout.page_count(), layout.rows_per_page())?;
    let mut compressed = LatentPages::new(g, pg, rotary, true)?;
    let mut window = LatentPages::new(g, Fp8MlaPages::new(1, 8)?, rotary, true)?;
    const DIM: usize = Fp8MlaPages::HEAD;
    compressed.insert(g, &g.upload(&sample(writes.len() * DIM, 29))?, writes)?;
    let prefix = (0..8)
        .map(|slot| {
            Some(CacheWrite {
                slot,
                position: slot,
            })
        })
        .collect::<Vec<_>>();
    window.insert(g, &g.upload(&sample(prefix.len() * DIM, 33))?, &prefix)?;
    let q = g.upload(&sample(last.rows() * 8 * DIM, 17))?;
    let sinks = g.upload(&[0., -9., 0.1, 0.08, 3., -4., 2.0, -0.8])?;
    let window_rows = vec![&[0usize, 6, 7][..]; last.rows()];
    let scale = (DIM as f32).sqrt().recip();
    let device = window.attend_indexed(g, &compressed, &q, &window_rows, last, &sinks, scale)?;
    let host = g
        .download(last.slots())?
        .chunks_exact(last.top())
        .map(|s| {
            [0, 6, 7]
                .into_iter()
                .map(SparseKey::Window)
                .chain(
                    s.iter()
                        .filter(|&&x| x >= 0)
                        .map(|&x| SparseKey::Compressed(x as usize)),
                )
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let lists = host.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let oracle = window.attend(g, Some(&compressed), &q, &lists, &sinks, scale)?;
    Ok(g.download(&device)? == g.download(&oracle)?)
}

fn run(
    g: &Gpu,
    model: &Path,
    layout: &AttentionLayout,
    rotary: &Rotary,
    ratio: usize,
    blocks: CandidateBlocks,
    weights: &WeightArchive,
) -> Result<Value> {
    let width: usize = if ratio == 2 { 1027 } else { 17921 };
    let page = 32;
    let regular = width.div_ceil(page);
    let geometry = Fp8IndexPages::new(regular + 1, page)?;
    let owner = if ratio == 2 { 2 } else { blocks.source };
    let mode = if ratio == 2 {
        Compression::GatedPair
    } else {
        Compression::PerToken
    };
    let index = IndexOps::new(g, rotary)?;
    let gamma = weights.read_u16(&format!("layers.{owner}.attn.indexer.k_norm.weight"))?;
    let mut cache = IndexCache::new(g, geometry, mode, &gamma, layout.epsilon)?;
    let mut table = (0..regular as u32).rev().collect::<Vec<_>>();
    let shared = table.clone();
    *table.last_mut().context("no fork page")? = regular as u32;
    let a_positions = [
        0,
        ratio - 1,
        ratio * 32 - 2,
        ratio * 32 - 1,
        ratio * 32,
        ratio * 512 - 1,
        ratio * 513 - 1,
        ratio * width - 1,
    ];
    let b_positions = [ratio * (width - 101) - 1, ratio * width - 1];
    let plan = IndexPlan::new(
        geometry,
        mode,
        rotary.context(),
        &[
            IndexSequence {
                pages: &shared,
                positions: &a_positions,
            },
            IndexSequence {
                pages: &table,
                positions: &b_positions,
            },
        ],
    )?;
    let batch = IndexBatch::upload(g, &plan)?;
    let writes = (0..geometry.slots())
        .map(|slot| {
            let p = slot / page;
            let logical = if p == regular {
                regular - 1
            } else {
                regular - 1 - p
            };
            Some(CacheWrite {
                slot,
                position: (logical * page + slot % page) * ratio,
            })
        })
        .collect::<Vec<_>>();
    let k = g.upload(&sample(geometry.slots() * Fp8IndexPages::HEAD, 9))?;
    index.insert(g, &mut cache, &k, &writes)?;
    let cache_bytes = g.download(cache.bytes())?;
    let cache_hash = sha256(&cache_bytes);
    // Rejected and disabled writes must leave every cached value unmodified.
    let x = g.upload(&sample(2 * Fp8IndexPages::HEAD, 49))?;
    ensure!(
        index
            .insert(g, &mut cache, &x, &[writes[0], writes[0]])
            .is_err(),
        "accepted duplicate index writes"
    );
    index.insert(g, &mut cache, &x, &[None, None])?;
    ensure!(
        g.download(cache.bytes())? == cache_bytes,
        "skipped index writes changed the cache"
    );
    let rows = plan.rows().len();
    let heads = layout.index_heads;
    let qx = |seed| g.upload(&sample(rows * heads * Fp8IndexPages::HEAD, seed));
    let weight = g.upload(
        &(0..rows * heads)
            .map(|x| ((x * 83 + 193) as f32 % 127. - 63.) / 64.)
            .collect::<Vec<_>>(),
    )?;
    let q = index.prepare(g, &batch, &qx(35)?, &weight, heads)?;
    let q2 = index.prepare(g, &batch, &qx(57)?, &weight, heads)?;
    let selection = || {
        index.select(
            g,
            &cache,
            &q,
            layout.index_top,
            if ratio == 1 {
                Candidates::Publish(blocks)
            } else {
                Candidates::None
            },
            true,
        )
    };
    g.synchronize()?;
    let clock = Instant::now();
    let selected = selection()?;
    g.synchronize()?;
    let native_s = clock.elapsed().as_secs_f64();
    let refine = selected
        .candidates()
        .map(|c| {
            index.select(
                g,
                &cache,
                &q2,
                layout.index_top,
                Candidates::Refine(c),
                true,
            )
        })
        .transpose()?;
    let repeat_exact = g.download(selection()?.slots())? == g.download(selected.slots())?;
    let device_attention_exact = compare_attention(
        g,
        rotary,
        geometry,
        refine.as_ref().unwrap_or(&selected),
        &writes,
    )?;
    let data = |q: &ampweave_cuda::native::deepseek::IndexQueries<'_>| -> Result<Value> {
        let words = g.download(q.words())?;
        let bytes = words
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        Ok(json!({"sha256": sha256(&bytes), "weights": g.download(q.folded_weights())?}))
    };
    // This example writes intermediate indices only to the piped verifier;
    // the verifier's receipt retains aggregate numbers.
    ensure!(model.is_dir(), "missing model directory");
    Ok(json!({
        "ratio": ratio, "width": width, "page": page, "stride": geometry.page_bytes(), "heads": heads,
        "gamma_layer": owner, "top": layout.index_top, "top_blocks": blocks.top, "block": blocks.size,
        "q": data(&q)?, "q2": data(&q2)?, "cache_sha256": cache_hash,
        "selected": packed_result(g, &selected)?,
        "refined": refine.as_ref().map(|x| packed_result(g, x)).transpose()?,
        "indexed_attention_bitwise": device_attention_exact, "repeat_exact": repeat_exact,
        "native_s": native_s,
    }))
}

fn main() -> Result<()> {
    let root = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .context("missing DeepSeek model directory")?,
    );
    let g = Gpu::open_ampweave(&std::env::var("CUDA_VISIBLE_DEVICES")?)?;
    g.full_precision_reduction(true)?;
    let rotary = Rotary::open(&root)?;
    let layout = AttentionLayout::open(&root)?;
    let weights = WeightArchive::open(&root)?;
    let blocks = layout
        .candidates
        .context("checkpoint has no candidate index")?;
    let cases = [2, 1]
        .into_iter()
        .map(|ratio| run(&g, &root, &layout, &rotary, ratio, blocks, &weights))
        .collect::<Result<Vec<_>>>()?;
    serde_json::to_writer(io::stdout().lock(), &cases)?;
    Ok(())
}
