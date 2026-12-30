use super::*;
use crate::native::deepseek::{Candidates, IndexBatch, IndexCache, IndexQueries, IndexRanker};
use ampweave_core::deepseek::{
    Compression, Fp8IndexPages, IndexPlan, IndexSequence, WindowSequence,
};
use half::bf16;
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, path::Path};

fn words(g: &Gpu, count: usize, seed: usize) -> Result<CudaSlice<u16>> {
    let values = (0..count)
        .map(|i| bf16::from_f32((((i * 27 + seed * 11) % 113) as f32 - 56.) / 64.).to_bits())
        .collect::<Vec<_>>();
    g.upload(&values)
}

// A verifier must match independent target steps. A padded batched GEMM
// can round differently, even with exactly the same visible cache rows.
fn target_steps(
    g: &Gpu,
    staged: &StagedWindow<'_, '_>,
    query: &CudaSlice<u16>,
    sparse: Option<(&LatentPages, &SlotSelection<'_>)>,
    sinks: &CudaSlice<f32>,
    scale: f32,
) -> Result<Vec<u16>> {
    let slots = sparse.map(|(_, s)| g.download(s.slots())).transpose()?;
    let queries = g.download(query)?;
    let mut output = Vec::with_capacity(query.len());
    for (row, q) in queries
        .chunks_exact(sinks.len() * Fp8MlaPages::HEAD)
        .enumerate()
    {
        let mut indices = staged
            .plan
            .visible(row)
            .context("missing target row")?
            .map(|slot| slot as i32)
            .collect::<Vec<_>>();
        if let (Some((_, selection)), Some(slots)) = (sparse, &slots) {
            let top = selection.top();
            for &slot in &slots[row * top..(row + 1) * top] {
                indices.push(if slot < 0 { i32::MIN } else { -1 - slot });
            }
        }
        indices.resize(indices.len().next_multiple_of(8), i32::MIN);
        let result = staged.cache.pages.attend_encoded(
            g,
            sparse.map(|(cache, _)| cache),
            &g.upload(q)?,
            &g.upload(&indices)?,
            indices.len(),
            sinks,
            scale,
            None,
        )?;
        output.extend(g.download(&result)?);
    }
    Ok(output)
}

fn compare_window(g: &Gpu, rope: &Rotary, width: usize, defer: bool) -> Result<Value> {
    const HEAD: usize = Fp8MlaPages::HEAD;
    const HEADS: usize = 4;
    let geometry = WindowShape::new(width, 3, 512, 524_288)?;
    let mode = Compression::GatedPair;
    let layout = Fp8IndexPages::new(8, 32)?;
    let physical = (0..layout.page_count() as u32).rev().collect::<Vec<_>>();
    let index = IndexCache::mirror(g, layout, mode)?;
    let ranker = IndexRanker::new(g)?;
    let mut compressed = LatentPages::new(g, Fp8MlaPages::new(8, 32)?, rope, true)?;
    let writes = (0..layout.slots())
        .map(|slot| {
            Some(CacheWrite {
                slot,
                position: slot * 2,
            })
        })
        .collect::<Vec<_>>();
    compressed.insert(g, &words(g, writes.len() * HEAD, 7)?, &writes)?;
    let mut original = [
        WindowCache::new(g, geometry, 32, rope, false)?,
        WindowCache::new(g, geometry, 32, rope, true)?,
    ];
    let mut prepared = [
        WindowCache::new(g, geometry, 32, rope, false)?,
        WindowCache::new(g, geometry, 32, rope, true)?,
    ];
    let sinks = g.upload(&[-1., 0., 0.5, 1.])?;
    let seq = |slot, start, rows| WindowSequence { slot, start, rows };
    let initial = if width == 128 { 257 } else { 3 };
    let keep = initial - 1;
    let steps = [
        (vec![seq(1, 0, initial)], vec![keep]),
        (
            vec![seq(0, keep, 3), seq(2, 0, 2), seq(1, keep, 5)],
            vec![1, 0, 4],
        ),
        (vec![seq(2, 0, 3), seq(0, keep + 1, 2)], vec![0, 0]),
        (
            vec![seq(1, keep + 4, 2), seq(2, 0, 1), seq(0, keep + 1, 1)],
            vec![2, 1, 1],
        ),
    ];
    let (mut masks, mut outputs, mut cache_bytes) = (0, 0, 0);
    for (step, (sequences, accepted)) in steps.iter().enumerate() {
        if step == 1 {
            for cache in original.iter_mut().chain(&mut prepared) {
                cache.fork(g, 1, 0)?;
            }
        }
        let plan = WindowPlan::new(geometry, sequences)?;
        let zeros = vec![0; accepted.len()];
        let initial_commit = if defer { &zeros } else { accepted };
        let batch = PreparedWindow::upload(g, &plan, initial_commit)?;
        let n = plan.positions().len();
        let mask = g.download(&batch.indices)?;
        for (row, indices) in mask.chunks_exact(batch.stride).enumerate() {
            let expected = plan
                .visible(row)
                .context("missing window row")?
                .map(|p| p as i32);
            ensure!(
                expected
                    .chain(std::iter::repeat(i32::MIN))
                    .take(batch.stride)
                    .eq(indices.iter().copied()),
                "rolling-window selection changed"
            );
        }
        ensure!(g.download(batch.positions())? == plan.positions());
        masks += mask.len();

        let positions = sequences
            .iter()
            .map(|s| (s.start..s.start + s.rows).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let requests = positions
            .iter()
            .map(|p| IndexSequence {
                pages: &physical,
                positions: p,
            })
            .collect::<Vec<_>>();
        let packed = IndexPlan::new(layout, mode, geometry.context(), &requests)?;
        let uploaded = IndexBatch::upload(g, &packed)?;
        let index_words = words(g, n * 16 * Fp8IndexPages::HEAD, step)?;
        let queries =
            IndexQueries::from_device(&uploaded, 1, index_words, g.upload(&vec![1.; n])?)?;
        let selected = ranker.select(g, &index, &queries, 11, Candidates::None, false)?;
        for (layer, (before, after)) in original.iter_mut().zip(&mut prepared).enumerate() {
            let keys = words(g, n * HEAD, step * 3 + layer)?;
            let query = words(g, n * HEADS * HEAD, step * 5 + layer + 1)?;
            let sparse = (layer == 1).then_some((&compressed, &*selected));
            let old = before.stage(g, &plan, &keys)?;
            let new = after.stage_prepared(g, &batch, &keys)?;
            let scale = (HEAD as f32).sqrt().recip();
            let a = if initial_commit.iter().all(|&n| n == 0) {
                target_steps(g, &old, &query, sparse, &sinks, scale)?
            } else {
                g.download(&old.attend(g, &query, sparse, &sinks, scale)?)?
            };
            let b = new.attend(g, &query, sparse, &sinks, scale)?;
            ensure!(a == g.download(&b)?, "rolling-window attention changed");
            outputs += a.len();
            old.commit(g, accepted)?;
            new.commit(g, initial_commit)?;
            if defer {
                ensure!(
                    sequences
                        .iter()
                        .all(|s| after.position(s.slot) == Some(s.start))
                );
                let pairs = plan
                    .commit(accepted)?
                    .into_iter()
                    .flat_map(|(src, dst)| [src as i32, dst as i32])
                    .collect::<Vec<_>>();
                let copies = (!pairs.is_empty()).then(|| g.upload(&pairs)).transpose()?;
                after.commit_verified(g, &plan, accepted, copies.as_ref())?;
            }
            for (request, keep) in sequences.iter().zip(accepted) {
                ensure!(after.position(request.slot) == Some(request.start + keep));
            }
            ensure!(
                g.download(before.pages.bytes())? == g.download(after.pages.bytes())?,
                "rolling-window payload or commit changed"
            );
            cache_bytes += after.pages.bytes().len();
        }
    }
    Ok(
        json!({"width":width,"deferred":defer,"steps":steps.len(),"mask_words":masks,"attention_words":outputs,"cache_bytes":cache_bytes}),
    )
}

#[test]
#[ignore = "requires an admitted CUDA GPU and DeepSeek rotary metadata"]
fn shared_window_batch_keeps_attention_ring_and_commits_exact() -> Result<()> {
    let mut site = "open_device";
    let result = (|| -> Result<_> {
        let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
        ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
        let g = Gpu::open_ampweave(&uuid)?;
        site = "read_rotary";
        let root = std::env::var_os("AMPWEAVE_WINDOW_MODEL").context("model")?;
        let rotary = Rotary::open(Path::new(&root))?;
        site = "window_parity";
        let mut cases = Vec::new();
        for width in [13, 128] {
            for defer in [false, true] {
                cases.push(compare_window(&g, &rotary, width, defer)?);
            }
        }
        Ok(json!({"passed":true,"cases":cases}))
    })().unwrap_or_else(|error| json!({
        "passed":false,"failure_site":site,
        "native_status":error.chain().find_map(|cause| cause.to_string().rsplit_once(" returned native status ")?.1.parse::<i32>().ok()),
        "driver_status": error.downcast_ref::<cudarc::driver::DriverError>().map(|e| e.0 as u32),
    }));
    let path = std::env::var_os("AMPWEAVE_WINDOW_REPORT").context("report")?;
    let mut report = OpenOptions::new().create_new(true).write(true).open(path)?;
    serde_json::to_writer_pretty(&mut report, &result)?;
    writeln!(report)?;
    ensure!(
        result["passed"] == true,
        "shared window batch parity failed"
    );
    Ok(())
}
