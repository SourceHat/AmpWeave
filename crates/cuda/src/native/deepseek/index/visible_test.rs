use super::*;
use ampweave_core::deepseek::IndexSequence;
use serde_json::{Value, json};
use std::{cell::Cell, fs::OpenOptions, io::Write, path::Path};

fn compare(gpu: &Gpu, ops: &IndexOps, compression: Compression, keys: usize) -> Result<Value> {
    let top = 512;
    let page = 17;
    let pages = keys.div_ceil(page).max(1);
    let layout = Fp8IndexPages::new(pages + 1, page)?;
    let first = (0..pages as u32).rev().collect::<Vec<_>>();
    let mut second = first.clone();
    second[pages - 1] = pages as u32;
    let last = (keys * compression.stride()).saturating_sub(1);
    let positions = |step| {
        [
            0,
            last.saturating_sub(step * 3),
            last.saturating_sub(step * 2),
            last.saturating_sub(step),
            last.saturating_sub(1),
            last,
        ]
    };
    let host = IndexPlan::new(
        layout,
        compression,
        last + 1,
        &[
            IndexSequence {
                pages: &first,
                positions: &positions(7),
            },
            IndexSequence {
                pages: &second,
                positions: &positions(11),
            },
        ],
    )?;
    let count = host.rows().len();
    let batch = IndexBatch::upload(gpu, &host)?;
    let cache = IndexCache::mirror(gpu, layout, compression)?;
    let query =
        || IndexQueries::from_device(&batch, 1, gpu.zeros(count * 16 * HEAD)?, gpu.zeros(count)?);
    let ranked_query = query()?;
    let mut checked = (0, 0, 0);
    let mut refusal_calls = 0;
    for publication in [None, Some((2, 8)), Some((2048, 8))] {
        let mode = publication.map_or(Candidates::None, |(top, size)| {
            Candidates::Publish(CandidateBlocks {
                source: 20,
                top,
                size,
            })
        });
        let fast = ops.select_slots(gpu, &cache, &batch, top, mode, || {
            anyhow::bail!("visible keys unexpectedly needed query projections")
        })?;
        // Actual scoring with zero queries resolves all ties the same way as
        // the previous short path that filled the rank plane with zero scores.
        let full = ops.select(gpu, &cache, &ranked_query, top, mode, true)?;
        ensure!(gpu.download(fast.slots())? == gpu.download(full.slots())?);
        checked.0 += fast.slots().len();
        let logical = IndexRanker::try_visible(gpu, &cache, &batch, top, mode, Output::Logical)?
            .context("no direct logical selection")?
            .logical
            .context("missing logical selection")?;
        ensure!(gpu.download(&logical)? == gpu.download(full.logical())?);
        checked.1 += logical.len();
        if let Some(blocks) = fast.candidates() {
            let expected = full.candidates().context("missing reference publication")?;
            ensure!(gpu.download(blocks.indices())? == gpu.download(expected.indices())?);
            checked.2 += blocks.indices().len();
            let called = Cell::new(false);
            let refine =
                ops.select_slots(gpu, &cache, &batch, top, Candidates::Refine(blocks), || {
                    called.set(true);
                    query()
                })?;
            ensure!(called.get(), "refinement did not request query projections");
            let reference = ops.select(
                gpu,
                &cache,
                &ranked_query,
                top,
                Candidates::Refine(expected),
                true,
            )?;
            ensure!(gpu.download(refine.slots())? == gpu.download(reference.slots())?);
            refusal_calls += 1;
        }
    }
    if keys == top {
        let top = top - 1;
        let called = Cell::new(false);
        let scored = ops.select_slots(gpu, &cache, &batch, top, Candidates::None, || {
            called.set(true);
            query()
        })?;
        ensure!(
            called.get(),
            "ranking a subset did not request query projections"
        );
        let reference = ops.select(gpu, &cache, &ranked_query, top, Candidates::None, true)?;
        ensure!(gpu.download(scored.slots())? == gpu.download(reference.slots())?);
        refusal_calls += 1;
    }
    Ok(json!({
        "visible_keys":keys,"stride":compression.stride(),"rows":count,
        "physical_words":checked.0,"logical_words":checked.1,"candidate_words":checked.2,
        "ranked_fallbacks":refusal_calls,
    }))
}

#[test]
#[ignore = "requires a Meshify-admitted GPU and DeepSeek rotary metadata"]
fn visible_keys_match_ranked_reference_without_queries() -> Result<()> {
    let mut site = "open_device";
    let result = (|| -> Result<_> {
        let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
        ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
        let gpu = Gpu::open_ampweave(&uuid)?;
        site = "rotary_metadata";
        let model = std::env::var_os("AMPWEAVE_VISIBLE_MODEL").context("model")?;
        let ops = IndexOps::new(&gpu, &Rotary::open(Path::new(&model))?)?;
        site = "visible_selection";
        Ok(json!({"passed":true,"cases":[
            compare(&gpu, &ops, Compression::GatedPair, 0)?,
            compare(&gpu, &ops, Compression::PerToken, 67)?,
            compare(&gpu, &ops, Compression::GatedPair, 512)?,
        ]}))
    })().unwrap_or_else(|e| json!({
        "passed":false,"failure_site":site,
        "native_status":e.chain().find_map(|c| c.to_string().rsplit_once(" returned native status ")?.1.parse::<i32>().ok()),
        "driver_status":e.downcast_ref::<cudarc::driver::DriverError>().map(|e| e.0 as u32),
    }));
    let path = std::env::var_os("AMPWEAVE_VISIBLE_REPORT").context("report")?;
    let mut out = OpenOptions::new().create_new(true).write(true).open(path)?;
    serde_json::to_writer_pretty(&mut out, &result)?;
    writeln!(out)?;
    ensure!(
        result["passed"] == true,
        "direct visible-selection parity failed"
    );
    Ok(())
}
