use super::*;
use ampweave_core::deepseek::IndexSequence;
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, path::Path};

fn compare(
    gpu: &Gpu,
    ranker: &IndexRanker,
    width: usize,
    top: usize,
    compression: Compression,
) -> Result<Value> {
    let page = 128;
    let count = width.div_ceil(page);
    let layout = Fp8IndexPages::new(count + 1, page)?;
    let pages_a = (0..count as u32).rev().collect::<Vec<_>>();
    let mut pages_b = pages_a.clone();
    pages_b[count - 1] = count as u32;
    let pos = |n| n * compression.stride() - 1;
    let shape = IndexPlan::new(
        layout,
        compression,
        width * compression.stride(),
        &[
            IndexSequence {
                pages: &pages_a,
                positions: &[pos(width - 6), pos(width - 2), pos(width)],
            },
            IndexSequence {
                pages: &pages_b,
                positions: &[pos(width - 5), pos(width - 1), pos(width)],
            },
        ],
    )?;
    let mut cache = IndexCache::mirror(gpu, layout, compression)?;
    let mut bytes = vec![0u8; layout.bytes()];
    for (p, encoded) in bytes.chunks_exact_mut(layout.page_bytes()).enumerate() {
        let (data, scales) = encoded.split_at_mut(page * HEAD);
        for (i, v) in data.iter_mut().enumerate() {
            *v = 0x30 + ((i * 13 + p * 7 + i / HEAD) % 19) as u8;
        }
        for (i, v) in scales.chunks_exact_mut(4).take(page).enumerate() {
            let scale = (1 + (p + i) % 11) as f32 / 128.;
            v.copy_from_slice(&scale.to_le_bytes());
        }
    }
    gpu.stream.memcpy_htod(&bytes, cache.bytes_mut())?;
    let batch = IndexBatch::upload(gpu, &shape)?;
    let n = shape.rows().len();
    let words = (0..n * 16 * HEAD)
        .map(|i| bf16::from_f32(((i * 7 % 137) as f32 - 68.) / 128.).to_bits())
        .collect::<Vec<_>>();
    let weights = (0..n * 16)
        .map(|i| (1 + i % 5) as f32 / 4.)
        .collect::<Vec<_>>();
    let query = IndexQueries::from_device(&batch, 16, gpu.upload(&words)?, gpu.upload(&weights)?)?;

    let both = ranker.select(gpu, &cache, &query, top, Candidates::None, false)?;
    let slots = ranker.select_slots(gpu, &cache, &query, top, Candidates::None)?;
    let logical = ranker.select_logical(gpu, &cache, &query, top)?;
    let reference = gpu.download(both.slots())?;
    ensure!(gpu.download(slots.slots())? == reference);
    ensure!(gpu.download(&logical)? == gpu.download(both.logical())?);
    if width < top {
        ensure!(
            reference.iter().any(|&p| p == -1),
            "missing short-context padding"
        );
    }
    for direct in [false, true] {
        let copy = slots.export(gpu, direct)?;
        let mut receive = if direct {
            Receive::Device
        } else {
            Receive::Host(None)
        };
        ensure!(copy.slots.len() == n * top);
        let restored = copy.import(gpu, &batch, &mut receive)?;
        ensure!(restored.matches(compression, shape.positions()));
        ensure!(gpu.download(restored.slots())? == reference);
    }

    let mut candidate_words = 0;
    let mut refined_words = 0;
    if width == 1379 {
        let spec = CandidateBlocks {
            source: 0,
            top: 144,
            size: 8,
        };
        let both = ranker.select(gpu, &cache, &query, top, Candidates::Publish(spec), false)?;
        let slots = ranker.select_slots(gpu, &cache, &query, top, Candidates::Publish(spec))?;
        ensure!(gpu.download(both.slots())? == gpu.download(slots.slots())?);
        let a = both.candidates().context("control publication missing")?;
        let b = slots.candidates().context("physical publication missing")?;
        ensure!(gpu.download(a.indices())? == gpu.download(b.indices())?);
        let both = ranker.select(gpu, &cache, &query, top, Candidates::Refine(a), false)?;
        let slots = ranker.select_slots(gpu, &cache, &query, top, Candidates::Refine(b))?;
        ensure!(gpu.download(both.slots())? == gpu.download(slots.slots())?);
        candidate_words = a.indices().len();
        refined_words = slots.slots().len();
    }
    Ok(json!({
        "visible_keys":width, "top":top, "stride":compression.stride(), "rows":n,
        "physical_words":n*top, "logical_words":n*top, "relayed_words":2*n*top,
        "candidate_words":candidate_words, "refined_words":refined_words,
    }))
}

#[test]
#[ignore = "requires one Meshify-admitted GPU"]
fn consumer_specific_outputs_match_diagnostics() -> Result<()> {
    let path = std::env::var_os("AMPWEAVE_INDEX_OUTPUT_REPORT").context("report")?;
    let mut site = "open_device";
    let result = (|| -> Result<_> {
        let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
        ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
        let gpu = Gpu::open_ampweave(&uuid)?;
        let ranker = IndexRanker::new(&gpu)?;
        site = "compare_outputs";
        let mut cases = Vec::new();
        for (width, top, mode) in [
            (13, 64, Compression::PerToken),
            (1379, 512, Compression::PerToken),
            (262_144, 512, Compression::GatedPair),
        ] {
            cases.push(compare(&gpu, &ranker, width, top, mode)?);
        }
        Ok(json!({"passed":true,"cases":cases}))
    })().unwrap_or_else(|error| json!({
        "passed":false,"failure_site":site,
        "native_status":error.chain().find_map(|c| c.to_string().rsplit_once(" returned native status ")?.1.parse::<i32>().ok()),
        "driver_status": error.downcast_ref::<cudarc::driver::DriverError>().map(|e| e.0 as u32),
    }));
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(Path::new(&path))?;
    serde_json::to_writer_pretty(&mut file, &result)?;
    writeln!(file)?;
    ensure!(
        result["passed"] == true,
        "consumer-specific selection parity failed"
    );
    Ok(())
}
