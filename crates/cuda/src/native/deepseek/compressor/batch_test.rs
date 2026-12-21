use super::*;
use ampweave_core::deepseek::{CachePool, CacheSequence, Rotary, WindowSequence, WindowShape};
use half::bf16;
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, path::Path};

fn verify(
    gpu: &Gpu,
    weights: &WeightArchive,
    model: &AttentionLayout,
    rope: &Rotary,
    layer: usize,
) -> Result<Value> {
    let comp = PackedCompressor::load(gpu, weights, model, layer)?;
    let index = PackedIndexLayer::load(gpu, weights, model, layer)?;
    let ops = IndexOps::new(gpu, rope)?;
    let mode = comp.norm.compression();
    let pool = CachePool::new(8 * 256, 256)?;
    let shape = WindowShape::new(model.window, 4, 512, 1024)?;
    let mut comp_work = comp.scratch(gpu, 512)?;
    let mut index_work = index.scratch(gpu, 512)?;
    let cursors = || {
        (0..4)
            .map(|_| comp.cursor(gpu, 0))
            .collect::<Result<Vec<_>>>()
    };
    let mut control = cursors()?;
    let mut packed = cursors()?;
    let mut old_mla = LatentPages::new(gpu, pool.latent(mode)?, rope, true)?;
    let mut new_mla = LatentPages::new(gpu, pool.latent(mode)?, rope, true)?;
    let mut old_index = index.cache(gpu, pool.index(mode)?)?;
    let mut new_index = index.cache(gpu, pool.index(mode)?)?;
    verify_partial(gpu, &comp, model, pool, shape)?;
    let pages = [[6, 1], [0, 4], [2, 7], [5, 3]];
    let batches = [
        [(1, 0, 1), (0, 0, 1), (3, 0, 1), (2, 0, 1)],
        [(2, 1, 1), (0, 1, 1), (1, 1, 1), (3, 1, 1)],
        [(0, 2, 257), (3, 2, 7), (2, 2, 128), (1, 2, 3)],
        [(1, 5, 1), (0, 259, 6), (3, 9, 3), (2, 130, 1)],
    ];
    let (mut cache_bytes, mut pending_words, mut closed_rows) = (0, 0, 0);
    let (mut old_projections, mut new_projections) = (0, 0);
    for (step, requests) in batches.iter().enumerate() {
        let sequences = requests
            .iter()
            .map(|&(slot, start, rows)| CacheSequence {
                window: WindowSequence { slot, start, rows },
                pages: &pages[slot],
            })
            .collect::<Vec<_>>();
        let cache = CacheBatch::new(shape, pool, &sequences)?;
        let rows = cache.window().positions().len();
        let data = (0..rows * model.hidden)
            .map(|i| bf16::from_f32(((i * 29 + step * 13) % 307) as f32 / 256. - 0.5).to_bits())
            .collect::<Vec<_>>();
        let hidden = gpu.upload(&data)?;
        let mut first = 0;
        let mut key_projections = 0;
        for (n, request) in sequences.iter().enumerate() {
            let end = first + request.window.rows;
            let chunk = comp.append_span(
                gpu,
                &mut comp_work,
                &mut control[request.window.slot],
                &hidden,
                first..end,
            )?;
            let slots = cache.completed_slots(n, &chunk.span)?;
            key_projections += usize::from(!slots.is_empty());
            chunk.publish(
                gpu,
                &slots,
                &mut old_mla,
                &index,
                &mut index_work,
                &ops,
                &mut old_index,
            )?;
            first = end;
        }
        let batch = CompressionBatch::new(&cache, mode)?;
        comp.forward_batch(
            gpu,
            &mut comp_work,
            &mut packed,
            &hidden,
            &batch,
            &mut new_mla,
            &index,
            &mut index_work,
            &ops,
            &mut new_index,
        )?;
        ensure!(
            gpu.download(old_mla.bytes())? == gpu.download(new_mla.bytes())?,
            "compressed latent cache changed"
        );
        ensure!(
            gpu.download(old_index.bytes())? == gpu.download(new_index.bytes())?,
            "compressed index keys changed"
        );
        for (separate, packed) in control.iter().zip(&packed) {
            ensure!(
                separate.position() == packed.position(),
                "compressor cursor changed"
            );
            if !separate.position().is_multiple_of(mode.stride()) {
                let (k1, g1) = separate.pending.as_ref().context("missing control tail")?;
                let (k2, g2) = packed.pending.as_ref().context("missing packed tail")?;
                for (a, b) in [(k1, k2), (g1, g2)] {
                    let bits = |x| -> Result<Vec<_>> {
                        Ok(gpu.download(x)?.into_iter().map(f32::to_bits).collect())
                    };
                    ensure!(bits(a)? == bits(b)?, "pending pair changed");
                    pending_words += a.len();
                }
            }
        }
        let compressor_projections = mode.stride();
        old_projections += compressor_projections * requests.len() + key_projections;
        new_projections += compressor_projections + usize::from(!batch.writes.is_empty());
        cache_bytes += old_mla.bytes().len() + old_index.bytes().len();
        closed_rows += batch.writes.len();
    }
    Ok(json!({
        "layer":layer,"compression":mode.stride(),"batches":batches.len(),
        "cache_bytes":cache_bytes,"closed_rows":closed_rows,"pending_words":pending_words,
        "separate_projections":old_projections,"packed_projections":new_projections,
    }))
}

// Compare the next compressed row after every possible DSpark rejection.
// The two requests start on different parities and use reversed slot order.
fn verify_partial(
    gpu: &Gpu,
    comp: &PackedCompressor,
    model: &AttentionLayout,
    pool: CachePool,
    shape: WindowShape,
) -> Result<()> {
    let mut work = comp.scratch(gpu, 16)?;
    let mut serial = comp.scratch(gpu, 16)?;
    let input = gpu.upload(
        &(0..14 * model.hidden)
            .map(|i| bf16::from_f32(((i * 37 + i / 13) % 293) as f32 / 256. - 0.5).to_bits())
            .collect::<Vec<_>>(),
    )?;
    let seq = [
        CacheSequence {
            window: WindowSequence {
                slot: 1,
                start: 1,
                rows: 6,
            },
            pages: &[2],
        },
        CacheSequence {
            window: WindowSequence {
                slot: 0,
                start: 0,
                rows: 6,
            },
            pages: &[5],
        },
    ];
    let cache = CacheBatch::new(shape, pool, &seq)?;
    let mut plan = CompressionBatch::new(&cache, comp.norm.compression())?;
    plan.defer = true;
    for keep in 0..=6 {
        let mut reference = [comp.cursor(gpu, 0)?, comp.cursor(gpu, 0)?];
        let mut trial = [comp.cursor(gpu, 0)?, comp.cursor(gpu, 0)?];
        for slots in [&mut reference, &mut trial] {
            comp.append_span(gpu, &mut serial, &mut slots[1], &input, 13..14)?;
        }
        let accepted = [keep, 6 - keep];
        comp.append_batch(gpu, &mut work, &mut trial, &input, &plan)?;
        ensure!(trial[0].position() == 0 && trial[1].position() == 1);
        work.commit_verified(gpu, &mut trial, cache.window().sequences(), &accepted)?;
        for (n, &used) in accepted.iter().enumerate() {
            let slot = seq[n].window.slot;
            if used != 0 {
                comp.append_span(
                    gpu,
                    &mut serial,
                    &mut reference[slot],
                    &input,
                    n * 6..n * 6 + used,
                )?;
            }
            ensure!(trial[slot].position() == reference[slot].position());
            let a = comp.append_span(gpu, &mut serial, &mut reference[slot], &input, 12..14)?;
            let b = comp.append_span(gpu, &mut work, &mut trial[slot], &input, 12..14)?;
            ensure!(
                a.span == b.span
                    && gpu.download(a.latents().unwrap())? == gpu.download(b.latents().unwrap())?,
                "partial verification changed subsequent compressed rows"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a Meshify-admitted GPU and original DeepSeek compressor weights"]
fn packed_compression_matches_per_request_cache_and_pending_pairs() -> Result<()> {
    let mut site = "open_device";
    let result = (|| -> Result<_> {
        let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
        ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
        let mut gpu = Gpu::open_ampweave(&uuid)?;
        gpu.full_precision_reduction(true)?;
        gpu.set_stable_fp16_matmul(true);
        site = "open_model";
        let root = std::env::var_os("AMPWEAVE_COMPRESS_MODEL").context("model")?;
        let root = Path::new(&root);
        let layout = AttentionLayout::open(root)?;
        let weights = WeightArchive::open(root)?;
        let rope = Rotary::open(root)?;
        let mut cases = Vec::new();
        site = "compressed_cache_parity";
        for layer in layout.layers.iter().filter(|l| l.writes_kv()) {
            cases.push(verify(&gpu, &weights, &layout, &rope, layer.layer)?);
        }
        ensure!(!cases.is_empty());
        Ok(json!({"passed":true,"cases":cases}))
    })().unwrap_or_else(|error| json!({
        "passed":false,"failure_site":site,
        "native_status":error.chain().find_map(|c| c.to_string().rsplit_once(" returned native status ")?.1.parse::<i32>().ok()),
        "driver_status":error.downcast_ref::<cudarc::driver::DriverError>().map(|e| e.0 as u32),
    }));
    let path = std::env::var_os("AMPWEAVE_COMPRESS_REPORT").context("report")?;
    let mut report = OpenOptions::new().create_new(true).write(true).open(path)?;
    serde_json::to_writer_pretty(&mut report, &result)?;
    writeln!(report)?;
    ensure!(
        result["passed"] == true,
        "compressed cache batch parity failed"
    );
    Ok(())
}
