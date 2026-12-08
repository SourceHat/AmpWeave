use super::*;
use crate::native::hy4::{AttentionWeights, Q8Cache};
use ampweave_core::hy4::index::IndexedSequence;
use half::bf16;
use serde_json::{Value, json};
use std::{
    fs::{File, OpenOptions},
    io::Write,
    path::PathBuf,
};

#[derive(serde::Deserialize)]
struct Config {
    text_config: Text,
}

fn probe(site: &mut &'static str) -> Result<Value> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    let root = PathBuf::from(
        std::env::var_os("AMPWEAVE_HY4_INDEX_FIXED")
            .ok_or_else(|| anyhow::anyhow!("HY4 fixed checkpoint path"))?,
    );
    let t =
        serde_json::from_reader::<_, Config>(File::open(root.join("config.json"))?)?.text_config;
    let archive = WeightArchive::open(&root)?;
    let g = Gpu::open_ampweave(&uuid)?;
    g.full_precision_reduction(true)?;
    let context = 524_288;
    let start = context - 2 * PAGE;
    let n = start / PAGE;
    let pool = (n + 3) * PAGE;
    let lanes = [3, 5, 4];
    let kept = [2, 4, 3];
    let rows = lanes.iter().sum::<usize>();
    let starts = [start, start, 0];
    let table = [
        (0..n as u32).rev().chain([n as u32]).collect::<Vec<_>>(),
        (0..n as u32).rev().chain([n as u32 + 1]).collect(),
        vec![n as u32 + 2],
    ];
    let positions: [Vec<[u32; 3]>; 3] = std::array::from_fn(|lane| {
        (starts[lane]..starts[lane] + lanes[lane])
            .map(|p| [p as u32; 3])
            .collect()
    });
    let sequences = std::array::from_fn::<_, 3, _>(|lane| IndexedSequence {
        start: starts[lane],
        positions: &positions[lane],
        pages: &table[lane],
    });
    let batch = IndexedBatch::new(
        pool,
        context,
        t.compressed_indexer_compress_ratio,
        t.compressed_indexer_group_topk,
        &sequences,
    )?;
    let layout = batch.index_pages()?;
    let mut initial = vec![0u8; layout.bytes()];
    let words_per_page = layout.rows_per_page() * Fp8IndexPages::HEAD;
    for (p, bytes) in initial
        .chunks_exact_mut(layout.page_bytes())
        .take(n)
        .enumerate()
    {
        for (i, word) in bytes[..words_per_page].iter_mut().enumerate() {
            let value = (i as u32).wrapping_mul(0x4c92_a441) ^ (p as u32).wrapping_mul(0x31fa_9e39);
            *word = ((value ^ (value >> 16)) % 119) as u8 | ((value >> 17) as u8 & 128);
        }
        for scale in
            bytes[words_per_page..words_per_page + 4 * layout.rows_per_page()].chunks_exact_mut(4)
        {
            scale.copy_from_slice(&(1f32 / 128.).to_le_bytes());
        }
    }
    let prepared = PreparedIndex::new(&batch)?;
    let shared = prepared.upload(&g)?;
    let layers = t
        .layer_types
        .iter()
        .enumerate()
        .filter_map(|(i, kind)| (*kind == Attention::DeepseekSparseAttention).then_some(i))
        .take(2)
        .collect::<Vec<_>>();
    ensure!(layers.len() == 2);
    let mut checked = (0, 0, 0);
    for layer in layers {
        *site = "layer_weights";
        let indexer = CompressedIndexer::load(&g, &archive, &t, layer)?;
        let attention = AttentionWeights::load(&g, &archive, &t, layer)?;
        let mut index_work = indexer.workspace(&g, rows)?;
        let mut attn_work = attention.workspace(&g, rows, shared.width)?;
        let input = g.upload(
            &(0..rows * t.hidden_size)
                .map(|i| {
                    bf16::from_f32((((i * 53 + layer * 71) % 1021) as f32 - 510.) / 511.).to_bits()
                })
                .collect::<Vec<_>>(),
        )?;
        let mut compare = |device: &UploadedIndex<'_>| -> Result<_> {
            let mut index = indexer.cache(&g, pool, lanes.len())?;
            let mut kv = Q8Cache::new(&g, pool)?;
            g.stream.memcpy_htod(&initial, index.packed.bytes_mut())?;
            index.restore_page_prefix(0, start)?;
            index.restore_page_prefix(1, start)?;
            let projected = attention.project_lanes(&g, &mut attn_work, &input, rows, &lanes)?;
            let staged = indexer.stage_lanes(
                &g,
                &mut index_work,
                &mut index,
                device,
                &[0, 1, 2],
                &input,
                projected.query_residual(),
                &lanes,
            )?;
            let selection = staged.selection();
            ensure!(Rc::ptr_eq(&selection.rows, &device.rows));
            let slots = g.download(selection.physical_slots())?;
            let output = projected.attend_indexed(&mut kv, selection)?;
            let out = g.download_prefix(output, rows * t.hidden_size)?;
            let recall = selection.retain_row(&g, lanes[0] + kept[1] - 1)?;
            let anchor = g.download(&recall.slots)?;
            staged.commit(&kept)?;
            ensure!((0..lanes.len()).all(|i| index.position(i) == Some(starts[i] + kept[i])));
            let tail = g.download_view(&kv.encoded().slice(start * Q8Cache::ROW_BYTES..))?;
            Ok((slots, out, tail, anchor))
        };
        *site = "fresh_tables";
        let fresh = compare(&PreparedIndex::new(&batch)?.upload(&g)?)?;
        *site = "shared_tables";
        let reused = compare(&shared)?;
        *site = "numerical_comparison";
        ensure!(fresh == reused && reused.1.iter().any(|&v| v != 0));
        for (lane, count) in lanes.into_iter().enumerate() {
            let lo = lanes[..lane].iter().sum::<usize>() * shared.width;
            let high = lo + count * shared.width;
            ensure!(
                reused.0[lo..high]
                    .iter()
                    .filter(|&&p| p >= 0)
                    .all(|&p| table[lane].contains(&((p as usize / PAGE) as u32)))
            );
        }
        checked.0 += reused.0.len() + reused.3.len();
        checked.1 += reused.1.len();
        checked.2 += reused.2.len();
    }
    Ok(json!({
        "passed": true, "indexed_layers": 2, "prefix_tokens": start, "lanes": lanes.len(),
        "selection_words": checked.0, "attention_words": checked.1, "q8_tail_bytes": checked.2,
    }))
}

#[test]
#[ignore = "requires a Meshify-admitted GPU and the installed HY4 fixed weights"]
fn reused_index_batch_matches_fresh_uploads_near_context_limit() -> Result<()> {
    let mut site = "fixture";
    let result = probe(&mut site).unwrap_or_else(|error| json!({
        "passed": false, "failure_site": site,
        "driver_status": error.downcast_ref::<cudarc::driver::DriverError>().map(|e| e.0 as u32),
        "native_status": error.chain().find_map(|cause| cause.to_string()
            .rsplit_once(" returned native status ")?.1.parse::<i32>().ok()),
    }));
    let path = std::env::var_os("AMPWEAVE_HY4_INDEX_REPORT")
        .ok_or_else(|| anyhow::anyhow!("HY4 index test report path"))?;
    let mut out = OpenOptions::new().create_new(true).write(true).open(path)?;
    serde_json::to_writer_pretty(&mut out, &result)?;
    writeln!(out)?;
    ensure!(result["passed"] == true, "HY4 prepared index parity failed");
    Ok(())
}
