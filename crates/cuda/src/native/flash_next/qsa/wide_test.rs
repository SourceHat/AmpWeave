use super::*;
use ampweave_core::{
    flash_next::DecoderLayout,
    qwen_hybrid::{LayerKind, TEXT},
};
use half::f16;
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, path::Path};

#[test]
fn dense_prefix_ends_before_the_first_query_that_uses_winners() {
    for group in [2, 4, 8] {
        let blocks = 512;
        let boundary = (blocks + 1) * group - 1;
        for base in boundary - WIDE_SLAB..boundary + WIDE_SLAB {
            let dense = dense_prefix_rows(base, blocks, group);
            assert!(dense <= WIDE_SLAB);
            if dense > 0 {
                assert!((base + dense) / group <= blocks);
            }
            assert!((base + dense + 1) / group > blocks);
        }
    }
}

fn compare() -> Result<Value> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        std::env::var_os("MESHIFY_JOB_ID").is_some()
            && uuid.starts_with("GPU-")
            && !uuid.contains(',')
    );
    let directory = std::env::var_os("AMPWEAVE_QWEN4_QSA_MODEL").context("Qwen4 checkpoint")?;
    let directory = Path::new(&directory);
    let layout = DecoderLayout::read(directory)?;
    let s = layout.index;
    ensure!(layout.is_qwen4_moe() && (s.heads, s.width) == (4, 128));
    let layer = layout
        .text
        .layer_types
        .iter()
        .position(|kind| *kind == LayerKind::FullAttention)
        .context("missing full attention layer")?;
    let mut gpu = Gpu::open_ampweave(&uuid)?;
    gpu.set_stable_fp16_matmul(true);
    gpu.use_compact_qsa = true;
    let archive = layout.open_weights(directory)?;
    let indexer = Indexer::load(
        &gpu,
        &archive,
        &format!("{TEXT}.layers.{layer}.self_attn.indexer"),
        s,
    )?;
    let values = |len: usize, salt: usize| {
        (0..len)
            .map(|i| {
                if (i / s.width).is_multiple_of(97) {
                    0
                } else {
                    f16::from_f32(
                        ((i % 281 * 17 + i / s.width % 39 * salt) % 101) as f32 / 63. - 1.,
                    )
                    .to_bits()
                }
            })
            .collect::<Vec<_>>()
    };
    let crossing = (s.blocks + 1) * s.group - 67;
    let mut cases = Vec::new();
    for (base, rows) in [
        (crossing, 129),
        (16_380, 143),
        (49_133, 512),
        (327_669, 128),
    ] {
        let end = base + rows;
        let capacity = end.div_ceil(PAGE) * PAGE;
        let mut cache = indexer.cache(&gpu, capacity, 1, 0)?;
        cache.pool = gpu.upload(&values(cache.pool.len(), 19))?;
        cache.ends[0] = Some(end);
        let ids = (0..(capacity / PAGE) as u32).rev().collect::<Vec<_>>();
        let pages = PageTable::new(&gpu, &ids, capacity)?;
        let span = Span {
            rows: 0..rows,
            position: base,
            slot: 0,
            reset: false,
            pages: &pages,
        };
        let mut workspace = indexer.workspace(&gpu, rows)?;
        workspace.q = gpu.upload(&values(workspace.q.len(), 29))?;
        workspace.projected = rows;
        workspace.score_queries = true;
        let run = |gpu: &Gpu, workspace: &mut Workspace, read: bool| -> Result<_> {
            let group = indexer.selection_rows(gpu);
            let mut records = Vec::new();
            let mut tiles = 0;
            for start in (0..rows).step_by(group) {
                let end = (start + group).min(rows);
                let selection = indexer.select(gpu, workspace, &cache, &span, start..end, None)?;
                let pools = (base + end) / s.group;
                if pools > s.blocks {
                    tiles += pools.div_ceil(TILE);
                }
                if read {
                    for slab in selection.slabs(SLAB) {
                        let skip = dense_prefix_rows(slab.base, s.blocks, s.group);
                        if skip < slab.rows.len() {
                            let winners = slab.winners.slice(skip * s.blocks..);
                            records.extend(gpu.download_view(&winners)?);
                        }
                    }
                }
            }
            Ok((records, tiles))
        };
        gpu.use_wide_qsa = false;
        let (control, control_tiles) = run(&gpu, &mut workspace, true)?;
        gpu.use_wide_qsa = true;
        let (wide, wide_tiles) = run(&gpu, &mut workspace, true)?;
        let expected = rows.saturating_sub(dense_prefix_rows(base, s.blocks, s.group)) * s.blocks;
        ensure!(control.len() == expected && wide.len() == expected && wide_tiles < control_tiles);
        let changed = control.iter().zip(wide).filter(|(a, b)| a != &b).count();
        let mut measure = |enabled| -> Result<f64> {
            gpu.use_wide_qsa = enabled;
            gpu.elapsed_ms(|| run(&gpu, &mut workspace, false).map(drop))
        };
        let samples = (0..6)
            .map(|_| Ok([measure(false)?, measure(true)?, measure(false)?]))
            .collect::<Result<Vec<_>>>()?;
        cases.push(json!({
            "base":base,"rows":rows,"winner_words":expected,"changed_words":changed,
            "key_tile_visits":[control_tiles,wide_tiles],"bracketed_ms":samples,
        }));
    }
    Ok(json!({"passed":cases.iter().all(|c|c["changed_words"] == 0),"cases":cases}))
}

#[test]
#[ignore = "requires one admitted GPU and the original Qwen4 index"]
fn wider_qwen4_select_preserves_ordered_winners_on_fragmented_pages() -> Result<()> {
    let result = compare().unwrap_or_else(|error| {
        json!({
            "passed":false,"failure_site":error.to_string(),
            "driver_status":error.downcast_ref::<cudarc::driver::DriverError>().map(|e|e.0 as u32)
        })
    });
    let report = std::env::var_os("AMPWEAVE_QWEN4_QSA_REPORT").context("result path")?;
    let mut out = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(report)?;
    serde_json::to_writer_pretty(&mut out, &result)?;
    writeln!(out)?;
    ensure!(
        result["passed"] == true,
        "wide Qwen4 index comparison failed"
    );
    Ok(())
}
