use super::*;
use crate::native::deepseek::{Candidates, IndexBatch, IndexCache, IndexQueries, IndexRanker};
use ampweave_core::deepseek::{Compression, Fp8IndexPages, IndexPlan, IndexSequence};
use anyhow::Context;
use half::bf16;
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, path::Path};

const HEAD: usize = Fp8MlaPages::HEAD;

fn words(g: &Gpu, len: usize, salt: usize) -> Result<CudaSlice<u16>> {
    g.upload(
        &(0..len)
            .map(|i| {
                bf16::from_f32((((i * 31 + i / HEAD * 17 + salt) % 193) as f32 - 96.) / 128.)
                    .to_bits()
            })
            .collect::<Vec<_>>(),
    )
}

fn populated(
    g: &Gpu,
    rope: &Rotary,
    pages: usize,
    page_rows: usize,
    compressed: bool,
) -> Result<LatentPages> {
    let geometry = Fp8MlaPages::new(pages, page_rows)?;
    let x = words(g, geometry.slots() * HEAD, if compressed { 31 } else { 7 })?;
    let writes = (0..geometry.slots())
        .map(|slot| {
            Some(CacheWrite {
                slot,
                position: slot * 2,
            })
        })
        .collect::<Vec<_>>();
    let mut cache = LatentPages::new(g, geometry, rope, compressed)?;
    cache.insert(g, &x, &writes)?;
    Ok(cache)
}

fn compare(
    g: &Gpu,
    rope: &Rotary,
    (rows, heads, window_width, window_stride, top): (usize, usize, usize, usize, usize),
) -> Result<Value> {
    let window = populated(g, rope, 2, 128, false)?;
    let pages = top.div_ceil(128);
    let compressed = populated(g, rope, pages, 128, true)?;
    let mode = Compression::GatedPair;
    let layout = Fp8IndexPages::new(pages, 128)?;
    let physical = (0..pages as u32).rev().collect::<Vec<_>>();
    let positions = (0..rows)
        .map(|row| {
            if row == 0 && rows > 1 {
                0
            } else {
                2 * (top - row % top) - 1
            }
        })
        .collect::<Vec<_>>();
    let host = IndexPlan::new(
        layout,
        mode,
        2 * top,
        &[IndexSequence {
            pages: &physical,
            positions: &positions,
        }],
    )?;
    let batch = IndexBatch::upload(g, &host)?;
    let ranker = IndexRanker::new(g)?;
    let index = IndexCache::mirror(g, layout, mode)?;
    let index_q = IndexQueries::from_device(
        &batch,
        1,
        g.zeros(rows * 16 * Fp8IndexPages::HEAD)?,
        g.zeros(rows)?,
    )?;
    let selection = ranker.select(g, &index, &index_q, top, Candidates::None, false)?;
    let slots = g.download(selection.slots())?;
    let query = words(g, rows * heads * HEAD, 19)?;
    let sinks = g.upload(
        &(0..heads)
            .map(|h| {
                if h == 0 {
                    f32::NEG_INFINITY
                } else {
                    h as f32 / 32.
                }
            })
            .collect::<Vec<_>>(),
    )?;

    let mut table = vec![i32::MAX; rows * window_stride];
    let keys = (window_width + top).next_multiple_of(8);
    let mut packed = vec![i32::MIN; rows * keys];
    for row in 0..rows {
        let dst = &mut packed[row * keys..(row + 1) * keys];
        for key in 0..window_width {
            let slot = if (key + row) % 5 == 0 {
                if key % 2 == 0 { -1 } else { i32::MIN }
            } else {
                ((row * 23 + key * 9) % window.layout().slots()) as i32
            };
            table[row * window_stride + key] = slot;
            if slot >= 0 {
                dst[key] = slot;
            }
        }
        for (key, &slot) in slots[row * top..(row + 1) * top].iter().enumerate() {
            if slot >= 0 {
                dst[window_width + key] = -1 - slot;
            }
        }
    }
    let staged = (window_width != 0).then(|| g.upload(&table)).transpose()?;
    let scale = (HEAD as f32).sqrt().recip();
    let old = window.attend_encoded(
        g,
        Some(&compressed),
        &query,
        &g.upload(&packed)?,
        keys,
        &sinks,
        scale,
        None,
    )?;
    let new = window.attend_indexed_uploaded(
        g,
        &compressed,
        &query,
        staged.as_ref().map(|slots| EncodedWindow {
            slots,
            width: window_width,
            stride: window_stride,
            verification: None,
        }),
        &selection,
        &sinks,
        scale,
    )?;
    let expected = g.download(&old)?;
    let actual = g.download(&new)?;
    ensure!(
        actual == expected,
        "split page selection changed sparse attention values"
    );
    ensure!(
        actual.iter().any(|&x| x != 0) && actual.iter().all(|&x| bf16::from_bits(x).is_finite())
    );
    if window_width == 0 && rows > 1 {
        ensure!(actual[..heads * HEAD].iter().all(|&x| x == 0));
    }
    Ok(json!({
        "rows":rows, "heads":heads, "keys":keys, "window_width":window_width,
        "window_stride":window_stride, "checked_words":actual.len(), "removed_bytes":packed.len()*4,
    }))
}

#[test]
#[ignore = "requires a Meshify-admitted GPU and DeepSeek rotary metadata"]
fn split_sparse_attention_matches_materialized_selection() -> Result<()> {
    let mut site = "open_device";
    let report = (|| -> Result<_> {
        let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
        ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
        let g = Gpu::open_ampweave(&uuid)?;
        site = "rotary_metadata";
        let model = std::env::var_os("AMPWEAVE_SPLIT_MLA_MODEL").context("model")?;
        let rope = Rotary::open(Path::new(&model))?;
        site = "compare_attention";
        let cases = [(2, 4, 13, 16, 11), (39, 64, 128, 128, 512), (4, 8, 0, 0, 17), (1, 1, 0, 0, 8192)]
            .into_iter().map(|shape| compare(&g, &rope, shape)).collect::<Result<Vec<_>>>()?;
        Ok(json!({"passed":true,"cases":cases}))
    })().unwrap_or_else(|e| json!({
        "passed":false,"failure_site":site,
        "native_status":e.chain().find_map(|c| c.to_string().rsplit_once(" returned native status ")?.1.parse::<i32>().ok()),
        "driver_status":e.downcast_ref::<cudarc::driver::DriverError>().map(|e| e.0 as u32),
    }));
    let path = std::env::var_os("AMPWEAVE_SPLIT_MLA_REPORT").context("report")?;
    let mut out = OpenOptions::new().create_new(true).write(true).open(path)?;
    serde_json::to_writer_pretty(&mut out, &report)?;
    writeln!(out)?;
    ensure!(report["passed"] == true, "split sparse MLA parity failed");
    Ok(())
}
