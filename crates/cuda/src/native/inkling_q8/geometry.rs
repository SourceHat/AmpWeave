use super::*;
use crate::native::ampweave::ExpertLayer;
use ampweave_core::ampweave::Experts;
use half::bf16;
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, path::PathBuf};

const ROWS: usize = 256;
const KV_HEADS: usize = 8;
const QUERY_HEADS: usize = 24;
const RELATIVE: usize = 64;
const KEY_WIDTH: usize = KV_HEADS * HEAD;
const QUERY_WIDTH: usize = QUERY_HEADS * HEAD;

fn words(len: usize, seed: u32, scale: f32) -> Vec<u16> {
    (0..len)
        .map(|i| {
            let bits = (i as u32).wrapping_mul(0x9e37_79b9).wrapping_add(seed);
            let x = bits ^ bits.wrapping_mul(0x85eb_ca6b).rotate_left(13);
            bf16::from_f32(((x >> 16) as f32 / 32768. - 1.) * scale).to_bits()
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn seed(
    gpu: &Gpu,
    scratch: &mut AttentionScratch,
    old: &mut Q8,
    k: &CudaSlice<u16>,
    v: &CudaSlice<u16>,
    past: usize,
    window: usize,
    pages: &CudaSlice<u32>,
) -> Result<()> {
    let cache = old.raw(gpu, 0);
    let pending = scratch.pending.raw(gpu, 0);
    let pages = if window == 0 {
        gpu.read(pages)
    } else {
        std::ptr::null()
    };
    for start in (0..past).step_by(ROWS) {
        let len = ROWS.min(past - start);
        let offset = start * KEY_WIDTH * 2;
        status(
            unsafe {
                ampweave_inkling_q8_pack(
                    gpu.raw(),
                    gpu.read(k).wrapping_byte_add(offset),
                    gpu.read(v).wrapping_byte_add(offset),
                    &pending,
                    len as i32,
                    KV_HEADS as i32,
                )
            },
            "pack synthetic prefix",
        )?;
        status(
            unsafe {
                ampweave_inkling_q8_commit(
                    gpu.raw(),
                    &cache,
                    &pending,
                    pages,
                    len as i32,
                    KV_HEADS as i32,
                    start as i32,
                    window as i32,
                    std::ptr::null(),
                )
            },
            "commit synthetic prefix",
        )?;
    }
    Ok(())
}

fn compare(reference: &[u16], other: &[u16]) -> Result<Value> {
    ensure!(reference.len() == other.len() && !reference.is_empty());
    let mut changed = 0;
    let mut max = 0_f32;
    for (&a, &b) in reference.iter().zip(other) {
        changed += usize::from(a != b);
        let delta = bf16::from_bits(a).to_f32() - bf16::from_bits(b).to_f32();
        ensure!(delta.is_finite());
        max = max.max(delta.abs());
    }
    Ok(json!({"different_bits": changed, "words": reference.len(), "max_abs": max}))
}

fn case(gpu: &Gpu, base: usize, window: usize) -> Result<Value> {
    let positions = base + ROWS;
    let page_count = positions.div_ceil(PAGE);
    let pages = gpu.upload(&(0..page_count as u32).rev().collect::<Vec<_>>())?;
    let capacity = if window == 0 {
        page_count * PAGE
    } else {
        window
    };
    let mut cache = Q8::new(gpu, KV_HEADS, capacity)?;
    let k = gpu.upload(&words(positions * KEY_WIDTH, 103, 1.5))?;
    let v = gpu.upload(&words(positions * KEY_WIDTH, 307, 1.5))?;
    let q = gpu.upload(&words(positions * QUERY_WIDTH, 419, 0.8))?;
    let rel = gpu.upload(&words(positions * QUERY_HEADS * RELATIVE, 541, 0.3))?;
    let sink = gpu.upload(&words(positions * QUERY_HEADS, 687, 0.2))?;
    let device_pos = gpu.upload(&(0..positions as i32).collect::<Vec<_>>())?;
    let mut scratch = AttentionScratch::new(gpu, QUERY_HEADS, KV_HEADS, ROWS)?;
    let mut bulk = gpu.zeros::<u16>(positions * QUERY_WIDTH)?;
    let mut single = gpu.zeros::<u16>(positions * QUERY_WIDTH)?;
    let window_offset = (window != 0).then_some((window, 0));
    let run = |state: &mut AttentionScratch,
               cache: &mut Q8,
               output: &mut CudaSlice<u16>,
               span: Range<usize>,
               one| {
        let start = span.start;
        state.forward(
            gpu,
            cache,
            &q,
            &k,
            &v,
            &rel,
            &sink,
            output,
            span,
            start,
            QUERY_HEADS,
            RELATIVE,
            window_offset,
            &pages,
            if one { Some((&device_pos, 1)) } else { None },
        )
    };
    seed(gpu, &mut scratch, &mut cache, &k, &v, base, window, &pages)?;
    run(&mut scratch, &mut cache, &mut bulk, base..positions, false)?;
    let mut rows = Vec::new();
    for row in [0, 1, 31, 32, 127, 255] {
        let pos = base + row;
        let words = pos * QUERY_WIDTH..(pos + 1) * QUERY_WIDTH;
        // Replace the entire visible interval before testing the same token.
        seed(gpu, &mut scratch, &mut cache, &k, &v, pos, window, &pages)?;
        run(&mut scratch, &mut cache, &mut single, pos..pos + 1, false)?;
        let usual = gpu.download_view(&single.slice(words.clone()))?;
        run(&mut scratch, &mut cache, &mut single, pos..pos + 1, true)?;
        let one_split = gpu.download_view(&single.slice(words.clone()))?;
        let grouped = gpu.download_view(&bulk.slice(words))?;
        let visible = if window == 0 {
            pos + 1
        } else {
            window.min(pos + 1)
        };
        rows.push(json!({
            "row": row,
            "decode_splits": decode_splits(gpu, KV_HEADS, visible),
            "bulk_vs_default_decode": compare(&grouped, &usual)?,
            "bulk_vs_one_split_decode": compare(&grouped, &one_split)?,
        }));
    }
    let mut shared_check = Value::Null;
    let ordered = if std::env::var_os("AMPWEAVE_Q8_ORDERED").is_some_and(|x| x == "1") {
        scratch.set_ordered(true);
        seed(gpu, &mut scratch, &mut cache, &k, &v, base, window, &pages)?;
        run(&mut scratch, &mut cache, &mut bulk, base..positions, false)?;
        seed(gpu, &mut scratch, &mut cache, &k, &v, base, window, &pages)?;
        for pos in base..positions {
            run(&mut scratch, &mut cache, &mut single, pos..pos + 1, false)?;
        }
        let span = base * QUERY_WIDTH..positions * QUERY_WIDTH;
        let reference = gpu.download_view(&bulk.slice(span.clone()))?;
        let ordered = compare(&reference, &gpu.download_view(&single.slice(span.clone()))?)?;
        if std::env::var_os("AMPWEAVE_Q8_SHARED_WORK").is_some_and(|on| on == "1") {
            let bytes = ExpertLayer::workspace_bytes(
                ROWS,
                Experts {
                    count: 128,
                    hidden: 2304,
                    intermediate: 1152,
                    top_k: 8,
                },
            )?;
            let mut shared = gpu.zeros::<u8>(bytes)?;
            seed(gpu, &mut scratch, &mut cache, &k, &v, base, window, &pages)?;
            scratch.forward_with_workspace(
                gpu,
                &mut cache,
                &q,
                &k,
                &v,
                &rel,
                &sink,
                &mut bulk,
                base..positions,
                base,
                QUERY_HEADS,
                RELATIVE,
                window_offset,
                &pages,
                None,
                Some(&mut shared),
            )?;
            let result = compare(&reference, &gpu.download_view(&bulk.slice(span))?)?;
            let count = |pairs| -> Result<usize> {
                let (mut at, mut stripes) = (base, 0);
                while at < positions {
                    at += ordered_stripe(at, positions - at, window, pairs)?.rows;
                    stripes += 1;
                }
                Ok(stripes)
            };
            let own_pairs = scratch.partial.len() / QUERY_WIDTH;
            let shared_pairs = reduction_pairs(bytes, QUERY_HEADS);
            let wrote_workspace = gpu.download_prefix(&shared, 512)?.iter().any(|&x| x != 0);
            shared_check = json!({
                "result": result,
                "own_pairs":own_pairs,"shared_pairs":shared_pairs,"bytes":bytes,
                "own_stripes":count(own_pairs)?,"shared_stripes":count(shared_pairs)?,
                "wrote_workspace":wrote_workspace,
            });
        }
        ordered
    } else {
        Value::Null
    };
    Ok(json!({"base": base, "window":window,"rows":rows,"ordered":ordered,"shared":shared_check}))
}

#[test]
#[ignore = "requires one admitted CUDA GPU"]
fn inkling_q8_split_and_window_geometry() -> Result<()> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    let report =
        PathBuf::from(std::env::var_os("AMPWEAVE_Q8_GEOMETRY_REPORT").context("report path")?);
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    let gpu = Gpu::open_ampweave(&uuid)?;
    let results = [(960, 0), (4352, 0), (17, 1024), (1024, 1024), (1155, 1024)]
        .into_iter()
        .map(|(base, window)| case(&gpu, base, window))
        .collect::<Result<Vec<_>>>()?;
    let reproduced = results
        .iter()
        .any(|c| c["rows"][0]["bulk_vs_default_decode"]["different_bits"] != 0);
    let passed = reproduced
        && results
            .iter()
            .all(|case| case["ordered"].is_null() || case["ordered"]["different_bits"] == 0)
        && results.iter().all(|case| {
            let share = &case["shared"];
            share.is_null()
                || (share["result"]["different_bits"] == 0 && share["wrote_workspace"] == true)
        });
    let mut out = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(report)?;
    serde_json::to_writer_pretty(
        &mut out,
        &json!({
            "passed": passed,
            "batch_rows": ROWS,
            "timing_claim": false,
            "cases": results,
        }),
    )?;
    writeln!(out)?;
    ensure!(passed, "fixture did not reproduce split geometry drift");
    Ok(())
}
