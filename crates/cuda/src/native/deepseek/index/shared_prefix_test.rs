use super::*;
use ampweave_core::deepseek::IndexSequence;
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write};

fn compare(
    g: &Gpu,
    ranker: &IndexRanker,
    page: usize,
    common: usize,
    split: usize,
    heads: usize,
    timing: bool,
) -> Result<Value> {
    let layout = Fp8IndexPages::new(common + 3, page)?;
    let mut table_a = (0..common as u32).rev().collect::<Vec<_>>();
    let mut table_b = table_a.clone();
    table_a.push(common as u32);
    let tail_b = common + usize::from(split <= common);
    table_b.push(tail_b as u32);
    if split < common {
        table_b[split] = (common + 2) as u32;
    }
    let base = common * page;
    let positions_a = [17, base, base + 1];
    let positions_b = [
        base,
        base + 1,
        base + 2,
        base + 4,
        base + 5,
        base + 8,
        base + 13,
    ];
    let plan = IndexPlan::new(
        layout,
        Compression::PerToken,
        layout.slots(),
        &[
            IndexSequence {
                pages: &table_a,
                positions: &positions_a,
            },
            IndexSequence {
                pages: &table_b,
                positions: &positions_b,
            },
        ],
    )?;
    let rows = plan.rows().len();
    let batch = IndexBatch::upload(g, &plan)?;
    let shared = batch.host.shared_prefix_keys();
    ensure!(shared[positions_a.len()] as usize == split * page);

    let mut cache = IndexCache::mirror(g, layout, Compression::PerToken)?;
    let mut bytes = vec![0u8; layout.bytes()];
    for (p, encoded) in bytes.chunks_exact_mut(layout.page_bytes()).enumerate() {
        let (words, scales) = encoded.split_at_mut(page * HEAD);
        for (i, word) in words.iter_mut().enumerate() {
            *word = 0x24 + ((i * 17 + p * 7) % 14) as u8;
        }
        for scale in scales.chunks_exact_mut(4).take(page) {
            let value = if p >= common {
                (p - common + 1) as f32
            } else {
                0.0078125
            };
            scale.copy_from_slice(&value.to_le_bytes());
        }
    }
    g.stream.memcpy_htod(&bytes, cache.bytes_mut())?;
    let words = (0..rows * heads * HEAD)
        .map(|i| bf16::from_f32(0.5 + (i % 7) as f32 / 16.).to_bits())
        .collect::<Vec<_>>();
    let weights = (0..rows * heads)
        .map(|i| if i / heads == 0 { 0. } else { 1. })
        .collect::<Vec<_>>();
    let query =
        |batch| IndexQueries::from_device(batch, heads, g.upload(&words)?, g.upload(&weights)?);
    let input = query(&batch)?;
    let run = |prefixes| {
        ranker.select_with_prefixes(g, &cache, &input, 511, Candidates::None, true, prefixes)
    };
    let read = |prefixes| -> Result<_> {
        let result = run(prefixes)?;
        let scores = g.download(result.scores().expect("requested scores"))?;
        Ok((
            g.download(result.logical())?,
            g.download(result.slots())?,
            scores.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
        ))
    };
    let old = read(None)?;
    let new = read(Some(shared))?;
    ensure!(old == new);
    for (i, (logical, physical)) in new.0.iter().zip(&new.1).enumerate() {
        let r = i / 511;
        let table = if r < positions_a.len() {
            &table_a
        } else {
            &table_b
        };
        if *logical >= 0 {
            let key = *logical as usize;
            ensure!(key < plan.rows()[r].visible as usize);
            ensure!(*physical as usize == table[key / page] as usize * page + key % page);
        } else {
            ensure!(*physical == -1);
        }
    }
    for (start, end, expected) in [
        (511, positions_a.len() * 511, common),
        (positions_a.len() * 511, rows * 511, tail_b),
    ] {
        ensure!(
            new.1[start..end]
                .iter()
                .any(|&s| s >= 0 && s as usize / page == expected)
        );
    }
    let mut samples = Vec::new();
    if timing {
        for _ in 0..6 {
            let time = |prefixes| {
                g.elapsed_ms(|| {
                    std::hint::black_box(run(prefixes)?);
                    Ok(())
                })
            };
            samples.push([time(None)?, time(Some(shared))?, time(None)?]);
        }
    }
    Ok(
        json!({"heads":heads, "page_keys":page, "shared_keys":split * page, "visible_keys":plan.max_visible(),
        "query_rows":rows, "checked_winners":new.0.len(), "triplets_ms":samples}),
    )
}

#[test]
#[ignore = "requires one Meshify-admitted GPU"]
fn split_scoring_keeps_exact_ranks_and_private_slots() -> Result<()> {
    let mut site = "open_device";
    let output = (|| -> Result<_> {
        let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
        ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
        let g = Gpu::open_ampweave(&uuid)?;
        let ranker = IndexRanker::new(&g)?;
        let timing = std::env::var("AMPWEAVE_INDEX_PREFIX_MODE").as_deref() == Ok("timing");
        let mut cases = Vec::new();
        site = "score_parity";
        for (page, common, split) in [(64, 2047, 2047), (33, 127, 127), (64, 128, 129), (64, 128, 0), (64, 128, 126)] {
            cases.push(compare(&g, &ranker, page, common, split, 16, timing)?);
        }
        for (page, common, split) in [(128, 2047, 2047), (33, 513, 513), (256, 128, 129), (256, 128, 0), (256, 128, 126)] {
            cases.push(compare(&g, &ranker, page, common, split, 32, timing)?);
        }
        Ok(json!({"passed":true,"timing":timing,"cases":cases}))
    })().unwrap_or_else(|error| {
        let status = error.chain().find_map(|cause| cause.to_string()
            .rsplit_once(" returned native status ")?.1.parse::<i32>().ok());
        json!({"passed":false,"failure_site":site,"native_status":status,
            "driver_status":error.downcast_ref::<cudarc::driver::DriverError>().map(|e| e.0 as u32)})
    });
    let path = std::env::var_os("AMPWEAVE_INDEX_PREFIX_REPORT").context("report")?;
    let mut out = OpenOptions::new().create_new(true).write(true).open(path)?;
    serde_json::to_writer_pretty(&mut out, &output)?;
    writeln!(out)?;
    ensure!(
        output["passed"] == true,
        "shared index prefix parity failed"
    );
    Ok(())
}
