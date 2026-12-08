use ampweave_core::{
    ampweave::PAGE,
    deepseek::{
        AttentionLayout, CacheBatch, CachePool, CacheSequence, Compression, WindowSequence,
        WindowShape,
    },
};
use anyhow::{Result, ensure};
use serde_json::json;
use std::{hint::black_box, path::Path, time::Instant};

const CONTEXT: usize = 524_288;

fn prepare(
    shape: WindowShape,
    pool: CachePool,
    sequences: &[CacheSequence<'_>],
    modes: &[Vec<Compression>],
    checksum: bool,
) -> Result<u64> {
    let batch = CacheBatch::new(shape, pool, sequences)?;
    let mut hash = 0u64;
    for rank in modes {
        for &mode in rank {
            let plan = batch.index(mode)?;
            let data = black_box((
                plan.page_table(),
                plan.packed_rows(),
                plan.shared_prefix_keys(),
                plan.positions(),
            ));
            if checksum {
                for word in data
                    .0
                    .iter()
                    .copied()
                    .chain(data.1.iter().map(|v| *v as u32))
                    .chain(data.2.iter().map(|v| *v as u32))
                    .chain(data.3.iter().copied())
                {
                    hash = hash.wrapping_mul(0x100_0000_01b3) ^ u64::from(word);
                }
            }
        }
    }
    Ok(hash)
}

fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    ensure!(args.len() == 1, "pass a DeepSeek checkpoint directory");
    let model = AttentionLayout::open(Path::new(&args[0]))?;
    let modes = [0..10, 10..20, 20..32, 32..40]
        .into_iter()
        .map(|range| {
            let deps = model.dependencies(range)?;
            Ok([Compression::PerToken, Compression::GatedPair]
                .into_iter()
                .filter(|mode| deps.caches.iter().any(|c| c.mode == *mode))
                .collect::<Vec<_>>())
        })
        .collect::<Result<Vec<_>>>()?;
    let pool = CachePool::new(4 * CONTEXT, PAGE)?;
    let shape = WindowShape::new(model.window, 4, 4096, CONTEXT)?;
    let mut results = Vec::new();
    for (name, rows, start, shared, iterations) in [
        ("decode_2k", &[1][..], 2048, false, 12000),
        (
            "decode_524k",
            &[1, 1, 1, 1][..],
            CONTEXT - PAGE,
            false,
            1800,
        ),
        ("verify_524k", &[6, 5, 3, 1][..], CONTEXT - PAGE, true, 1800),
        (
            "packed_prefill_32k",
            &[1024, 512, 256, 13][..],
            32_768,
            false,
            1800,
        ),
    ] {
        let pages = rows
            .iter()
            .enumerate()
            .map(|(slot, &n)| {
                (0..(start + n).div_ceil(PAGE))
                    .map(|p| {
                        let per_slot = if shared && p < start / PAGE {
                            0
                        } else {
                            slot * (CONTEXT / PAGE)
                        };
                        (per_slot + p) as u32
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let sequences = rows
            .iter()
            .zip(&pages)
            .enumerate()
            .map(|(slot, (&rows, pages))| CacheSequence {
                window: WindowSequence { slot, start, rows },
                pages,
            })
            .collect::<Vec<_>>();
        let hash = prepare(shape, pool, &sequences, &modes, true)?;
        for _ in 0..32 {
            prepare(shape, pool, &sequences, &modes, false)?;
        }
        let before = Instant::now();
        for _ in 0..iterations {
            black_box(prepare(shape, pool, black_box(&sequences), &modes, false)?);
        }
        results.push(json!({"shape":name,"iterations":iterations,
            "us_per_batch":before.elapsed().as_secs_f64()*1e6 / f64::from(iterations),
            "layout_checksum":format!("{hash:016x}")}));
    }
    println!("{}", json!({"ranks":modes,"cases":results}));
    Ok(())
}
