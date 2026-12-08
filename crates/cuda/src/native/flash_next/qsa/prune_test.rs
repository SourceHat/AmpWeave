use super::*;
use half::f16;
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write};

unsafe extern "C" {
    fn ampweave_qsa_select_scored_pools(
        stream: Ptr,
        scores: Const,
        winners: Ptr,
        rows: i32,
        budget: i32,
        base: i32,
        group: i32,
        first: i32,
        count: i32,
        prune: i32,
    ) -> i32;
}

#[derive(Clone, Copy)]
enum Pattern {
    Tied,
    Scattered,
    IncreasingTiles,
}

struct Case {
    name: &'static str,
    rows: usize,
    budget: usize,
    base: usize,
    pattern: Pattern,
}

const GROUP: usize = 4;
const CASES: [Case; 5] = [
    Case {
        name: "tied",
        rows: 16,
        budget: 512,
        base: 4 * (3 * TILE + 23) - 16,
        pattern: Pattern::Tied,
    },
    Case {
        name: "scattered",
        rows: 128,
        budget: 512,
        base: 327_680 - 128,
        pattern: Pattern::Scattered,
    },
    Case {
        name: "overflow",
        rows: 16,
        budget: 512,
        base: 4 * (3 * TILE + 33) - 16,
        pattern: Pattern::IncreasingTiles,
    },
    Case {
        name: "causal",
        rows: 128,
        budget: 33,
        base: 4 * TILE - 64,
        pattern: Pattern::IncreasingTiles,
    },
    Case {
        name: "padding",
        rows: 4,
        budget: 512,
        base: 64,
        pattern: Pattern::Scattered,
    },
];

fn ordered_score(pattern: Pattern, row: usize, col: usize) -> u16 {
    let mut h = ((col as u32) ^ (row as u32).wrapping_mul(0x9e37_79b9)).wrapping_add(0x85eb_ca6b);
    h = (h ^ (h >> 16)).wrapping_mul(0x7feb_352d);
    h = (h ^ (h >> 15)).wrapping_mul(0x846c_a68b);
    h ^= h >> 16;
    match pattern {
        Pattern::Tied => 0x8000,
        Pattern::IncreasingTiles => 0x8800 + (col / TILE) as u16 * 1024 + (h as u16 & 1023),
        Pattern::Scattered => match col % 257 {
            0 => 0x03ff, // -infinity
            1 => 0xfc00, // +infinity
            2 => 0x43ff, // negative finite
            _ => 0x8000 + (h as u16 & 0x3fff),
        },
    }
}

fn rank_word(order: u16, col: usize) -> u64 {
    let half = f16::from_bits(if order & 0x8000 != 0 {
        order ^ 0x8000
    } else {
        !order
    });
    let value = half.to_f32();
    let bits = value.to_bits();
    let float_rank = if value.is_sign_negative() {
        !bits
    } else {
        bits ^ 0x8000_0000
    };
    (u64::from(float_rank) << 32) | u64::from(u32::MAX - col as u32)
}

fn reference(case: &Case) -> Vec<u64> {
    (0..case.rows)
        .flat_map(|row| {
            let visible = (case.base + row + 1) / GROUP;
            let mut ranks = (0..visible)
                .map(|col| rank_word(ordered_score(case.pattern, row, col), col))
                .collect::<Vec<_>>();
            if ranks.len() > case.budget {
                ranks.select_nth_unstable_by(case.budget, |a, b| b.cmp(a));
                ranks.truncate(case.budget);
            }
            ranks.sort_unstable_by(|a, b| b.cmp(a));
            ranks.resize(case.budget, 0);
            ranks
        })
        .collect()
}

fn check() -> Result<Value> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        std::env::var_os("MESHIFY_JOB_ID").is_some()
            && uuid.starts_with("GPU-")
            && !uuid.contains(',')
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    let mut cases = Vec::new();
    for case in &CASES {
        let visible = (case.base + case.rows) / GROUP;
        let tiles = (0..visible)
            .step_by(TILE)
            .map(|first| {
                let count = (visible - first).min(TILE);
                let words = (0..case.rows)
                    .flat_map(|row| {
                        (first..first + count).map(move |col| ordered_score(case.pattern, row, col))
                    })
                    .collect::<Vec<_>>();
                Ok((first, count, gpu.upload(&words)?))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut winners = gpu.zeros::<u64>(case.rows * case.budget)?;
        let run = |prune, winners: &mut CudaSlice<u64>| -> Result<()> {
            for (first, count, scores) in &tiles {
                status(
                    unsafe {
                        ampweave_qsa_select_scored_pools(
                            gpu.raw(),
                            gpu.read(scores),
                            gpu.write(winners),
                            case.rows as i32,
                            case.budget as i32,
                            case.base as i32,
                            GROUP as i32,
                            *first as i32,
                            *count as i32,
                            prune,
                        )
                    },
                    "Qwen4 compact score merge",
                )?;
            }
            Ok(())
        };
        // Warm both kernels, then bracket each timing on its fixed score input.
        run(0, &mut winners)?;
        run(1, &mut winners)?;
        let timings = (0..6)
            .map(|_| {
                Ok([
                    gpu.elapsed_ms(|| run(0, &mut winners))?,
                    gpu.elapsed_ms(|| run(1, &mut winners))?,
                    gpu.elapsed_ms(|| run(0, &mut winners))?,
                ])
            })
            .collect::<Result<Vec<_>>>()?;
        let expected = reference(case);
        let control = gpu.download(&winners)?;
        run(1, &mut winners)?;
        let candidate = gpu.download(&winners)?;
        let wrong = |words: &[u64]| words.iter().zip(&expected).filter(|(a, b)| a != b).count();
        cases.push(json!({
            "case":case.name,"rows":case.rows,"pools":visible,"winner_words":expected.len(),
            "wrong_control":wrong(&control),"wrong_candidate":wrong(&candidate),"bracketed_ms":timings
        }));
    }
    Ok(json!({
        "passed":cases.iter().all(|c| c["wrong_control"] == 0 && c["wrong_candidate"] == 0),
        "cases":cases,
    }))
}

#[test]
#[ignore = "requires one admitted CUDA GPU"]
fn threshold_merge_matches_global_qwen4_ranking() -> Result<()> {
    let result =
        check().unwrap_or_else(|error| json!({"passed":false,"failure_site":format!("{error:#}")}));
    let report = std::env::var_os("AMPWEAVE_QWEN4_QSA_REPORT").context("QSA report path")?;
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(report)?;
    serde_json::to_writer_pretty(&mut file, &result)?;
    writeln!(file)?;
    ensure!(result["passed"] == true, "Qwen4 threshold merge mismatch");
    Ok(())
}
