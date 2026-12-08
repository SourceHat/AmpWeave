use super::*;
use ampweave_core::flash_next::DecoderLayout;
use half::f16;
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, path::Path};

fn check() -> Result<Value> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        std::env::var_os("MESHIFY_JOB_ID").is_some()
            && uuid.starts_with("GPU-")
            && !uuid.contains(',')
    );
    let dir = std::env::var_os("AMPWEAVE_QWEN4_QSA_MODEL").context("model checkpoint")?;
    let l = DecoderLayout::read(Path::new(&dir))?;
    let s = l.index;
    ensure!(l.is_qwen4_moe() && (s.heads, s.width) == (4, 128));
    let mut gpu = Gpu::open_ampweave(&uuid)?;
    gpu.set_stable_fp16_matmul(true);
    let numbers = |len: usize, salt: usize| {
        (0..len)
            .map(|i| {
                f16::from_f32((((i % 263) * 29 + salt * (i / 128 % 79)) % 137) as f32 / 89. - 0.75)
                    .to_bits()
            })
            .collect::<Vec<_>>()
    };
    let mut cases = Vec::new();
    for (rows, count) in [
        (1, 513),
        (2, 4095),
        (4, 4096),
        (5, 4129),
        (13, 12_289),
        (16, 81_920),
    ] {
        let q = gpu.upload(&numbers(rows * s.heads * s.width, 3))?;
        let mut cols = numbers(count * s.width, 7);
        // Repeated keys make tie order matter across the tile boundary.
        for key in (0..count).step_by(97) {
            cols[key * s.width..(key + 1) * s.width].fill(0);
        }
        let keys = gpu.upload(&cols)?;
        let base = count * s.group - rows;
        let mut winners = gpu.zeros::<u64>(rows * s.blocks)?;
        let mut scores = gpu.zeros::<f32>(rows * s.heads * TILE)?;
        let run =
            |compact, scores: &mut CudaSlice<f32>, winners: &mut CudaSlice<u64>| -> Result<()> {
                for first in (0..count).step_by(TILE) {
                    let n = (count - first).min(TILE);
                    let k = keys.slice(first * s.width..(first + n) * s.width);
                    if compact {
                        status(
                            unsafe {
                                ampweave_qsa_score_and_select(
                                    gpu.raw(),
                                    gpu.read(&q),
                                    gpu.read_view(&k),
                                    gpu.write(scores),
                                    gpu.write(winners),
                                    rows as i32,
                                    s.blocks as i32,
                                    base as i32,
                                    s.group as i32,
                                    first as i32,
                                    n as i32,
                                    0,
                                )
                            },
                            "compact QSA scores",
                        )?;
                    } else {
                        gpu.gemm_view(&q, &k, scores, (rows * s.heads, s.width, n), true, true)?;
                        status(
                            unsafe {
                                ampweave_glm5_top_pools(
                                    gpu.raw(),
                                    gpu.read(scores),
                                    ptr::null(),
                                    gpu.write(winners),
                                    rows as i32,
                                    s.heads as i32,
                                    s.width as i32,
                                    s.blocks as i32,
                                    base as i32,
                                    s.group as i32,
                                    first as i32,
                                    n as i32,
                                )
                            },
                            "reference QSA scores",
                        )?;
                    }
                }
                Ok(())
            };
        let mut bracketed = Vec::new();
        for _ in 0..6 {
            bracketed.push([
                gpu.elapsed_ms(|| run(false, &mut scores, &mut winners))?,
                gpu.elapsed_ms(|| run(true, &mut scores, &mut winners))?,
                gpu.elapsed_ms(|| run(false, &mut scores, &mut winners))?,
            ]);
        }
        run(false, &mut scores, &mut winners)?;
        let before = gpu.download(&winners)?;
        run(true, &mut scores, &mut winners)?;
        let after = gpu.download(&winners)?;
        let changed = before.iter().zip(&after).filter(|(a, b)| a != b).count();
        cases.push(json!({
            "rows":rows,"pools":count,"winner_words":before.len(),"changed":changed,
            "bracketed_ms":bracketed,
        }));
    }
    Ok(json!({"passed":cases.iter().all(|c|c["changed"] == 0),"cases":cases}))
}

#[test]
#[ignore = "requires one managed CUDA card and the original Qwen4 index geometry"]
fn compact_scores_keep_full_qwen4_winner_records() -> Result<()> {
    let result =
        check().unwrap_or_else(|err| json!({"passed":false,"failure_site":format!("{err:#}")}));
    let report = std::env::var_os("AMPWEAVE_QWEN4_QSA_REPORT").context("report")?;
    let mut out = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(report)?;
    serde_json::to_writer_pretty(&mut out, &result)?;
    writeln!(out)?;
    ensure!(result["passed"] == true, "compact QSA comparison failed");
    Ok(())
}
