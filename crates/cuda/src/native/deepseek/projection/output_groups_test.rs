use super::*;
use serde_json::json;
use std::{env, path::Path, time::Instant};

#[test]
#[ignore = "requires one Meshify-admitted GPU and a DeepSeek 1214 checkpoint"]
fn grouped_output_is_identical_to_individual_projections() -> Result<()> {
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    let mut gpu = Gpu::open_ampweave(&uuid)?;
    gpu.set_stable_fp16_matmul(true);
    let model = env::var("AMPWEAVE_DEEPSEEK_TEST_MODEL")?;
    let a = WeightArchive::open(Path::new(&model))?;
    let mut checks = vec![];
    for prefix in ["layers.0.attn", "mtp.0.attn"] {
        let matrices = (0..8)
            .map(|i| Matrix::load(&gpu, &a, &format!("{prefix}.wo_a.slice.{i}"), 4096, 1024))
            .collect::<Result<Vec<_>>>()?;
        let matrices = OutputGroups::Matrices(matrices);
        let mut cached = OutputGroups::Matrices(
            (0..8)
                .map(|i| Matrix::load(&gpu, &a, &format!("{prefix}.wo_a.slice.{i}"), 4096, 1024))
                .collect::<Result<Vec<_>>>()?,
        );
        let mut room = GROUP_VALUES * size_of::<u16>() - 1;
        cached.retain(&gpu, &mut room)?;
        ensure!(!cached.matrices().is_empty());
        room += 1;
        cached.retain(&gpu, &mut room)?;
        ensure!(cached.matrices().is_empty() && room > 0 && room < GROUP_VALUES * 2);
        let wide = Matrix::load(&gpu, &a, &format!("{prefix}.wq_b"), 1280, 32768)?;
        let mut work = PackedWorkspace::new(&gpu, &[&wide], 256, 8192, 32768)?;
        for rows in [1, 3, 6, 16, 17, 33, 128, 256] {
            let words = (0..rows * 32768)
                .map(|i| {
                    let v = (i as u32).wrapping_mul(0x9e3779b1) >> 21;
                    bf16::from_f32((v as f32 - 1024.) / 1024.).to_bits()
                })
                .collect::<Vec<_>>();
            let input = gpu.upload(&words)?;
            let mut joined = gpu.zeros::<u16>(rows * 8192)?;
            let mut serial = vec![0; rows * 8192];
            for (g, matrix) in matrices.matrices().iter().enumerate() {
                let part = words
                    .chunks_exact(32768)
                    .flat_map(|r| r[g * 4096..(g + 1) * 4096].iter().copied())
                    .collect::<Vec<_>>();
                work.input(&gpu, &gpu.upload(&part)?, rows, 4096)?;
                let y = work.bf16(&gpu, matrix, rows, 1024)?;
                for (r, block) in gpu.download(&y)?.chunks_exact(1024).enumerate() {
                    let begin = r * 8192 + g * 1024;
                    serial[begin..begin + 1024].copy_from_slice(block);
                }
            }
            ensure!(work.output_groups(&gpu, &matrices, &input, &mut joined, rows)?);
            let actual = gpu.download(&joined)?;
            ensure!(
                actual == serial && actual.iter().any(|&x| x != 0),
                "grouped output mismatch"
            );
            let t = Instant::now();
            for _ in 0..12 {
                ensure!(work.output_groups(&gpu, &matrices, &input, &mut joined, rows)?);
            }
            gpu.synchronize()?;
            let old_us = t.elapsed().as_micros() / 12;
            let mut resident = gpu.zeros::<u16>(rows * 8192)?;
            ensure!(work.output_groups(&gpu, &cached, &input, &mut resident, rows)?);
            ensure!(
                gpu.download(&resident)? == serial,
                "resident group mismatch"
            );
            let t = Instant::now();
            for _ in 0..12 {
                ensure!(work.output_groups(&gpu, &cached, &input, &mut resident, rows)?);
            }
            gpu.synchronize()?;
            checks.push(json!({"draft":prefix.starts_with("mtp"),"rows":rows,
                "equal_words":actual.len(),"grouped_us":old_us,"resident_us":t.elapsed().as_micros()/12}));
        }
    }
    let mut report = std::fs::File::create_new(env::var("AMPWEAVE_DEEPSEEK_TEST_REPORT")?)?;
    serde_json::to_writer_pretty(&mut report, &json!({"passed":true,"checks":checks}))?;
    Ok(())
}
