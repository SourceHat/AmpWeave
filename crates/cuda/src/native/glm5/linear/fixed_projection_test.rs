use super::*;
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, path::Path};

fn run(site: &mut &'static str) -> Result<Value> {
    let visible = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(visible.starts_with("GPU-") && !visible.contains(','));
    let model = std::env::var_os("AMPWEAVE_FLASH_FIXED_MODEL").context("checkpoint")?;
    let a = WeightArchive::open(Path::new(&model))?;
    let mut gpu = Gpu::open_ampweave(&visible)?;
    gpu.set_stable_fp16_matmul(true);
    gpu.set_packed_fp16(true)?;
    ensure!(gpu.use_packed_fp16);
    let matrices = [
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.0.linear_attn.in_proj_z",
        "model.language_model.layers.0.linear_attn.out_proj",
        "model.language_model.layers.3.self_attn.q_proj",
        "model.language_model.layers.3.self_attn.k_proj",
        "model.language_model.layers.3.self_attn.v_proj",
        "model.language_model.layers.3.self_attn.o_proj",
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj",
        "mtp.fc_hidden",
    ];
    let mut reports = Vec::new();
    let mut total = 0;
    let active = [1, 2, 6, 18, 31];
    for key in matrices {
        *site = key;
        let tensor = a.tensor(&format!("{key}.trellis"))?;
        let (k, n, words) = (tensor.shape[0] * 16, tensor.shape[1] * 16, tensor.shape[2]);
        let matrix = Matrix::load(&gpu, &a, key, k, n)?;
        let rows = *active.last().unwrap();
        let x = (0..rows * k)
            .map(|i| {
                let v = (i as u32).wrapping_mul(0x9e37_79b1);
                f16::from_f32(((v >> 22) as i32 - 512) as f32 / 1024.).to_bits()
            })
            .collect::<Vec<_>>();
        let x = gpu.upload(&x)?;
        let mut half = gpu.zeros(rows * n)?;
        let mut float = gpu.zeros(rows * n)?;
        let mut reference = Projections::new(&gpu, &[&matrix], rows, false)?;
        // Leaving no dense tile scratch available proves the second arm is fused.
        let mut fused = Projections::new(&gpu, &[], rows, false)?;
        let mut values = 0;
        for rows in active {
            gpu.use_packed_fp16 = false;
            matrix.half(&gpu, &mut reference, &x, &mut half, rows)?;
            matrix.float(&gpu, &mut reference, &x, &mut float, rows)?;
            let old_half = gpu.download_prefix(&half, rows * n)?;
            let old_float = gpu.download_prefix(&float, rows * n)?;
            ensure!(old_float.iter().all(|v| v.is_finite()));

            gpu.use_packed_fp16 = true;
            matrix.half(&gpu, &mut fused, &x, &mut half, rows)?;
            matrix.float(&gpu, &mut fused, &x, &mut float, rows)?;
            let new_half = gpu.download_prefix(&half, rows * n)?;
            let new_float = gpu.download_prefix(&float, rows * n)?;
            ensure!(
                old_half == new_half
                    && old_float
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(new_float.iter().map(|v| v.to_bits()))
            );
            values += 2 * rows * n;
        }
        total += values;
        reports.push(json!({"input":k,"output":n,"bits":words/16,"exact_values":values}));
    }
    Ok(json!({"passed":true,"shapes":reports,"row_counts":active,"exact_values":total}))
}

#[test]
#[ignore = "requires one Meshify-admitted GPU and original Flash Next weights"]
fn fused_projections_match_original_weights_without_dense_scratch() -> Result<()> {
    let mut site = "open_checkpoint";
    let report = run(&mut site).unwrap_or_else(|error| {
        json!({
            "passed":false,"failure_site":site,
            "cuda_status":error.downcast_ref::<cudarc::driver::DriverError>().map(|e| e.0 as u32),
            "native_status":error.chain().find_map(|e| e.to_string()
                .rsplit_once(" returned native status ")?.1.parse::<i32>().ok()),
        })
    });
    let path = std::env::var_os("AMPWEAVE_FLASH_FIXED_REPORT").context("report")?;
    let mut out = OpenOptions::new().write(true).create_new(true).open(path)?;
    serde_json::to_writer_pretty(&mut out, &report)?;
    writeln!(out)?;
    ensure!(report["passed"] == true, "fixed projection parity failed");
    Ok(())
}
