use super::*;
use ampweave_core::exl3::Codebook;
use serde_json::json;
use std::{fs::OpenOptions, io::Write, path::Path};

fn run() -> Result<serde_json::Value> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    let mut gpu = Gpu::open_ampweave(&uuid)?;
    gpu.set_stable_fp16_matmul(true);
    gpu.set_packed_fp16(true)?;
    ensure!(gpu.use_packed_fp16);
    let model = std::env::var_os("AMPWEAVE_QWEN_MODEL").context("model path")?;
    let a = WeightArchive::open(Path::new(&model))?;
    let scratch = |dense| ProjectionScratch {
        dense,
        gguf_round: None,
        gguf_int8: None,
        partial: None,
        decode_mul1: true,
        batched_mul1: true,
        fixed_exl3: true,
        flash_prefill: false,
        bf16_head: None,
    };
    let mut shapes = Vec::new();
    for (bits, name) in [
        (4, "mtp.fc"),
        (5, "model.language_model.layers.0.mlp.down_proj"),
        (6, "model.language_model.layers.0.linear_attn.in_proj_qkv"),
        (7, "model.language_model.layers.2.linear_attn.out_proj"),
        (8, "model.language_model.layers.15.self_attn.k_proj"),
    ] {
        let k = a.tensor(&format!("{name}.suh"))?.shape[0];
        let n = a.tensor(&format!("{name}.svh"))?.shape[0];
        let spec = LinearSpec::inspect(&a, name, k, n)?;
        ensure!(spec.codebook == Codebook::Mul1 && spec.tile_words == 16 * bits);
        let projection = Linear {
            w: LinearWeights::Exl3(PackedLinear::load(&gpu, &a, name, k, n)?),
            input: k,
            output: n,
        };
        let mut dense = scratch(gpu.zeros(k * n)?);
        let mut packed = scratch(gpu.zeros(1)?);
        let x = gpu.upload(
            &(0..33 * k)
                .map(|i| f16::from_f32(((37 * i + i / k) % 251) as f32 / 137. - 0.91).to_bits())
                .collect::<Vec<_>>(),
        )?;
        let (mut want, mut got) = (gpu.zeros(33 * n)?, gpu.zeros(33 * n)?);
        let (mut matched, mut fallback_words) = (0, 0);
        for m in [1, 2, 8, 9, 17, 32, 33] {
            gpu.use_packed_fp16 = false;
            projection.apply(&gpu, &x, &mut want, &mut dense, m)?;
            gpu.use_packed_fp16 = true;
            let work = if m == 33 { &mut dense } else { &mut packed };
            projection.apply(&gpu, &x, &mut got, work, m)?;
            let values = gpu.download_prefix(&got, m * n)?;
            ensure!(values == gpu.download_prefix(&want, m * n)?);
            ensure!(values.iter().all(|&x| f16::from_bits(x).is_finite()));
            ensure!(values.iter().any(|&x| x & 0x7fff != 0));
            if m == 33 {
                fallback_words += values.len();
            } else {
                matched += values.len();
            }
        }
        shapes.push(json!({
            "bits":bits, "input":k, "output":n,
            "fused_exact_words":matched, "dense_fallback_exact_words":fallback_words
        }));
    }
    Ok(json!({"passed":true,"shapes":shapes,"rows":[1,2,8,9,17,32,33]}))
}

#[test]
#[ignore = "requires one Meshify-admitted GPU and the original Qwen pack"]
fn fused_four_to_eight_bit_qwen_projections_match_fixed_dense() -> Result<()> {
    let result = run().unwrap_or_else(|error| {
        json!({
            "passed":false,
            "driver_status":error.downcast_ref::<cudarc::driver::DriverError>().map(|e| e.0 as u32),
            "native_status":error.chain().find_map(|e| {
                e.to_string().rsplit_once(" returned native status ")?.1.parse::<i32>().ok()
            }),
        })
    });
    let report = std::env::var_os("AMPWEAVE_QWEN_FIXED_PROJECTION_REPORT").context("report")?;
    let mut out = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(report)?;
    serde_json::to_writer_pretty(&mut out, &result)?;
    writeln!(out)?;
    ensure!(
        result["passed"] == true,
        "fused Qwen projection parity failed"
    );
    Ok(())
}
