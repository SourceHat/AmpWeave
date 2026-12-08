use super::*;
use ampweave_core::{flash_next::DecoderLayout, qwen_hybrid::TEXT};
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, path::Path};

fn fixture() -> Result<(Gpu, WeightArchive, DecoderLayout)> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        std::env::var_os("MESHIFY_JOB_ID").is_some()
            && uuid.starts_with("GPU-")
            && !uuid.contains(',')
    );
    let dir = std::env::var_os("AMPWEAVE_QWEN4_WIDE_MODEL").context("model directory")?;
    let dir = Path::new(&dir);
    let layout = DecoderLayout::read(dir)?;
    ensure!(layout.is_qwen4_moe());
    let archive = layout.open_weights(dir)?;
    let mut gpu = Gpu::open_ampweave(&uuid)?;
    gpu.set_stable_fp16_matmul(true);
    Ok((gpu, archive, layout))
}

fn probe() -> Result<Value> {
    let (mut gpu, archive, layout) = fixture()?;
    let text = &layout.text;
    let h = text.hidden_size;
    let prefill = std::env::var_os("AMPWEAVE_QWEN4_WIDE_PREFILL").is_some();
    let prefill_rows = &[33, 34, 46, 63, 64, 65, 128, 256, 512, 513, 1024, 2048, 4096][..];
    let mut results = Vec::new();
    for (label, key, k, n, rows) in [
        (
            "gdn_qkv",
            format!("{TEXT}.layers.0.linear_attn.in_proj_qkv"),
            h,
            text.conv_width(),
            &[1, 3, 12, 17, 32][..],
        ),
        (
            "gdn_z",
            format!("{TEXT}.layers.0.linear_attn.in_proj_z"),
            h,
            text.linear_v_width(),
            &[1, 3, 12][..],
        ),
        (
            "gdn_out",
            format!("{TEXT}.layers.0.linear_attn.out_proj"),
            text.linear_v_width(),
            h,
            &[1, 3, 12][..],
        ),
        (
            "mixed_up",
            format!("{TEXT}.hyper_connection_mixer.input_mix_weight_up"),
            256,
            h * layout.streams,
            &[1, 3, 12][..],
        ),
        (
            "vocabulary",
            "lm_head".to_owned(),
            h,
            text.vocab_size,
            &[1, 2, 4][..],
        ),
    ] {
        if prefill && label == "vocabulary" {
            continue;
        }
        let rows = if prefill { prefill_rows } else { rows };
        let stage = gpu.staging_scope();
        let projection = Matrix::dense_tensor(&gpu, &archive, &format!("{key}.weight"), k, n)?;
        stage.finish()?;
        let Storage::Dense(w) = projection.data else {
            unreachable!()
        };
        for &m in rows {
            let x = gpu.upload(
                &(0..k * m)
                    .map(|i| {
                        f16::from_f32(((i * 37 + (i / k) * 17) % 193) as f32 / 128. - 0.75)
                            .to_bits()
                    })
                    .collect::<Vec<_>>(),
            )?;
            let mut y = gpu.zeros::<f32>(m * n)?;
            let mut half = gpu.zeros::<u16>(m * n)?;
            let compare = |gpu: &mut Gpu,
                           enabled,
                           y: &mut CudaSlice<f32>,
                           half: &mut CudaSlice<u16>|
             -> Result<_> {
                gpu.use_fp16_wide_prefetch = enabled;
                gpu.use_fp16_wide_prefill = enabled;
                gpu.gemm(&x, &w, y, (m, k, n), true, true)?;
                gpu.gemm(&x, &w, half, (m, k, n), true, true)?;
                Ok((gpu.download(y)?, gpu.download(half)?))
            };
            let (control, control_half) = compare(&mut gpu, false, &mut y, &mut half)?;
            let (candidate, candidate_half) = compare(&mut gpu, true, &mut y, &mut half)?;
            let changed = control
                .iter()
                .zip(&candidate)
                .filter(|(a, b)| !a.is_finite() || a.to_bits() != b.to_bits())
                .count();
            let changed_half = control_half
                .iter()
                .zip(&candidate_half)
                .filter(|(a, b)| a != b)
                .count();
            let mut timing = |enabled| -> Result<f64> {
                gpu.use_fp16_wide_prefetch = enabled;
                gpu.use_fp16_wide_prefill = enabled;
                const REPS: usize = 5;
                Ok(gpu.elapsed_ms(|| {
                    for _ in 0..REPS {
                        if label == "vocabulary" || label == "mixed_up" {
                            gpu.gemm(&x, &w, &mut y, (m, k, n), true, true)?;
                        } else {
                            gpu.gemm(&x, &w, &mut half, (m, k, n), true, true)?;
                        }
                    }
                    Ok(())
                })? / REPS as f64)
            };
            let mut samples = Vec::new();
            for _ in 0..6 {
                samples.push([timing(false)?, timing(true)?, timing(false)?]);
            }
            results.push(json!({"geometry":label,"rows":m,"input":k,"columns":n,
                "score_words":m*n,"changed_f32_words":changed,"changed_f16_words":changed_half,
                "bracketed_ms":samples}));
        }
    }
    let passed = results
        .iter()
        .all(|c| c["changed_f32_words"] == 0 && c["changed_f16_words"] == 0);
    Ok(json!({"passed":passed,"prefill":prefill,"cases":results}))
}

#[test]
#[ignore = "requires a managed CUDA card and original Qwen4 matrices"]
fn wide_qwen4_async_staging_preserves_score_words() -> Result<()> {
    record(probe)
}

fn batched_head() -> Result<Value> {
    let (mut gpu, archive, layout) = fixture()?;
    gpu.use_fp16_wide_prefetch = true;
    let (k, n) = (layout.text.hidden_size, layout.text.vocab_size);
    let stage = gpu.staging_scope();
    let head = Matrix::dense_tensor(&gpu, &archive, "lm_head.weight", k, n)?;
    stage.finish()?;
    let Storage::Dense(w) = head.data else {
        unreachable!()
    };
    let x = gpu.upload(
        &(0..32 * k)
            .map(|i| f16::from_f32(((37 * i + 29 * (i / k)) % 251) as f32 / 128.0 - 0.75).to_bits())
            .collect::<Vec<_>>(),
    )?;
    let mut small_x = gpu.zeros::<u16>(4 * k)?;
    let mut small_y = gpu.zeros::<f32>(4 * n)?;
    let mut wide_y = gpu.zeros::<f32>(32 * n)?;
    let mut cases = Vec::new();
    for rows in [12, 20, 32] {
        gpu.gemm(&x, &w, &mut wide_y, (rows, k, n), true, true)?;
        let all = gpu.download_prefix(&wide_y, rows * n)?;
        let mut changed = 0;
        for first in (0..rows).step_by(4) {
            gpu.stream
                .memcpy_dtod(&x.slice(first * k..(first + 4) * k), &mut small_x)?;
            gpu.gemm(&small_x, &w, &mut small_y, (4, k, n), true, true)?;
            let expected = gpu.download(&small_y)?;
            changed += expected
                .iter()
                .zip(&all[first * n..(first + 4) * n])
                .filter(|(a, b)| !a.is_finite() || a.to_bits() != b.to_bits())
                .count();
        }
        cases.push(json!({"rows":rows,"score_words":rows*n,"changed":changed}));
    }
    Ok(json!({"passed":cases.iter().all(|c|c["changed"] == 0),"cases":cases}))
}

#[test]
#[ignore = "requires a managed CUDA card and an original Qwen4 vocabulary head"]
fn batched_qwen4_vocabulary_matches_four_row_panels() -> Result<()> {
    record(batched_head)
}

fn record(probe: impl FnOnce() -> Result<Value>) -> Result<()> {
    let report = std::env::var_os("AMPWEAVE_QWEN4_WIDE_REPORT").context("report file")?;
    let result =
        probe().unwrap_or_else(|err| json!({"passed":false,"failure_site":format!("{err:#}")}));
    let mut out = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(report)?;
    serde_json::to_writer_pretty(&mut out, &result)?;
    writeln!(out)?;
    ensure!(
        result["passed"] == true,
        "Qwen4 wide projection comparison failed"
    );
    Ok(())
}
