use super::*;
use ampweave_core::{flash_next::DecoderLayout, qwen_hybrid::TEXT as QWEN_TEXT};
use half::f16;
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, path::PathBuf};

fn probe() -> Result<Value> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    let dir = PathBuf::from(std::env::var_os("AMPWEAVE_QWEN4_MOE_MODEL").context("model")?);
    let layout = DecoderLayout::read(&dir)?;
    let archive = WeightArchive::open(&dir)?;
    let gpu = Gpu::open_ampweave(&uuid)?;
    let t = layout.experts;
    let (hidden, middle, top) = (t.hidden, t.width, t.top);
    ensure!((hidden, middle, top) == (2560, 640, 10));
    let subset = [0, 17, 35, 79, 103, 137, 221, 260, 321, 364, 401, 511];
    let mut banks = Vec::new();
    for (axis, name) in GLM_KEYS.into_iter().enumerate() {
        let (input, output) = if axis == 2 {
            (middle, hidden)
        } else {
            (hidden, middle)
        };
        let key = |expert| format!("{QWEN_TEXT}.layers.0.mlp.experts.{expert}.{name}");
        let spec = LinearSpec::inspect(&archive, &key(subset[0]), input, output)?;
        ensure!(
            spec.tile_words == 96 && spec.codebook == Codebook::Mul1,
            "expected 6-bit Mul1 experts"
        );
        let mut fields = [Vec::new(), Vec::new(), Vec::new()];
        for expert in subset {
            for (data, suffix) in fields.iter_mut().zip(["trellis", "suh", "svh"]) {
                data.extend(archive.read_u16(&format!("{}.{suffix}", key(expert)))?);
            }
        }
        banks.push(Bank {
            spec,
            packed: gpu.upload(&fields[0])?,
            input_scale: gpu.upload(&fields[1])?,
            output_scale: gpu.upload(&fields[2])?,
        });
    }
    let raw_banks = banks.iter().map(|bank| bank.view(&gpu)).collect::<Vec<_>>();
    let timing = std::env::var_os("AMPWEAVE_QWEN4_MOE_TIMING").is_some();
    let mut cases = Vec::new();
    for (rows, seed, holes) in [
        (1, 3, false),
        (1, 7, false),
        (1, 11, true),
        (2, 13, false),
        (6, 21, false),
    ] {
        let shape = Shape {
            rows: rows as i32,
            experts: subset.len() as i32,
            hidden: hidden as i32,
            intermediate: middle as i32,
            top: top as i32,
            limit: 0.,
        };
        let x = gpu.upload(
            &(0..rows * hidden)
                .map(|i| {
                    f16::from_f32(
                        ((i * 73 + (i / hidden) * 289 + seed * 17) % 1021) as f32 / 512. - 1.,
                    )
                    .to_bits()
                })
                .collect::<Vec<_>>(),
        )?;
        let ids = gpu.upload(
            &(0..rows * top)
                .map(|i| {
                    if holes && (i == 1 || i == 7) {
                        -1
                    } else {
                        ((i * 7 + seed + i / top) % subset.len()) as i32
                    }
                })
                .collect::<Vec<_>>(),
        )?;
        let weights = gpu.upload(
            &(0..rows * top)
                .map(|i| (top - i % top) as f32 / 55.)
                .collect::<Vec<_>>(),
        )?;
        let shared = gpu.upload(
            &(0..rows * hidden)
                .map(|i| ((i * 5 % 257) as f32 - 128.) / 4096.)
                .collect::<Vec<_>>(),
        )?;
        let gates = gpu.upload(&vec![0.125f32; rows])?;
        let mut out = gpu.zeros(rows * hidden)?;
        let mut work = gpu.zeros::<u8>(shape.workspace_bytes())?;
        let bytes = work.len();
        let run = |paired, out: &mut CudaSlice<f32>, work: &mut CudaSlice<u8>| -> Result<()> {
            gpu.stream.memcpy_dtod(&shared, out)?;
            status(
                unsafe {
                    ampweave_exl3_moe_variant(
                        gpu.raw(),
                        raw_banks.as_ptr(),
                        &shape,
                        gpu.read(&x),
                        gpu.read(&ids),
                        gpu.read(&weights),
                        gpu.read(&gates),
                        gpu.write(out),
                        gpu.write(work),
                        bytes,
                        paired,
                    )
                },
                "Flash Next paired expert projections",
            )
        };
        run(0, &mut out, &mut work)?;
        let before = gpu.download(&out)?;
        run(1, &mut out, &mut work)?;
        let after = gpu.download(&out)?;
        ensure!(
            before
                .iter()
                .zip(&after)
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
            "Qwen4 paired projections changed a result at width {rows}"
        );
        let mut triples = Vec::new();
        if timing && !holes {
            for _ in 0..6 {
                let mut sample = [0.; 3];
                for (i, mode) in [0, 1, 0].into_iter().enumerate() {
                    run(mode, &mut out, &mut work)?;
                    sample[i] = gpu.elapsed_ms(|| {
                        for _ in 0..24 {
                            run(mode, &mut out, &mut work)?;
                        }
                        Ok(())
                    })? * 1000.
                        / 24.;
                }
                triples.push(sample);
            }
        }
        cases.push(json!({"rows":rows,"seed":seed,"missing_experts":holes,"words":before.len(),"triplets_us":triples}));
    }
    Ok(
        json!({"passed":true,"mode":if timing { "timing" } else { "parity" },
              "source_layer":0,"hidden":hidden,"expert_width":middle,"experts_loaded":subset.len(),"cases":cases}),
    )
}

#[test]
#[ignore = "requires one admitted GPU and original Qwen4 expert weights"]
fn paired_six_bit_gate_and_up_match_separate_projections() -> Result<()> {
    let result = probe().unwrap_or_else(|error| {
        json!({
            "passed":false,
            "failure_site":error.to_string(),
            "driver_status":error.downcast_ref::<cudarc::driver::DriverError>().map(|e| e.0 as u32),
        })
    });
    let report = std::env::var_os("AMPWEAVE_QWEN4_MOE_REPORT").context("report path")?;
    let mut out = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(report)?;
    serde_json::to_writer_pretty(&mut out, &result)?;
    writeln!(out)?;
    ensure!(result["passed"] == true, "Qwen4 paired projections failed");
    Ok(())
}
