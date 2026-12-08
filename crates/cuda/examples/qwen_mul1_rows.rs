//! Compare packed FP16 batches with singleton projections and dense GEMM.
use ampweave_core::{exl3::LinearSpec, model::WeightArchive};
use ampweave_cuda::native::{Gpu, exl3::PackedLinear};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use half::f16;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    fs::{File, OpenOptions},
    io::Write,
    path::Path,
    time::Instant,
};

const MAX_ROWS: usize = 8;

#[derive(Deserialize)]
struct Fixture {
    revision: String,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    input: usize,
    output: usize,
    tile_words: usize,
}

fn timed(gpu: &Gpu, mut run: impl FnMut() -> Result<()>) -> Result<f64> {
    const STEPS: usize = 8;
    gpu.synchronize()?;
    let start = Instant::now();
    for _ in 0..STEPS {
        run()?;
    }
    gpu.synchronize()?;
    Ok(start.elapsed().as_secs_f64() * 1e3 / STEPS as f64)
}

fn compare(gpu: &Gpu, weights: &WeightArchive, case: &Case, timing: bool) -> Result<Value> {
    let (k, n) = (case.input, case.output);
    let spec = LinearSpec::inspect(weights, &case.name, k, n)?;
    ensure!(spec.tile_words == case.tile_words && PackedLinear::supports_mul1(spec));
    let weight = PackedLinear::load(gpu, weights, &case.name, k, n)?;
    let fixture: Vec<_> = (0..MAX_ROWS * k)
        .map(|i| {
            let word = (i as u32 + 1).wrapping_mul(0x9e37_79b9);
            f16::from_f32(((word ^ word.rotate_left(13)) >> 21) as f32 / 1024. - 1.).to_bits()
        })
        .collect();
    let input = gpu.upload(&fixture)?;
    let mut scratch = gpu.zeros(k * n)?;
    let mut partial = gpu.zeros((k / 128) * n)?;
    let mut scalar = gpu.zeros(n)?;
    let mut packed = gpu.zeros(MAX_ROWS * n)?;
    let mut dense = gpu.zeros(MAX_ROWS * n)?;
    let mut expected = Vec::new();
    for row in fixture.chunks_exact(k) {
        let row = gpu.upload(row)?;
        ensure!(weight.try_decode(gpu, &row, &mut scalar, &mut partial)?);
        expected.extend(gpu.download(&scalar)?);
    }
    let mut reports = Vec::new();
    for rows in 1..=MAX_ROWS {
        let project = |mem: &mut CudaSlice<u16>, out: &mut CudaSlice<u16>| -> Result<()> {
            // The expanded matrix is dead whenever the packed path runs.
            let mut partial = unsafe { mem.transmute_mut::<f32>(weight.score_workspace(rows)) }
                .context("projection workspace is too small")?;
            weight.project_mul1(gpu, &input, out, &mut partial, rows)
        };
        let control = |mem: &mut CudaSlice<u16>, out: &mut CudaSlice<u16>| -> Result<()> {
            weight.reconstruct(gpu, mem, 0..n)?;
            gpu.gemm(&input, mem, out, (rows, k, n), true, false)
        };
        project(&mut scratch, &mut packed)?;
        let output = gpu.download_view(&packed.slice(..rows * n))?;
        ensure!(
            output == expected[..rows * n],
            "batched FP16 differs from singleton"
        );
        control(&mut scratch, &mut dense)?;
        let reference = gpu.download_view(&dense.slice(..rows * n))?;
        let (mut square, mut norm, mut differing) = (0., 0., 0);
        for (&got, &want) in output.iter().zip(&reference) {
            let a = f16::from_bits(got).to_f64();
            let b = f16::from_bits(want).to_f64();
            ensure!(a.is_finite() && b.is_finite(), "nonfinite projection");
            differing += usize::from(got != want);
            square += (a - b) * (a - b);
            norm += b * b;
        }
        ensure!(norm > 0.0, "empty projection");
        let relative_rms = (square / norm).sqrt();
        ensure!(relative_rms < 0.001, "batched FP16 differs from dense GEMM");
        let mut samples = Vec::new();
        if timing && [2, 4, 8].contains(&rows) {
            for _ in 0..6 {
                let a = timed(gpu, || control(&mut scratch, &mut dense))?;
                let b = timed(gpu, || project(&mut scratch, &mut packed))?;
                let c = timed(gpu, || control(&mut scratch, &mut dense))?;
                samples.push([a, b, c]);
            }
        }
        reports.push(json!({
            "rows":rows,"matched_singleton_values": output.len(),
            "different_dense_words": differing,"relative_rms_vs_dense":relative_rms,
            "samples_ms":samples
        }));
    }
    Ok(json!({
        "input":k,"output":n,"tile_words":spec.tile_words,"widths":reports
    }))
}

fn run(root: &Path, timing: bool, phase: &mut &'static str) -> Result<Value> {
    *phase = "open_fixture";
    let fixture: Fixture = serde_json::from_reader(File::open(root.join("fixture.json"))?)?;
    ensure!(fixture.cases.len() == 4);
    let weights = WeightArchive::open(root)?;
    *phase = "open_device";
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    let gpu = Gpu::open_ampweave(&uuid)?;
    let mut cases = Vec::new();
    for case in &fixture.cases {
        *phase = match case.tile_words {
            80 => "mul1_5bit",
            96 => "mul1_6bit",
            112 => "mul1_7bit",
            128 => "mul1_8bit",
            _ => "unexpected_projection",
        };
        cases.push(compare(&gpu, &weights, case, timing)?);
    }
    Ok(json!({"passed":true,"revision":fixture.revision,"timing_claim":timing,"cases":cases}))
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    ensure!(args.len() == 3 && (args[2] == "parity" || args[2] == "timing"));
    let mut phase = "configure";
    let result = run(Path::new(&args[0]), args[2] == "timing", &mut phase)
        .unwrap_or_else(|error| {
            let driver_status = error.downcast_ref::<cudarc::driver::DriverError>().map(|e| e.0 as u32);
            let native_status = error.chain().find_map(|cause| {
                let text = cause.to_string();
                text.rsplit_once(" returned native status ")?.1.parse::<i32>().ok()
            });
            json!({"passed":false,"failure_site":phase,"driver_status":driver_status,"native_status":native_status})
        });
    let mut report = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[1])?;
    serde_json::to_writer_pretty(&mut report, &result)?;
    writeln!(report)?;
    ensure!(
        result["passed"] == true,
        "packed projection comparison failed"
    );
    Ok(())
}
