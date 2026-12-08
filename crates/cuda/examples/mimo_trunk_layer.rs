//! Compare complete dense, routed, and scaled MiMo blocks to the incumbent.
use ampweave_core::mimo::Checkpoint;
use ampweave_cuda::native::{Gpu, inkling_q8::PageTable, mimo::Layer, mimo_attention::Sequence};
use anyhow::{Context, Result, ensure};
use std::{
    collections::HashSet,
    io::{self, Read},
    path::PathBuf,
};

const PREFILL: usize = 256;
const TOKENS: usize = 260;
const POOL: usize = 1024;

fn read_f32(input: &mut impl Read, count: usize) -> Result<Vec<f32>> {
    let mut bytes = vec![0; count * 4];
    input
        .read_exact(&mut bytes)
        .context("short MiMo layer reference")?;
    Ok(bytes
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect())
}

fn compare(got: &[f32], expected: &[f32], input: &[f32], width: usize) -> Result<(f64, f64)> {
    ensure!(
        got.len() == input.len() && got.len() == expected.len(),
        "wrong MiMo output size"
    );
    let (mut delta, mut errors, mut maximum) = (0.0f64, 0.0f64, 0.0f64);
    for row in (0..got.len()).step_by(width) {
        let (mut err, mut norm) = (0.0f64, 0.0f64);
        for i in row..row + width {
            let (a, b, x) = (
                f64::from(got[i]),
                f64::from(expected[i]),
                f64::from(input[i]),
            );
            ensure!(
                a.is_finite() && b.is_finite() && x.is_finite(),
                "non-finite MiMo layer value"
            );
            err += (a - b).powi(2);
            norm += b * b;
            delta += (b - x).powi(2);
        }
        errors += err;
        maximum = maximum.max((err / norm.max(1e-24)).sqrt());
    }
    Ok((maximum, (errors / delta.max(1e-24)).sqrt()))
}

fn main() -> Result<()> {
    let dir = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .context("missing MiMo checkpoint")?,
    );
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "one admitted GPU UUID required"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    gpu.full_precision_reduction(true)?;
    let pack = Checkpoint::open(&dir)?;
    let width = pack.layout.hidden_size;
    let pages = PageTable::new(&gpu, &[2, 0], POOL)?;
    let mut fixture = io::stdin().lock();
    let mut cases = Vec::new();
    for index in [0, 1, 47] {
        let shape = pack
            .layout
            .text
            .get(index)
            .context("missing MiMo fixture layer")?;
        let input = read_f32(&mut fixture, TOKENS * width)?;
        let expected = read_f32(&mut fixture, TOKENS * width)?;
        let layer = Layer::load(&gpu, &pack, index)?;
        let mut workspace = layer.workspace(&gpu, PREFILL, false)?;
        let mut cache = layer.cache(&gpu, POOL)?;
        let mut base = 0;
        let mut chunks = Vec::new();
        for rows in [PREFILL, 2, 1, 1] {
            let span = base * width..(base + rows) * width;
            let mut x = gpu.upload(&input[span.clone()])?;
            layer.forward(
                &gpu,
                &mut workspace,
                &mut cache,
                Sequence {
                    rows: 0..rows,
                    base,
                    pages: shape.window.is_none().then_some(&pages),
                },
                &mut x,
            )?;
            let actual = gpu.download(&x)?;
            let nonfinite = [&actual[..], &expected[span.clone()], &input[span.clone()]]
                .map(|v| v.iter().filter(|x| !x.is_finite()).count());
            let (max_row_rms, delta_rms) = if nonfinite == [0; 3] {
                let (a, b) = compare(&actual, &expected[span.clone()], &input[span], width)?;
                (a.to_string(), b.to_string())
            } else {
                ("null".into(), "null".into())
            };
            let routes_valid = match workspace.inspect_routes(&gpu)? {
                None => shape.experts == 0,
                Some((ids, weights)) => {
                    let top = pack.layout.experts_per_token;
                    let expected_scale = pack.layout.routed_scale * shape.routed_scale_multiplier;
                    ids.len() == rows * top
                        && weights.len() == rows * top
                        && ids.chunks_exact(top).zip(weights.chunks_exact(top)).all(
                            |(picked, scale)| {
                                picked
                                    .iter()
                                    .all(|&i| i >= 0 && (i as usize) < shape.experts)
                                    && picked.iter().collect::<HashSet<_>>().len() == top
                                    && scale.iter().all(|&s| s.is_finite() && s > 0.)
                                    && (scale.iter().sum::<f32>() - expected_scale).abs()
                                        <= expected_scale * 1e-5
                            },
                        )
                }
            };
            chunks.push(format!(
                r#"{{"base":{base},"rows":{rows},"max_row_rms":{max_row_rms},"delta_rms":{delta_rms},"routes_valid":{routes_valid},"nonfinite_native":{},"nonfinite_reference":{},"nonfinite_input":{}}}"#,
                nonfinite[0], nonfinite[1], nonfinite[2],
            ));
            base += rows;
        }
        cases.push(format!(
            r#"{{"layer":{index},"chunks":[{}]}}"#,
            chunks.join(",")
        ));
    }
    ensure!(
        fixture.read(&mut [0u8; 1])? == 0,
        "extra MiMo layer reference data"
    );
    println!(r#"{{"cases":[{}]}}"#, cases.join(","));
    Ok(())
}
