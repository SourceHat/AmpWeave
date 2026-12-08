//! Exercise the actual packed global and sliding-window attention layers.
//! Reference activations arrive in memory; emit only comparisons.
use ampweave_core::mimo::Checkpoint;
use ampweave_cuda::native::{
    Gpu,
    inkling_q8::PageTable,
    mimo_attention::{Block, BlockWorkspace, Sequence},
};
use anyhow::{Context, Result, ensure};
use std::{
    io::{self, Read},
    path::PathBuf,
    time::Instant,
};

const PREFILL: usize = 256;
const TOKENS: usize = 260;
const POOL: usize = 1024;

fn read<const N: usize, T>(
    input: &mut impl Read,
    count: usize,
    decode: impl Fn([u8; N]) -> T,
) -> Result<Vec<T>> {
    let mut raw = vec![0u8; N * count];
    input
        .read_exact(&mut raw)
        .context("short MiMo reference fixture")?;
    Ok(raw
        .chunks_exact(N)
        .map(|bytes| decode(bytes.try_into().unwrap()))
        .collect())
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let root = PathBuf::from(args.next().context("missing MiMo checkpoint")?);
    let packed = match args.next() {
        None => false,
        Some(flag) if flag == "--packed-decode" => true,
        _ => anyhow::bail!("unexpected MiMo comparison option"),
    };
    ensure!(args.next().is_none(), "unexpected MiMo comparison option");
    let segments: &[usize] = if packed {
        &[PREFILL, 2, 1, 1]
    } else {
        &[PREFILL, 2, 2]
    };
    let ids = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        ids.starts_with("GPU-") && !ids.contains(','),
        "one admitted GPU UUID required"
    );
    let gpu = Gpu::open_ampweave(&ids)?;
    gpu.full_precision_reduction(true)?;
    let pack = Checkpoint::open(&root)?;
    let width = pack.layout.hidden_size;
    ensure!(
        pack.layout.text.first().is_some_and(|x| x.window.is_none())
            && pack
                .layout
                .text
                .get(1)
                .is_some_and(|x| x.window == Some(128)),
        "expected a global layer and a 128-token local layer"
    );
    let pages = PageTable::new(&gpu, &[2, 0], POOL)?;
    let mut fixture = io::stdin().lock();
    let mut cases = Vec::new();
    for layer in [0, 1] {
        let inputs = read(&mut fixture, TOKENS * width, u16::from_le_bytes)?;
        let expected = read(&mut fixture, TOKENS * width, f32::from_le_bytes)?;
        let block = Block::load(&gpu, &pack, layer)?;
        let mut workspace = block.workspace(&gpu, PREFILL)?;
        let mut fast = packed
            .then(|| block.workspace_with_packed_decode(&gpu, PREFILL, true))
            .transpose()?;
        let mut cache = block.cache(&gpu, POOL)?;
        let mut y = gpu.zeros(PREFILL * width)?;
        let mut start = 0;
        let mut chunks = Vec::new();
        for &rows in segments {
            let end = start + rows;
            let x = gpu.upload(&inputs[start * width..end * width])?;
            let mut step = |work: &mut BlockWorkspace, commit| {
                block
                    .begin(
                        &gpu,
                        work,
                        &mut cache,
                        &x,
                        Sequence {
                            rows: 0..rows,
                            base: start,
                            pages: (layer == 0).then_some(&pages),
                        },
                        &mut y,
                    )?
                    .commit(commit)
            };
            let mut timing = String::new();
            if let Some(fast) = &mut fast
                && rows <= 2
            {
                let mut bench = |w: &mut BlockWorkspace| -> Result<Vec<f64>> {
                    step(w, 0)?;
                    gpu.synchronize()?;
                    (0..6)
                        .map(|_| {
                            let then = Instant::now();
                            step(w, 0)?;
                            gpu.synchronize()?;
                            Ok(then.elapsed().as_secs_f64() * 1000.)
                        })
                        .collect()
                };
                let before = bench(&mut workspace)?;
                let candidate = bench(fast)?;
                let after = bench(&mut workspace)?;
                timing = format!(
                    r#","decode_ms":{{"control_before":{before:?},"packed":{candidate:?},"control_after":{after:?}}}"#,
                );
            }
            step(fast.as_mut().unwrap_or(&mut workspace), rows)?;
            let got = gpu.download(&y)?;
            let gold = &expected[start * width..end * width];
            let mut relative_rms = 0f64;
            let mut max_relative_rms = 0f64;
            let mut norm = 0f64;
            for (a, b) in got.chunks_exact(width).zip(gold.chunks_exact(width)) {
                let (mut err, mut scale) = (0f64, 0f64);
                for (&a, &b) in a.iter().zip(b) {
                    ensure!(
                        a.is_finite() && b.is_finite(),
                        "non-finite MiMo layer output"
                    );
                    err += (f64::from(a) - f64::from(b)).powi(2);
                    scale += f64::from(b).powi(2);
                }
                relative_rms += err;
                norm += scale;
                max_relative_rms = max_relative_rms.max((err / scale.max(1e-20)).sqrt());
            }
            relative_rms = (relative_rms / norm.max(1e-20)).sqrt();
            chunks.push(format!(r#"{{"base":{start},"rows":{rows},"relative_rms":{relative_rms},"max_row_rms":{max_relative_rms}{timing}}}"#));
            start = end;
        }
        cases.push(format!(
            r#"{{"layer":{layer},"chunks":[{}]}}"#,
            chunks.join(",")
        ));
    }
    ensure!(
        fixture.read(&mut [0u8; 1])? == 0,
        "unexpected MiMo reference data"
    );
    println!(r#"{{"cases":[{}]}}"#, cases.join(","));
    Ok(())
}
