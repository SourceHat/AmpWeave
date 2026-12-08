//! Exercise a whole GLM5 transformer layer with synthetic FP32 streams.
use ampweave_core::{ampweave::PAGE, glm5::Checkpoint};
use ampweave_cuda::native::{
    Gpu,
    glm5::{
        layer::{Layer, LayerState, Plan, Workspace},
        recurrent::Sequence,
        sparse,
    },
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::{
    env,
    io::{self, Read, Write},
    path::Path,
    time::Instant,
};

fn seq(rows: usize, slot: usize, reset: bool) -> Sequence {
    Sequence {
        rows: 0..rows,
        slot,
        reset,
        checkpoints: None,
    }
}

fn dist(a: &[f32], b: &[f32]) -> f64 {
    let (err, sig) = a.iter().zip(b).fold((0., 0.), |(err, sig), (&a, &b)| {
        (
            err + (f64::from(a) - f64::from(b)).powi(2),
            sig + f64::from(b).powi(2),
        )
    });
    (err / sig.max(1e-20)).sqrt()
}

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let [dir, layer, rows, trials] = args.as_slice() else {
        anyhow::bail!("expected MODEL LAYER ROWS TRIALS");
    };
    let (layer, rows, trials): (usize, usize, usize) =
        (layer.parse()?, rows.parse()?, trials.parse()?);
    ensure!(
        (1..=64).contains(&rows) && (1..=32).contains(&trials),
        "invalid layer probe arguments"
    );
    let uuid = env::var("CUDA_VISIBLE_DEVICES").context("Meshify GPU UUID is required")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one GPU UUID"
    );
    let pack = Checkpoint::open(Path::new(dir))?;
    let (hidden, width) = (
        pack.text.hidden_size,
        pack.text.hidden_size * pack.text.hc_mult,
    );
    let mut input = vec![0; rows * width * 4];
    io::stdin().read_exact(&mut input)?;
    ensure!(io::stdin().read(&mut [0])? == 0, "excess layer probe input");
    let input = input
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect::<Vec<_>>();
    let gpu = Gpu::open_ampweave(&uuid)?;
    let layer = Layer::load(&gpu, &pack, layer)?;
    drop(pack);
    let mut state = layer.state(&gpu, 2, PAGE, sparse::Precision::Fp16)?;
    let mut workspace = layer.workspace(&gpu, rows, true)?;
    let forward = |w: &mut Workspace, s: &mut LayerState, x: &mut CudaSlice<f32>, base, n, slot| {
        let reset = base == 0;
        match s {
            LayerState::Recurrent(_) => {
                layer.forward(&gpu, w, s, x, Plan::Recurrent(&[seq(n, slot, reset)]))
            }
            LayerState::Sparse(_) => {
                let plan = sparse::Batch::new(
                    &gpu,
                    PAGE,
                    &[sparse::Sequence {
                        pages: &[0],
                        base,
                        rows: n,
                        slot,
                        reset,
                    }],
                )?;
                layer.forward(&gpu, w, s, x, Plan::Sparse(&plan))
            }
        }
    };
    let mut times = Vec::new();
    let mut final_streams = gpu.upload(&input)?;
    for trial in 0..=trials {
        let mut streams = gpu.upload(&input)?;
        gpu.synchronize()?;
        let start = Instant::now();
        forward(&mut workspace, &mut state, &mut streams, 0, rows, 0)?;
        gpu.synchronize()?;
        if trial > 0 {
            times.push(start.elapsed().as_secs_f64() * 1000.);
        }
        final_streams = streams;
    }
    let answer = gpu.download(&final_streams)?;
    let mut head = gpu.zeros(rows * hidden)?;
    layer.collapse(&gpu, &final_streams, &mut head, rows)?;
    let head = gpu.download(&head)?;
    let split_rms = if rows > 2 {
        let n = (rows / 2).saturating_sub(1).max(1);
        let mut prefix = gpu.upload(&input[..n * width])?;
        forward(&mut workspace, &mut state, &mut prefix, 0, n, 0)?;
        let copied = if let LayerState::Recurrent(state) = &mut state {
            state.copy_slot(&gpu, 0, 1)?;
            true
        } else {
            false
        };
        let mut tail = gpu.upload(&input[n * width..])?;
        forward(&mut workspace, &mut state, &mut tail, n, rows - n, 0)?;
        let tail = gpu.download(&tail)?;
        if copied {
            let mut restored = gpu.upload(&input[n * width..])?;
            forward(&mut workspace, &mut state, &mut restored, n, rows - n, 1)?;
            ensure!(
                tail == gpu.download(&restored)?,
                "restoring layer state changed its output"
            );
        }
        dist(&[gpu.download(&prefix)?, tail].concat(), &answer)
    } else {
        0.
    };
    ensure!(
        answer.iter().chain(&head).all(|x| x.is_finite()) && split_rms <= 0.015,
        "layer split or numeric check failed: {split_rms}"
    );
    times.sort_by(f64::total_cmp);
    let mut out = io::stdout().lock();
    writeln!(out, "{} {}", times[times.len() / 2], split_rms)?;
    for x in answer.into_iter().chain(head) {
        out.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}
