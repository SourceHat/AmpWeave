//! One resident recurrent block. Synthetic activations cross only the process pipes.
use ampweave_core::glm5::Checkpoint;
use ampweave_cuda::native::{
    Gpu,
    glm5::recurrent::{Block, Sequence},
    qwen_gdn::State,
};
use anyhow::{Context, Result, ensure};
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

fn relative_rms(got: &[f32], want: &[f32]) -> Result<f64> {
    ensure!(
        got.len() == want.len() && got.iter().chain(want).all(|x| x.is_finite()),
        "invalid numeric output"
    );
    let (mut error, mut signal) = (0., 0.);
    for (&a, &b) in got.iter().zip(want) {
        error += (f64::from(a) - f64::from(b)).powi(2);
        signal += f64::from(b).powi(2);
    }
    Ok((error / signal.max(1e-20)).sqrt())
}

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let [dir, layer, rows, mode, trials] = args.as_slice() else {
        anyhow::bail!("expected MODEL LAYER ROWS MODE TRIALS");
    };
    let (layer, rows, trials): (usize, usize, usize) =
        (layer.parse()?, rows.parse()?, trials.parse()?);
    ensure!(
        (1..=4096).contains(&rows)
            && (1..=32).contains(&trials)
            && matches!(mode.as_str(), "reference" | "direct"),
        "invalid GLM5 probe arguments"
    );
    let uuid = env::var("CUDA_VISIBLE_DEVICES").context("Meshify GPU UUID is required")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one Meshify-admitted GPU"
    );
    let pack = Checkpoint::open(Path::new(dir))?;
    let hidden = pack.text.hidden_size;
    let mut input = vec![0; rows * hidden * 2];
    io::stdin().read_exact(&mut input)?;
    ensure!(io::stdin().read(&mut [0])? == 0, "excess GLM5 probe input");
    let input = input
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect::<Vec<_>>();
    let gpu = Gpu::open_ampweave(&uuid)?;
    let block = Block::load(&gpu, &pack, layer)?;
    drop(pack);
    let mut state = block.state(&gpu, 5)?;
    let mut w = block.workspace(&gpu, rows, mode == "direct")?;
    let x = gpu.upload(&input)?;
    let mut y = gpu.zeros(rows * hidden)?;
    let plan = [seq(rows, 0, true)];
    block.forward(&gpu, &mut w, &mut state, &x, &mut y, &plan)?;
    gpu.synchronize()?;
    let mut times = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t = Instant::now();
        block.forward(&gpu, &mut w, &mut state, &x, &mut y, &plan)?;
        gpu.synchronize()?;
        times.push(t.elapsed().as_secs_f64() * 1000.);
    }
    times.sort_by(f64::total_cmp);
    let result = gpu.download(&y)?;
    let mut split_error = 0.;
    let mut mixed_error = 0.;
    let mut history_error = 0.;
    let exercised = rows >= 5;
    if exercised {
        let n = rows / 2;
        let prefix = gpu.upload(&input[..n * hidden])?;
        let suffix = gpu.upload(&input[n * hidden..])?;
        let mut run = |x: &_, state: &mut State, plan: &[Sequence]| -> Result<Vec<f32>> {
            block.forward(&gpu, &mut w, state, x, &mut y, plan)?;
            let mut values = gpu.download(&y)?;
            values.truncate(plan.last().unwrap().rows.end * hidden);
            Ok(values)
        };
        let first = run(&prefix, &mut state, &[seq(n, 0, true)])?;
        state.copy_slot(&gpu, 0, 1)?;
        let second = run(&suffix, &mut state, &[seq(rows - n, 0, false)])?;
        let restored = run(&suffix, &mut state, &[seq(rows - n, 1, false)])?;
        ensure!(
            second == restored,
            "copied recurrent state changed the replay"
        );
        split_error = relative_rms(&[first.clone(), second].concat(), &result)?;

        let independent = run(&suffix, &mut state, &[seq(rows - n, 1, true)])?;
        let mixed = run(
            &x,
            &mut state,
            &[
                seq(n, 0, true),
                Sequence {
                    rows: n..rows,
                    slot: 1,
                    reset: true,
                    checkpoints: None,
                },
            ],
        )?;
        mixed_error = relative_rms(&mixed, &[first, independent].concat())?;

        let verify = gpu.upload(&input[..4 * hidden])?;
        let tail = gpu.upload(&input[2 * hidden..4 * hidden])?;
        let drafted = run(
            &verify,
            &mut state,
            &[Sequence {
                checkpoints: Some(1),
                ..seq(4, 0, true)
            }],
        )?;
        state.copy_slot(&gpu, 2, 4)?;
        let accepted = run(&tail, &mut state, &[seq(2, 4, false)])?;
        history_error = relative_rms(&accepted, &drafted[2 * hidden..])?;
        ensure!(
            split_error <= 0.015 && mixed_error <= 0.015 && history_error <= 0.015,
            "KDA state agreement failed: {split_error:.6} {mixed_error:.6} {history_error:.6}"
        );
    }
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "{} {} {} {} {}",
        times[times.len() / 2],
        split_error,
        mixed_error,
        history_error,
        u8::from(exercised)
    )?;
    for v in result {
        out.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}
