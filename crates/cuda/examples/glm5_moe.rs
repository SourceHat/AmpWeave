//! Resident routed expert parity on synthetic activation rows.
use ampweave_core::{deepseek, flash_next::ExpertLayout, glm5::Checkpoint, model::WeightArchive};
use ampweave_cuda::native::{Gpu, glm5::moe::RoutedMlp};
use anyhow::{Context, Result, ensure};
use std::{
    env,
    io::{self, Read, Write},
    path::Path,
    time::Instant,
};

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let flash = args.first().is_some_and(|arg| arg == "--flash-next");
    let vision = args.first().is_some_and(|arg| arg == "--deepseek-vl");
    let deepseek = vision || args.first().is_some_and(|arg| arg == "--deepseek");
    let [dir, layer, trials, cases @ ..] = &args[usize::from(flash || deepseek)..] else {
        anyhow::bail!(
            "expected [--flash-next|--deepseek|--deepseek-vl] MODEL LAYER TRIALS ROWS..."
        );
    };
    let (layer, trials): (usize, usize) = (layer.parse()?, trials.parse()?);
    let cases = cases
        .iter()
        .map(|n| n.parse())
        .collect::<Result<Vec<usize>, _>>()?;
    let max_rows = cases
        .iter()
        .copied()
        .max()
        .context("no expert probe rows")?;
    ensure!(
        (1..=32).contains(&trials)
            && (1..=4096).contains(&max_rows)
            && cases.iter().all(|&n| n > 0),
        "invalid expert probe arguments"
    );
    let uuid = env::var("CUDA_VISIBLE_DEVICES").context("Meshify GPU UUID is required")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one GPU UUID"
    );
    let dir = Path::new(dir);
    let gpu = Gpu::open_ampweave(&uuid)?;
    let start = Instant::now();
    let (moe, hidden) = if flash {
        let spec = ExpertLayout::read(dir)?;
        ensure!(layer < spec.layers, "Flash Next expert layer outside trunk");
        let weights = WeightArchive::open(dir)?;
        let prefix = format!("model.language_model.layers.{layer}.mlp");
        (
            RoutedMlp::load_flash_next(&gpu, &weights, &prefix, spec)?,
            spec.hidden,
        )
    } else if deepseek {
        let spec = deepseek::ExpertLayout::open(dir)?;
        let weights = WeightArchive::open(dir)?;
        (
            RoutedMlp::load_deepseek(&gpu, &weights, layer, spec)?,
            spec.hidden,
        )
    } else {
        let pack = Checkpoint::open(dir)?;
        (RoutedMlp::load(&gpu, &pack, layer)?, pack.text.hidden_size)
    };
    gpu.synchronize()?;
    let load_ms = start.elapsed().as_secs_f64() * 1000.;
    let mut input = vec![0; max_rows * hidden * 2];
    io::stdin().read_exact(&mut input)?;
    ensure!(io::stdin().read(&mut [0])? == 0, "excess expert input");
    let input = input
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect::<Vec<_>>();
    let mut ws = moe.workspace(&gpu, max_rows)?;
    let x = gpu.upload(&input)?;
    let vision = vision
        .then(|| {
            let mask = (0..max_rows)
                .map(|row| u8::from(row % 2 == 0))
                .collect::<Vec<_>>();
            gpu.upload(&mask)
        })
        .transpose()?;
    let mut y = gpu.zeros(max_rows * hidden)?;
    let mut out = io::stdout().lock();
    writeln!(out, "{load_ms} {}", moe.expert_bytes())?;
    for rows in cases {
        moe.forward_with_vision(&gpu, &mut ws, &x, &mut y, rows, vision.as_ref())?;
        gpu.synchronize()?;
        let mut elapsed = Vec::with_capacity(trials);
        for _ in 0..trials {
            let t = Instant::now();
            moe.forward_with_vision(&gpu, &mut ws, &x, &mut y, rows, vision.as_ref())?;
            gpu.synchronize()?;
            elapsed.push(t.elapsed().as_secs_f64() * 1000.);
        }
        elapsed.sort_by(f64::total_cmp);
        let median = elapsed[trials / 2];
        let mut absdev = elapsed
            .iter()
            .map(|t| (t - median).abs())
            .collect::<Vec<_>>();
        absdev.sort_by(f64::total_cmp);
        let (ids, weights) = ws.inspect_routes(&gpu)?;
        let answer = gpu.download(&y)?;
        ensure!(
            ids.iter().all(|&id| id >= 0)
                && weights
                    .iter()
                    .chain(&answer[..rows * hidden])
                    .all(|&v| v.is_finite()),
            "invalid expert result"
        );
        writeln!(out, "{rows} {median} {}", absdev[trials / 2])?;
        for id in ids {
            out.write_all(&id.to_le_bytes())?;
        }
        for v in weights.iter().chain(&answer[..rows * hidden]) {
            out.write_all(&v.to_le_bytes())?;
        }
    }
    Ok(())
}
