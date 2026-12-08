//! Pipe synthetic FP32 residual rows through the checkpoint's native mixers.
use ampweave_core::model::WeightArchive;
use ampweave_cuda::native::{Gpu, flash_next::residual::Mixer};
use anyhow::{Result, ensure};
use serde_json::Value;
use std::{
    env,
    fs::File,
    io::{self, Read, Write},
    path::Path,
};

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let [dir, rows] = args.as_slice() else {
        anyhow::bail!("expected MODEL ROWS");
    };
    let rows = rows.parse::<usize>()?;
    ensure!((1..=256).contains(&rows), "invalid probe batch");
    let dir = Path::new(dir);
    let config: Value = serde_json::from_reader(File::open(dir.join("config.json"))?)?;
    let c = &config["text_config"];
    let h = c["hidden_size"].as_u64().unwrap_or(0) as usize;
    let streams = c["hc_count"].as_u64().unwrap_or(0) as usize;
    let eps = c["rms_norm_eps"].as_f64().unwrap_or(0.) as f32;
    ensure!(
        (1..=16384).contains(&h) && (1..=8).contains(&streams),
        "invalid probe shape"
    );
    let read = |count: usize| -> Result<Vec<f32>> {
        let mut bytes = vec![0; 4 * count];
        io::stdin().read_exact(&mut bytes)?;
        let words = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        ensure!(words.iter().all(|x| x.is_finite()), "invalid probe input");
        Ok(words)
    };
    let input = read(rows * h * streams)?;
    let update = read(rows * h)?;
    ensure!(io::stdin().read(&mut [0])? == 0, "excess probe input");
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one GPU UUID"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    let archive = WeightArchive::open(dir)?;
    let mut state = gpu.upload(&input)?;
    let update = gpu.upload(&update)?;
    let mut out = gpu.zeros(rows * h)?;
    let mut pipe = io::stdout().lock();
    for (prefix, inject) in [
        ("model.language_model.layers.0.attn_hyper_connection", true),
        ("model.language_model.hyper_connection_mixer", false),
    ] {
        let site = Mixer::load(&gpu, &archive, prefix, (h, streams, eps), inject)?;
        let mut work = site.workspace(&gpu, rows)?;
        let gate = site.mix(&gpu, &mut work, &state, &mut out, rows)?;
        ensure!(
            gate.is_some() == inject,
            "unexpected Flash Next residual gate"
        );
        for word in gpu.download(&out)? {
            pipe.write_all(&word.to_le_bytes())?;
        }
        if let Some(gate) = gate {
            gate.add(&gpu, &mut state, &update)?;
            for word in gpu.download(&state)? {
                pipe.write_all(&word.to_le_bytes())?;
            }
        }
    }
    Ok(())
}
