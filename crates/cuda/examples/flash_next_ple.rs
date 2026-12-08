//! Exercise checkpoint PLE with causal chunks and restored recurrent history.
use ampweave_core::{flash_next::NgramTable, model::WeightArchive};
use ampweave_cuda::native::{Gpu, flash_next::ple::Ple};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{
    env,
    fs::File,
    io::{self, Read, Write},
    path::Path,
};

fn main() -> Result<()> {
    const ROWS: usize = 51;
    let dir = env::args_os()
        .nth(1)
        .context("expected Flash Next checkpoint")?;
    let dir = Path::new(&dir);
    let config: Value = serde_json::from_reader(File::open(dir.join("config.json"))?)?;
    let c = &config["text_config"];
    let num = |name| c[name].as_u64().context("missing PLE probe dimension");
    let h = usize::try_from(num("hidden_size")?)?;
    let streams = usize::try_from(num("hc_count")?)?;
    let taps = usize::try_from(num("ple_conv_kernel_size")?)?;
    let eos = u32::try_from(num("eos_token_id")?)?;
    let eps = c["rms_norm_eps"].as_f64().context("missing RMS epsilon")? as f32;
    ensure!(
        (1..=16384).contains(&h) && (1..=8).contains(&streams),
        "invalid PLE shape"
    );
    let width = h * streams;
    let mut raw = vec![0; 4 * ROWS * width];
    io::stdin().read_exact(&mut raw)?;
    ensure!(io::stdin().read(&mut [0])? == 0, "excess PLE probe data");
    let input = raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect::<Vec<_>>();
    ensure!(
        input.iter().all(|x| x.is_finite()),
        "non-finite PLE probe data"
    );
    let tokens: Vec<u32> = (0..ROWS)
        .map(|i| {
            if i == 11 || i == 28 {
                eos
            } else {
                100 + (i as u32 * 45 % 209)
            }
        })
        .collect();
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one GPU UUID"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    let a = WeightArchive::open(dir)?;
    let ple = Ple::load(&gpu, &a, NgramTable::open(dir)?, (h, streams, taps, eps))?;
    let mut w = ple.workspace(&gpu, ROWS)?;
    let mut history = ple.history_with_rewind(&gpu, 2)?;
    let mut saved = ple.history_with_rewind(&gpu, 2)?;
    let mut control = ple.history_with_rewind(&gpu, 2)?;
    let mut x = gpu.upload(&input)?;
    let embed = ple.embeddings(&gpu, &tokens, ROWS)?;
    ple.forward(&gpu, &mut w, &mut history, (0, ROWS), &embed, &mut x)?;
    let mut out = io::stdout().lock();
    for word in gpu.download(&embed)? {
        out.write_all(&word.to_le_bytes())?;
    }
    let write_values = |out: &mut io::StdoutLock, x: &[f32]| -> Result<()> {
        for word in x {
            out.write_all(&word.to_le_bytes())?;
        }
        Ok(())
    };
    write_values(&mut out, &gpu.download(&x)?)?;
    let mut pos = 0;
    history.reset();
    for rows in [1, 7, 11, 12, 20] {
        let end = pos + rows;
        let e = ple.embeddings(&gpu, &tokens[..end], rows)?;
        let mut x = gpu.upload(&input[pos * width..end * width])?;
        if pos == 31 {
            saved.copy_from(&gpu, &history)?;
        }
        ple.forward(&gpu, &mut w, &mut history, (pos, rows), &e, &mut x)?;
        write_values(&mut out, &gpu.download(&x)?)?;
        pos = end;
    }
    control.copy_from(&gpu, &saved)?;
    let e = ple.embeddings(&gpu, &tokens, 20)?;
    let mut x = gpu.upload(&input[31 * width..])?;
    ple.forward(&gpu, &mut w, &mut saved, (31, 20), &e, &mut x)?;
    write_values(&mut out, &gpu.download(&x)?)?;
    let cut = ROWS - 2;
    let e = ple.embeddings(&gpu, &tokens[..cut], cut - 31)?;
    let mut accepted = gpu.upload(&input[31 * width..cut * width])?;
    ple.forward(
        &gpu,
        &mut w,
        &mut control,
        (31, cut - 31),
        &e,
        &mut accepted,
    )?;
    let mut replacement = tokens;
    replacement[cut..].copy_from_slice(&[101, 105]);
    let embed = ple.embeddings(&gpu, &replacement, 2)?;
    let mut fresh = gpu.upload(&input[cut * width..])?;
    let mut replay = gpu.upload(&input[cut * width..])?;
    ple.forward(&gpu, &mut w, &mut control, (cut, 2), &embed, &mut fresh)?;
    ple.forward(&gpu, &mut w, &mut history, (cut, 2), &embed, &mut replay)?;
    ensure!(
        gpu.download(&fresh)?
            .iter()
            .zip(gpu.download(&replay)?)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "Flash Next PLE rejected rows corrupted live history"
    );
    out.write_all(&1_u32.to_le_bytes())?;
    Ok(())
}
