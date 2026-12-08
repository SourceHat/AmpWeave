//! Compare HY4 kernel outputs through a pipe; do not write activations to disk.
use ampweave_core::{hy4::Text, model::WeightArchive};
use ampweave_cuda::native::{
    Gpu,
    hy4::{Mixer, Site, unpack_engram},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::{
    env,
    fs::File,
    io::{self, Write},
    path::Path,
};

const ROWS: usize = 9;
const WIDTH: usize = 96;

fn sample(i: usize, seed: usize) -> u16 {
    bf16::from_f32((((i * 53 + seed) % 257) as f32 - 128.) / 64.).to_bits()
}

fn words(out: &mut impl Write, values: &[u16]) -> Result<()> {
    for x in values {
        out.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let fixed = env::args_os().nth(1).context("expected HY4 fixed assets")?;
    let fixed = Path::new(&fixed);
    let cfg: serde_json::Value = serde_json::from_reader(File::open(fixed.join("config.json"))?)?;
    let text: Text = serde_json::from_value(cfg["text_config"].clone())?;
    let a = WeightArchive::open(fixed)?;
    let device = env::var("CUDA_VISIBLE_DEVICES").context("use a managed GPU UUID")?;
    ensure!(
        device.starts_with("GPU-") && !device.contains(','),
        "expected one managed GPU UUID"
    );
    let g = Gpu::open_ampweave(&device)?;
    let h = text.hidden_size;
    let s = text.hc_mult;
    let state = (0..ROWS * h * s).map(|i| sample(i, 71)).collect::<Vec<_>>();
    let branch = g.upload(&(0..ROWS * h).map(|i| sample(i, 113)).collect::<Vec<_>>())?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for (site, write) in [
        (Site::Attention(0), true),
        (Site::Mlp(1), true),
        (Site::Head, false),
    ] {
        let mixer = Mixer::load(&g, &a, &text, site)?;
        let mut work = mixer.workspace(&g, ROWS)?;
        let mut input = g.upload(&state)?;
        let single = g.download(mixer.mix(&g, &mut work, &input, 1)?)?;
        let all = g.download(mixer.mix(&g, &mut work, &input, ROWS)?)?;
        ensure!(
            single[..h] == all[..h],
            "HY4 mixer changed with the batch shape"
        );
        words(&mut out, &all)?;
        if write {
            mixer.inject(&g, &mut work, &mut input, &branch, ROWS)?;
            words(&mut out, &g.download(&input)?)?;
        }
    }
    let mut packed = Vec::new();
    for r in 0..ROWS {
        packed.extend(
            (0..WIDTH)
                .map(|i| ((r * 11 + i * 7) % 127) + (if (i + r) % 2 == 0 { 128 } else { 0 }))
                .map(|c| c as u8),
        );
        packed.extend(
            bf16::from_f32((r + 1) as f32 / 512.)
                .to_bits()
                .to_le_bytes(),
        );
    }
    let mut decoded = g.zeros(ROWS * WIDTH)?;
    unpack_engram(&g, &g.upload(&packed)?, &mut decoded, WIDTH, ROWS)?;
    words(&mut out, &g.download(&decoded)?)?;
    Ok(())
}
