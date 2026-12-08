use ampweave_core::{ltx::DecodeGrid, model::WeightArchive};
use ampweave_cuda::native::{
    Gpu,
    ltx::{VideoContext, VideoVaePixels},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::json;
use std::{
    env,
    io::{self, BufWriter, Read, Write},
    path::Path,
    time::Instant,
};

const CASES: [[usize; 3]; 2] = [[1, 3, 5], [2, 6, 43]];

fn sample(n: usize, seed: usize, scale: f32) -> Vec<u16> {
    (0..n)
        .map(|i| bf16::from_f32((((i * 43 + i / 17 + seed) % 233) as f32 - 116.) * scale).to_bits())
        .collect()
}

fn emit(out: &mut impl Write, g: &Gpu, stage: usize, x: &VideoContext) -> Result<()> {
    let words = g.download(&x.words)?;
    writeln!(
        out,
        "{}",
        json!({"stage":stage,"grid":x.grid,"words":words.len()})
    )?;
    emit_words(out, &words)
}

fn emit_words(out: &mut impl Write, words: &[u16]) -> Result<()> {
    for part in words.chunks(8192) {
        out.write_all(
            &part
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let vae = args
        .first()
        .context("expected VIDEO_VAE [--block N T H W]")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some(),
        "use a managed GPU job"
    );
    let device = env::var("CUDA_VISIBLE_DEVICES").context("select the admitted GPU")?;
    ensure!(
        device.starts_with("GPU-") && !device.contains(','),
        "select one GPU UUID"
    );
    let p = Path::new(vae);
    let weights = WeightArchive::open_shard(
        p.parent().context("VAE parent")?,
        p.file_name().and_then(|n| n.to_str()).context("VAE name")?,
    )?;
    let layout = ampweave_core::ltx::VideoDecoderLayout::open(&weights)?;
    let g = Gpu::open_ampweave(&device)?;
    let begin = Instant::now();
    let decoder = VideoVaePixels::load(&g, &weights)?;
    let mut out = BufWriter::new(io::stdout().lock());
    if let [_, flag, idx, t, h, w] = args.as_slice() {
        ensure!(flag == "--block", "expected --block N T H W");
        let grid = DecodeGrid {
            axes: [t.parse()?, h.parse()?, w.parse()?],
            channels: layout.diffusion.width,
        };
        let operand = |io: &mut dyn Read| -> Result<VideoContext> {
            let mut raw = vec![0u8; grid.words()?.checked_mul(2).context("pixel operand size")?];
            io.read_exact(&mut raw)?;
            let words = raw
                .chunks_exact(2)
                .map(|x| u16::from_le_bytes([x[0], x[1]]))
                .collect::<Vec<_>>();
            Ok(VideoContext {
                grid,
                words: g.upload(&words)?,
            })
        };
        let mut input = io::stdin().lock();
        let state = operand(&mut input)?;
        let context = operand(&mut input)?;
        for (name, words) in decoder.probe_block(&g, &context, state, idx.parse()?)? {
            writeln!(out, "{}", json!({"name":name,"words":words.len()}))?;
            emit_words(&mut out, &words)?;
        }
        out.flush()?;
        return Ok(());
    }
    ensure!(args.len() == 1, "expected VIDEO_VAE [--block N T H W]");
    writeln!(
        out,
        "{}",
        json!({"load_seconds":begin.elapsed().as_secs_f64(),"cases":CASES.len()})
    )?;
    for axes in CASES {
        let grid = DecodeGrid {
            axes,
            channels: layout.diffusion.width,
        };
        let context = VideoContext {
            grid,
            words: g.upload(&sample(grid.words()?, 17, 1. / 2048.))?,
        };
        let pixels = layout.pixels_from_context(grid)?;
        let noise = g.upload(&sample(pixels.words()?, 83, 1. / 64.))?;
        let begin = Instant::now();
        let observed = [0, 1, layout.diffusion.blocks];
        let output = decoder.forward_observed(&g, &context, &noise, |stage, value| {
            if observed.contains(&stage) {
                emit(&mut out, &g, stage, value)?;
            }
            Ok(())
        })?;
        emit(&mut out, &g, layout.diffusion.blocks + 1, &output)?;
        writeln!(
            out,
            "{}",
            json!({"decode_seconds":begin.elapsed().as_secs_f64()})
        )?;
    }
    out.flush()?;
    Ok(())
}
