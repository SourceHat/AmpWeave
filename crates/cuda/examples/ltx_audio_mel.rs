use ampweave_core::{ltx::AudioDecoderLayout, model::WeightArchive};
use ampweave_cuda::native::{
    Gpu,
    ltx::{AudioMelDecoder, DecodedMel},
};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{
    env,
    io::{self, BufWriter, Write},
    path::Path,
    time::Instant,
};

const TIMES: [usize; 3] = [1, 8, 17];

fn emit(out: &mut impl Write, g: &Gpu, stage: usize, x: &DecodedMel) -> Result<()> {
    let words = g.download(&x.values)?;
    writeln!(
        out,
        "{}",
        json!({"stage":stage,"shape":x.shape,"words":words.len()})
    )?;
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
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    let (inspect, vae) = match args.as_slice() {
        [file] => (false, file),
        [flag, file] if flag == "--layout" => (true, file),
        _ => anyhow::bail!("expected [--layout] AUDIO_VAE"),
    };
    let p = Path::new(vae);
    let w = WeightArchive::open_shard(
        p.parent().context("VAE parent")?,
        p.file_name().and_then(|n| n.to_str()).context("VAE name")?,
    )?;
    if inspect {
        let layout = AudioDecoderLayout::open(&w)?;
        let shapes = TIMES
            .into_iter()
            .map(|time| layout.mel_shape(time))
            .collect::<Result<Vec<_>>>()?;
        serde_json::to_writer(
            io::stdout().lock(),
            &json!({"layout":layout,"shapes":shapes}),
        )?;
        return Ok(());
    }
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some(),
        "use a managed GPU job"
    );
    let device = env::var("CUDA_VISIBLE_DEVICES").context("select the admitted GPU")?;
    ensure!(
        device.starts_with("GPU-") && !device.contains(','),
        "select one GPU UUID"
    );
    let g = Gpu::open_ampweave(&device)?;
    let started = Instant::now();
    let decoder = AudioMelDecoder::load(&g, &w)?;
    let mut out = BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "{}",
        json!({"load_seconds":started.elapsed().as_secs_f64(),"cases":TIMES.len()})
    )?;
    let l = decoder.layout.latent;
    for t in TIMES {
        let values = (0..l.channels * t * l.frequencies)
            .map(|i| {
                let c = i / (t * l.frequencies);
                let j = i / l.frequencies % t;
                let f = i % l.frequencies;
                (((c * 31 + j * 37 + f * 43 + j * f * 3) % 233) as f32 - 116.) / 256.
            })
            .collect::<Vec<_>>();
        let latents = g.upload(&values)?;
        let started = Instant::now();
        let mel = decoder.forward_observed(&g, &latents, t, |i, x| emit(&mut out, &g, i, x))?;
        emit(&mut out, &g, decoder.layout.stages.len() + 2, &mel)?;
        writeln!(
            out,
            "{}",
            json!({"decode_seconds":started.elapsed().as_secs_f64()})
        )?;
    }
    out.flush()?;
    Ok(())
}
