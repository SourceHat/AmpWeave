//! In-memory fixtures for each LTX waveform boundary.
use ampweave_core::{ltx::AudioVocoderLayout, model::WeightArchive};
use ampweave_cuda::native::{
    Gpu,
    ltx::{AudioMelDecoder, AudioVocoder, hann_skip_filter},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use serde_json::json;
use std::{
    env,
    io::{self, BufWriter, Write},
    path::Path,
    time::Instant,
};

const TIMES: [usize; 2] = [1, 8];

fn emit(
    out: &mut impl Write,
    g: &Gpu,
    name: &str,
    shape: [usize; 2],
    data: &CudaSlice<f32>,
) -> Result<()> {
    let values = g.download(data)?;
    writeln!(
        out,
        "{}",
        json!({"name":name,"shape":shape,"words":values.len()})
    )?;
    for board in values.chunks(8192) {
        out.write_all(
            &board
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    let (inspect, vae, times) = match args.as_slice() {
        [file] => (false, file, TIMES.to_vec()),
        [flag, file] if flag == "--layout" => (true, file, TIMES.to_vec()),
        [file, flag, frames] if flag == "--frames" => (
            false,
            file,
            vec![frames.to_str().context("invalid latent frames")?.parse()?],
        ),
        _ => anyhow::bail!("expected [--layout] AUDIO_VAE or AUDIO_VAE --frames N"),
    };
    let p = Path::new(vae);
    let a = WeightArchive::open_shard(
        p.parent().context("VAE parent")?,
        p.file_name().and_then(|n| n.to_str()).context("VAE name")?,
    )?;
    if inspect {
        let layout = AudioVocoderLayout::open(&a)?;
        let (wing, hann) = hann_skip_filter(layout.ratio)?;
        let sizes = [1, 29]
            .map(|mel| layout.samples(mel))
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        serde_json::to_writer(
            io::stdout().lock(),
            &json!({"layout":layout,"wing":wing,"hann":hann,"sizes":sizes}),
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
    let begin = Instant::now();
    let mel_decoder = AudioMelDecoder::load(&g, &a)?;
    let vocoder = AudioVocoder::load(&g, &a)?;
    let mut out = BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "{}",
        json!({"load_seconds":begin.elapsed().as_secs_f64(),"cases":times.len()})
    )?;
    let l = mel_decoder.layout.latent;
    for t in times {
        let values = (0..l.channels * t * l.frequencies)
            .map(|i| {
                let c = i / (t * l.frequencies);
                let j = i / l.frequencies % t;
                let f = i % l.frequencies;
                (((c * 31 + j * 37 + f * 43 + j * f * 3) % 233) as f32 - 116.) / 256.
            })
            .collect::<Vec<_>>();
        let latent = g.upload(&values)?;
        let begin = Instant::now();
        let mel = mel_decoder.forward(&g, &latent, t)?;
        emit(
            &mut out,
            &g,
            "source_mel",
            [mel.shape[0], mel.shape[1] * mel.shape[2]],
            &mel.values,
        )?;
        let pcm = vocoder.render_observed(
            &g,
            &mel,
            || false,
            |part, shape, x| emit(&mut out, &g, part, shape, x),
        )?;
        emit(
            &mut out,
            &g,
            "waveform",
            [pcm.samples_per_channel, 2],
            &pcm.interleaved,
        )?;
        writeln!(
            out,
            "{}",
            json!({"rate":pcm.sample_rate,"decode_seconds":begin.elapsed().as_secs_f64()})
        )?;
    }
    out.flush()?;
    Ok(())
}
