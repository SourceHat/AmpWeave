use ampweave_core::ltx::Checkpoint;
use ampweave_cuda::native::{
    Gpu,
    ltx::{ProjectedText, TextConnectors},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::json;
use std::{
    env,
    io::{self, BufWriter, Write},
    path::Path,
    time::Instant,
};

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    let [dit, video, audio] = args.as_slice() else {
        anyhow::bail!("expected DENOISER VIDEO_VAE AUDIO_VAE");
    };
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some(),
        "use a managed GPU job"
    );
    let uuid = env::var("CUDA_VISIBLE_DEVICES").context("select the admitted device")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "select one GPU UUID"
    );
    let pack = Checkpoint::open(Path::new(dit), Path::new(video), Path::new(audio))?;
    let start = Instant::now();
    let g = Gpu::open_ampweave(&uuid)?;
    let model = TextConnectors::load(&g, &pack)?;
    let load_seconds = start.elapsed().as_secs_f64();
    let input = |width, seed| {
        let data = (0..8 * width)
            .map(|i| {
                let x = ((i * 53 + i / 37 + seed) % 1021) as f32;
                bf16::from_f32((x - 510.) / 256.).to_bits()
            })
            .collect::<Vec<_>>();
        g.upload(&data)
    };
    let input = ProjectedText {
        video: input(pack.video_text_width, 0)?,
        audio: input(pack.audio_text_width, 19)?,
    };
    let forward = Instant::now();
    let result = model.forward(&g, &input)?;
    let video = g.download(&result.video)?;
    let audio = g.download(&result.audio)?;
    let mut out = BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "{}",
        json!({"load_seconds":load_seconds,"forward_seconds":forward.elapsed().as_secs_f64(),
                              "video_words":video.len(),"audio_words":audio.len()})
    )?;
    for words in [video, audio] {
        for chunk in words.chunks(8192) {
            out.write_all(
                &chunk
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
        }
    }
    out.flush()?;
    Ok(())
}
