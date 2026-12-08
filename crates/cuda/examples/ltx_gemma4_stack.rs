use ampweave_core::ltx::{Checkpoint, TextCheckpoint};
use ampweave_cuda::native::{
    Gpu,
    ltx::{TextEncoder, TextProjection},
};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{
    env,
    io::{BufRead, BufReader, BufWriter, Write},
    os::unix::net::UnixStream,
    path::Path,
    time::Instant,
};

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    let [socket, dit, video, audio, encoder] = args.as_slice() else {
        anyhow::bail!("expected SOCKET DENOISER VIDEO_VAE AUDIO_VAE TEXT_ENCODER");
    };
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some(),
        "use a managed GPU job"
    );
    let device = env::var("CUDA_VISIBLE_DEVICES").context("select the admitted device")?;
    ensure!(
        device.starts_with("GPU-") && !device.contains(','),
        "select one GPU UUID"
    );
    let conn = UnixStream::connect(socket)?;
    let mut request = String::new();
    BufReader::new(&conn).read_line(&mut request)?;
    let prompts: Vec<String> = serde_json::from_str(&request)?;

    let layout = Checkpoint::open(Path::new(dit), Path::new(video), Path::new(audio))?;
    let pack = TextCheckpoint::open(Path::new(encoder), &layout)?;
    let start = Instant::now();
    let mut cases = Vec::new();
    let mut encode = Vec::new();
    let load_seconds = {
        let g = Gpu::open_ampweave(&device)?;
        let text = TextEncoder::load(&g, &pack)?;
        let projection = TextProjection::load(&g, &pack)?;
        let load = start.elapsed().as_secs_f64();
        for prompt in prompts {
            let now = Instant::now();
            let hidden = text.encode(&g, &prompt)?;
            let projected = projection.project(&g, &hidden)?;
            cases.push([
                g.download(&hidden.states)?,
                g.download(&projected.video)?,
                g.download(&projected.audio)?,
            ]);
            encode.push(now.elapsed().as_secs_f64());
        }
        load
    };
    let mut out = BufWriter::new(conn);
    writeln!(
        out,
        "{}",
        json!({"load_seconds": load_seconds, "encode_seconds": encode})
    )?;
    for words in cases.into_iter().flatten() {
        let bytes = words
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        out.write_all(&bytes)?;
    }
    out.flush()?;
    Ok(())
}
