use ampweave_core::model::WeightArchive;
use ampweave_cuda::native::{Gpu, ltx::probe_video_context_block};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{
    env,
    io::{self, BufWriter, Read, Write},
    path::Path,
};

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let [vae, stage, t, h, w] = args.as_slice() else {
        anyhow::bail!("expected VIDEO_VAE STAGE T H W");
    };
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
    let archive = WeightArchive::open_shard(
        p.parent().context("VAE parent")?,
        p.file_name()
            .and_then(|f| f.to_str())
            .context("VAE basename")?,
    )?;
    let mut input = Vec::new();
    io::stdin().lock().read_to_end(&mut input)?;
    ensure!(input.len().is_multiple_of(2), "invalid LTX trace input");
    let words = input
        .chunks_exact(2)
        .map(|a| u16::from_le_bytes([a[0], a[1]]))
        .collect::<Vec<_>>();
    let g = Gpu::open_ampweave(&device)?;
    let trace = probe_video_context_block(
        &g,
        &archive,
        stage.parse()?,
        [t.parse()?, h.parse()?, w.parse()?],
        &words,
    )?;
    let mut out = BufWriter::new(io::stdout().lock());
    for (name, data) in trace {
        writeln!(out, "{}", json!({"name":name,"words":data.len()}))?;
        for chunk in data.chunks(8192) {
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
