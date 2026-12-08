use ampweave_core::{ltx::VideoDecoderLayout, model::WeightArchive};
use ampweave_cuda::native::{Gpu, ltx::VideoVaeContext};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{
    env,
    io::{self, BufWriter, Write},
    path::Path,
    time::Instant,
};

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    let (layout_only, vae) = match args.as_slice() {
        [flag, vae] if flag == "--layout" => (true, vae),
        [vae] => (false, vae),
        _ => anyhow::bail!("expected [--layout] VIDEO_VAE"),
    };
    let p = Path::new(vae);
    let archive = WeightArchive::open_shard(
        p.parent().context("VAE parent")?,
        p.file_name()
            .and_then(|f| f.to_str())
            .context("VAE basename")?,
    )?;
    let cases = [([1, 2, 3], true, true, 11), ([2, 3, 4], false, false, 31)];
    if layout_only {
        let layout = VideoDecoderLayout::open(&archive)?;
        let geometry = cases.iter().map(|&(axes, origin, tail, _)| -> Result<_> {
            Ok(json!({"latent":axes,"origin":origin,"tail":tail,
                "context":layout.context_grid(axes,origin)?,"pixels":layout.pixel_grid(axes,origin)?}))
        }).collect::<Result<Vec<_>>>()?;
        serde_json::to_writer(
            io::stdout().lock(),
            &json!({"layout":layout,"cases":geometry}),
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
    let decoder = VideoVaeContext::load(&g, &archive)?;
    let mut writer = BufWriter::new(io::stdout().lock());
    writeln!(
        writer,
        "{}",
        json!({"load_seconds":begin.elapsed().as_secs_f64(),"cases":cases.len()})
    )?;
    for (axes, origin, tail, seed) in cases {
        let grid = decoder.layout.latent_grid(axes, false)?;
        let z = g.upload(
            &(0..grid.words()?)
                .map(|i| (((i * 37 + i / 13 + seed) % 211) as f32 - 105.) / 256.)
                .collect::<Vec<_>>(),
        )?;
        let start = Instant::now();
        decoder.forward_observed(&g, &z, axes, origin, tail, |stage, x| {
            let raw = g.download(&x.words)?;
            writeln!(
                writer,
                "{}",
                json!({"stage":stage,"grid":x.grid,"words":raw.len()})
            )?;
            for chunk in raw.chunks(8192) {
                writer.write_all(
                    &chunk
                        .iter()
                        .flat_map(|w| w.to_le_bytes())
                        .collect::<Vec<_>>(),
                )?;
            }
            Ok(())
        })?;
        writeln!(
            writer,
            "{}",
            json!({"context_seconds":start.elapsed().as_secs_f64()})
        )?;
    }
    writer.flush()?;
    Ok(())
}
