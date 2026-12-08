//! Compare the saved latent upscaler on generated volumes.
use ampweave_core::{
    ltx::{DecodeGrid, LatentUpscalerLayout, RemixGeometry, frame_count},
    model::WeightArchive,
};
use ampweave_cuda::native::{Gpu, ltx::LatentUpscaler};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{
    env,
    io::{self, BufWriter, Write},
    path::Path,
    time::Instant,
};

const AXES: [usize; 3] = [3, 5, 9];

fn archive(path: &str) -> Result<WeightArchive> {
    let path = Path::new(path);
    WeightArchive::open_shard(
        path.parent().context("checkpoint directory")?,
        path.file_name()
            .and_then(|s| s.to_str())
            .context("checkpoint file")?,
    )
}

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let standard = || RemixGeometry::new(1920, 1088, frame_count(5, 24)?, true);
    let (weights, vae, cases) = match args.as_slice() {
        [weights, flag] if flag == "--layout" => {
            let layout = LatentUpscalerLayout::open(&archive(weights)?)?;
            let geometry = standard()?;
            let output = layout.output(geometry.first.latent)?;
            ensure!(Some(output.axes) == geometry.refine.map(|shape| shape.latent));
            println!(
                "{}",
                json!({"layout":layout,"first":geometry.first.latent,"refine":output.axes,
                    "fixture":AXES,"fixture_output":layout.output(AXES)?.axes})
            );
            return Ok(());
        }
        [weights, vae] => (archive(weights)?, archive(vae)?, vec![(AXES, true)]),
        [weights, vae, flag] if flag == "--saved-extent" => (
            archive(weights)?,
            archive(vae)?,
            vec![(AXES, true), (standard()?.first.latent, false)],
        ),
        _ => anyhow::bail!("expected UPSCALER --layout or UPSCALER VIDEO_VAE [--saved-extent]"),
    };
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some() && uuid.starts_with("GPU-") && !uuid.contains(','),
        "run through single GPU admission"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    let start = Instant::now();
    let model = LatentUpscaler::load(&gpu, &weights, &vae)?;
    let mut out = BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "{}",
        json!({"load_seconds":start.elapsed().as_secs_f64(),"cases":cases.len()})
    )?;
    for (axes, observe) in cases {
        let grid = DecodeGrid {
            axes,
            channels: model.layout().latent_channels,
        };
        let values = (0..grid.words()?)
            .map(|i| (((i * 37 + i / 13 + 31) % 211) as f32 - 105.) / 256.)
            .collect::<Vec<_>>();
        let input = gpu.upload(&values)?;
        writeln!(out, "{}", json!({"grid":grid,"observed":observe}))?;
        gpu.synchronize()?;
        let start = Instant::now();
        let result = if observe {
            model.forward_observed(&gpu, &input, axes, |name, grid, x| {
                let n = grid.words()?;
                let data = gpu.download_view(&x.slice(..n))?;
                emit(&mut out, name, grid, data.into_iter().map(u16::to_le_bytes))
            })?
        } else {
            model.forward(&gpu, &input, axes)?
        };
        gpu.synchronize()?;
        let seconds = start.elapsed().as_secs_f64();
        let data = gpu.download(&result)?;
        emit(
            &mut out,
            "normalized",
            model.layout().output(axes)?,
            data.into_iter().map(f32::to_le_bytes),
        )?;
        writeln!(out, "{}", json!({"probe_seconds":seconds}))?;
    }
    out.flush()?;
    Ok(())
}

fn emit<const N: usize>(
    out: &mut impl Write,
    name: &str,
    grid: DecodeGrid,
    values: impl ExactSizeIterator<Item = [u8; N]>,
) -> Result<()> {
    writeln!(
        out,
        "{}",
        json!({"stage":name,"grid":grid,"word_bytes":N,"words":values.len()})
    )?;
    let mut bytes = Vec::with_capacity(8192 * N);
    for word in values {
        bytes.extend_from_slice(&word);
        if bytes.len() == 8192 * N {
            out.write_all(&bytes)?;
            bytes.clear();
        }
    }
    out.write_all(&bytes)?;
    Ok(())
}
