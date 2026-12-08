//! Verify the tile plan and emit tiny, synthetic RGB fixtures through a pipe.
use ampweave_core::{
    ltx::{VideoDecodePlan, VideoDecoderLayout, VideoTileSettings},
    model::WeightArchive,
};
use ampweave_cuda::native::{
    Gpu,
    ltx::{VideoPlayback, pixel_noise},
};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{
    env,
    io::{self, BufWriter, Write},
    path::Path,
    time::Instant,
};

const SAVED: VideoTileSettings = VideoTileSettings {
    shape: [4, 16, 16],
    overlap: [1, 2, 2],
};
const SPLIT: VideoTileSettings = VideoTileSettings {
    shape: [2, 2, 2],
    overlap: [1, 1, 1],
};
const CASES: [([usize; 3], VideoTileSettings); 2] = [([1, 2, 3], SAVED), ([3, 2, 3], SPLIT)];
const NOISE: [usize; 2] = [4097, 1_200_147];

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    let (inspect, vae) = match args.as_slice() {
        [name] => (false, name),
        [flag, name] if flag == "--layout" => (true, name),
        _ => anyhow::bail!("expected [--layout] VIDEO_VAE"),
    };
    let p = Path::new(vae);
    let a = WeightArchive::open_shard(
        p.parent().context("VAE parent")?,
        p.file_name().and_then(|s| s.to_str()).context("VAE file")?,
    )?;
    if inspect {
        let l = VideoDecoderLayout::open(&a)?;
        let cases = [
            ([16, 34, 60], SAVED),
            (
                [5, 4, 7],
                VideoTileSettings {
                    shape: [3, 3, 4],
                    overlap: [2, 1, 1],
                },
            ),
        ];
        let plans = cases.into_iter().chain(CASES).map(|(latent, tile)| -> Result<_> {
            Ok(json!({"latent":latent,"tile":tile.shape,"overlap":tile.overlap,"plan":VideoDecodePlan::new(&l, latent, tile)?}))
        }).collect::<Result<Vec<_>>>()?;
        serde_json::to_writer(io::stdout().lock(), &json!({"cases":plans}))?;
        return Ok(());
    }

    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some()
            && device.starts_with("GPU-")
            && !device.contains(','),
        "expected one managed GPU"
    );
    let g = Gpu::open_ampweave(&device)?;
    let started = Instant::now();
    let codec = VideoPlayback::load(&g, &a)?;
    let mut out = BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "{}",
        json!({"load_seconds":started.elapsed().as_secs_f64(),"cases":CASES.len(),"noise":NOISE})
    )?;
    for n in NOISE {
        let bf = g.download(&pixel_noise(&g, n)?)?;
        for part in bf.chunks(8192) {
            out.write_all(
                &part
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
        }
    }
    for (axes, tile) in CASES {
        let volume = codec.layout().latent_grid(axes, false)?;
        let latent = g.upload(
            &(0..volume.words()?)
                .map(|i| (((i * 37 + i / 13 + 31) % 211) as f32 - 105.) / 256.)
                .collect::<Vec<_>>(),
        )?;
        let expected = codec.layout().pixel_grid(axes, true)?;
        writeln!(
            out,
            "{}",
            json!({"axes":axes,"output":expected.axes,"bytes":expected.words()?})
        )?;
        let started = Instant::now();
        codec.decode_tiled(
            &g,
            &latent,
            axes,
            tile,
            || false,
            |frames| {
                out.write_all(&g.download(&frames.pixels)?)?;
                Ok(())
            },
        )?;
        writeln!(
            out,
            "{}",
            json!({"decode_seconds":started.elapsed().as_secs_f64()})
        )?;
    }
    out.flush()?;
    Ok(())
}
