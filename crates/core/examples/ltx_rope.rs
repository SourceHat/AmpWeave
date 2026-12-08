//! Emit selected original-checkpoint rotary coefficients to an in-memory verifier.
use ampweave_core::ltx::{Checkpoint, Geometry, SplitRope};
use anyhow::{Result, anyhow};
use serde_json::json;
use std::{collections::BTreeSet, io::Write, path::Path};

fn write_case(
    output: &mut impl Write,
    shape: [usize; 3],
    mode: &str,
    table: &SplitRope,
    audio_rows: usize,
) -> Result<()> {
    let l = table.layout();
    // Exercise every factored coordinate, and several rows where all axes vary.
    let mut rows = BTreeSet::from([0, l.rows / 3, l.rows / 2, l.rows - 1]);
    for a in 0..l.axes as usize {
        rows.extend((0..l.extents[a]).map(|i| i * l.strides[a]));
    }
    let rows: Vec<_> = rows.into_iter().collect();
    writeln!(
        output,
        "{}",
        json!({
            "shape":shape, "mode":mode, "rows":rows, "layout":l,
            "audio_rows":audio_rows, "bytes":table.pairs().len()*4,
        })
    )?;
    for row in rows {
        for column in 0..l.half_width {
            let pair = table
                .pair(row, column)
                .ok_or_else(|| anyhow!("missing LTX rotary pair"))?;
            output.write_all(&pair.to_le_bytes())?;
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [dit, video_vae, audio_vae] = args.as_slice() else {
        anyhow::bail!("expected denoiser, video VAE and audio VAE paths");
    };
    let archive = Checkpoint::open(Path::new(dit), Path::new(video_vae), Path::new(audio_vae))?;
    let mut output = std::io::BufWriter::new(std::io::stdout().lock());
    for shape in [
        [16, 16, 1],
        [1920, 1088, 121],
        [1920, 1088, 241],
        [720, 1280, 121],
    ] {
        let [w, h, frames] = shape;
        let video = Geometry::new(w, h, frames)?;
        let audio = archive.audio_layout.geometry(frames, 24)?;
        let t = archive.rotary_tables(video, audio, 24)?;
        for (mode, table) in [
            ("video", &t.video),
            ("audio", &t.audio),
            ("video_cross", &t.video_cross),
            ("audio_cross", t.audio_cross()),
        ] {
            write_case(&mut output, shape, mode, table, audio.shape[1])?;
        }
    }
    output.flush()?;
    Ok(())
}
