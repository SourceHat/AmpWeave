use ampweave_core::{ltx::Checkpoint, model::Dtype};
use anyhow::{Context, Result};
use serde_json::json;
use std::{env, io, path::Path};

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    let [dit, video, audio] = args.as_slice() else {
        anyhow::bail!("expected DENOISER VIDEO_VAE AUDIO_VAE");
    };
    let checkpoint = Checkpoint::open(Path::new(dit), Path::new(video), Path::new(audio))?;
    let mut cases = Vec::new();
    for (stream, layout) in ["video", "audio"]
        .into_iter()
        .zip(checkpoint.text_connectors()?)
    {
        let root = format!("model.diffusion_model.{stream}_embeddings_connector");
        checkpoint.denoiser.require(
            &format!("{root}.learnable_registers"),
            Dtype::Bf16,
            &[layout.registers, layout.width],
        )?;
        let mut padding = Vec::new();
        for first in [4, 8, 127, 128, 1023, 1024, 1025] {
            let len = layout.rows(first)?;
            let chunks = layout
                .register_chunks(first)?
                .map(|(dst, src)| [dst, src.start, src.end])
                .collect::<Vec<_>>();
            padding.push(json!({"first":first, "len":len, "chunks":chunks}));
        }
        let rope = layout.rotary(layout.rows(1025)?)?;
        let positions = [0, 7, 127, 128, 1023, 1024, rope.layout().rows - 1];
        let rotations = positions
            .iter()
            .map(|&row| {
                (0..rope.layout().half_width)
                    .map(|col| rope.pair(row, col).context("missing connector rotation"))
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        cases.push(json!({"stream":stream, "layout":layout, "padding":padding, "positions":positions, "rotations":rotations}));
    }
    serde_json::to_writer(io::stdout().lock(), &cases)?;
    Ok(())
}
