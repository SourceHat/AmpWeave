use ampweave_core::{
    ltx::{Checkpoint, TextCheckpoint},
    sha256,
};
use anyhow::Result;
use serde_json::json;
use std::{env, io, path::Path};

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    let [dit, video, audio, text] = args.as_slice() else {
        anyhow::bail!("expected DENOISER VIDEO_VAE AUDIO_VAE TEXT_ENCODER");
    };
    let dit = Checkpoint::open(Path::new(dit), Path::new(video), Path::new(audio))?;
    let text = TextCheckpoint::open(Path::new(text), &dit)?;
    let fixtures: Vec<Vec<u32>> = serde_json::from_reader(io::stdin().lock())?;
    let cases = fixtures
        .iter()
        .map(|ids| {
            let rows = text.embeddings(ids)?;
            let bytes = rows
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>();
            Ok(json!({"words": rows.len(), "digest": sha256(&bytes)}))
        })
        .collect::<Result<Vec<_>>>()?;
    serde_json::to_writer(io::stdout().lock(), &cases)?;
    Ok(())
}
