use ampweave_core::ltx::{Checkpoint, TextCheckpoint, TextLayerKind, TextPrompt};
use anyhow::Result;
use serde_json::json;
use std::{env, io, path::Path};

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    let [dit, video, audio, encoder] = args.as_slice() else {
        anyhow::bail!("expected DENOISER VIDEO_VAE AUDIO_VAE TEXT_ENCODER");
    };
    let pack = Checkpoint::open(Path::new(dit), Path::new(video), Path::new(audio))?;
    let text = TextCheckpoint::open(Path::new(encoder), &pack)?;
    let fixtures: Vec<[usize; 3]> = serde_json::from_reader(io::stdin().lock())?;
    let mut plans = Vec::new();
    for [rows, first_position, visible_keys] in fixtures {
        let prompt = TextPrompt {
            ids: vec![0; rows],
            first_position,
            visible_keys,
        };
        for kind in [
            TextLayerKind::SlidingAttention,
            TextLayerKind::FullAttention,
        ] {
            let p = text.text.positions(&prompt, kind)?;
            plans.push(
                json!({"kind": kind, "keys": p.keys, "pairs": p.pairs, "rotations": p.rotations}),
            );
        }
    }
    serde_json::to_writer(io::stdout().lock(), &plans)?;
    Ok(())
}
