use ampweave_core::ltx::{Checkpoint, TextCheckpoint, TextLayerKind};
use anyhow::Result;
use serde_json::json;
use std::{env, path::Path};

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    let [dit, video, audio, text] = args.as_slice() else {
        anyhow::bail!("expected DENOISER VIDEO_VAE AUDIO_VAE TEXT_ENCODER");
    };
    let dit = Checkpoint::open(Path::new(dit), Path::new(video), Path::new(audio))?;
    let text = TextCheckpoint::open(Path::new(text), &dit)?;
    println!(
        "{}",
        json!({
            "passed": true,
            "layers": text.layers.len(),
            "global_attention": text.layers.iter().filter(|l| l.kind == TextLayerKind::FullAttention).count(),
            "shared_kv_projections": text.layers.iter().filter(|l| l.shares_key_value_projection).count(),
            "convrot_matrices": text.convrot_matrices,
            "projection_columns": text.projection_columns, "projection_outputs":text.projection_outputs,
            "tokenizer_vocab_size":text.tokenizer()?.get_vocab_size(true),
        })
    );
    Ok(())
}
