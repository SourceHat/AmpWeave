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
    let encoder = TextCheckpoint::open(Path::new(text), &dit)?.prompt_tokenizer()?;
    let prompts: Vec<String> = serde_json::from_reader(io::stdin().lock())?;
    let mut cases = Vec::new();
    for prompt in prompts {
        let input = encoder.encode(&prompt)?;
        let padded = std::iter::repeat_n(encoder.padding_id(), input.first_position)
            .chain(input.ids.iter().copied())
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        cases.push(json!({
            "tokens_sha256": sha256(&padded), "rows": input.positions().end,
            "padding": input.positions().start, "visible_keys": input.visible_keys,
            "retained_absolute_start": input.first_position + input.retained().start,
        }));
    }
    serde_json::to_writer(io::stdout().lock(), &cases)?;
    Ok(())
}
