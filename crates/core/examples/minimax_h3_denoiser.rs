use ampweave_core::minimax_h3::{DenoiserPack, Mode};
use anyhow::Result;
use serde_json::json;
use std::path::Path;

fn main() -> Result<()> {
    for file in std::env::args_os().skip(1) {
        let pack = DenoiserPack::open(Path::new(&file))?;
        println!(
            "{}",
            json!({
                "audio": matches!(pack.mode, Mode::Video),
                "tensors": pack.weights.tensors.len(),
                "layers": DenoiserPack::LAYERS,
                "packed_bytes": pack.weights.tensors.values().map(|t| t.byte_len()).sum::<u64>(),
                "heads_per_output": pack.heads_per_output,
            })
        );
    }
    Ok(())
}
