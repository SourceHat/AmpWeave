//! Compare conditioning token and position layouts without loading any weights.
use ampweave_core::{qwen_image::PromptEncoder, sha256};
use anyhow::{Context, Result};
use serde_json::json;
use std::{io, path::Path};

fn main() -> Result<()> {
    let dir = std::env::args_os().nth(1).context("expected PROCESSOR")?;
    let encoder = PromptEncoder::open(Path::new(&dir))?;
    let mut cases = Vec::new();
    for (prompt, grids) in [
        (
            "A white porcelain teacup beside pink blossoms, soft afternoon light",
            vec![],
        ),
        (
            "Blend these two designs into a single stained glass window",
            vec![[1, 16, 20], [1, 20, 16]],
        ),
    ] {
        let plan = encoder.prepare(prompt, &grids, 2)?;
        let digest = |values: &[i32]| {
            sha256(
                &values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
        };
        cases.push(json!({
            "tokens": plan.tokens().len(),
            "skipped": plan.dropped(),
            "visual_tokens": plan.visual_rows().len(),
            "token_hash": digest(plan.tokens()),
            "position_hash": digest(plan.coordinates().as_flattened()),
        }));
    }
    serde_json::to_writer(io::stdout().lock(), &cases)?;
    Ok(())
}
