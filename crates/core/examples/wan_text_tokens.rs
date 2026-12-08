//! CPU fixture for the original checkpoint tokenizer and embedding slices.
use ampweave_core::{
    sha256,
    wan::{Umt5Xxl, relative_bucket},
};
use anyhow::{Context, Result};
use serde_json::json;
use std::path::Path;

fn main() -> Result<()> {
    let file = std::env::args_os()
        .nth(1)
        .context("expected a UMT5 checkpoint")?;
    let model = Umt5Xxl::open(Path::new(&file))?;
    let prompts = [
        String::new(),
        "A red boat, then a red boat.".into(),
        "  \u{7ea2}\u{8272}\u{5c0f}\u{8239}  caf\u{e9}\t\u{1f682}\n".into(),
        "water ".repeat(530),
    ];
    let cases = prompts
        .iter()
        .map(|prompt| {
            let rows = model.tokenize(prompt)?;
            let count = rows.ids.len();
            let ids = rows
                .ids
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>();
            let embed = model
                .embeddings(&rows.ids[..count.min(4)])?
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>();
            Ok(json!({
                "tokens": count, "output_rows": rows.output_rows,
                "id_sha256": sha256(&ids), "selected_embeddings_sha256": sha256(&embed),
            }))
        })
        .collect::<Result<Vec<_>>>()?;
    let buckets = (-300..=300).map(relative_bucket).collect::<Vec<_>>();
    println!(
        "{}",
        json!({"cases": cases, "buckets_sha256": sha256(&buckets)})
    );
    Ok(())
}
