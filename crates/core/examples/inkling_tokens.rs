//! Read synthetic text cases from stdin and produce token identity receipts.
use ampweave_core::{chat::ChatTokenizer, hash_ids};
use anyhow::{Context, Result};
use serde_json::json;
use std::{io, path::PathBuf};

fn main() -> Result<()> {
    let path = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .context("expected a model directory")?,
    );
    let chat = ChatTokenizer::load_inkling(&path)?;
    let input: Vec<String> = serde_json::from_reader(io::stdin().lock())?;
    let receipts = input
        .into_iter()
        .map(|text| {
            let mut messages = [json!({"role":"user","content":text})];
            let rendered = chat.render_inkling(&mut messages, &[], &json!("none"))?;
            let ids = chat.encode(&rendered)?;
            Ok(json!({"tokens": ids.len(), "sha256": hash_ids(&ids)}))
        })
        .collect::<Result<Vec<_>>>()?;
    serde_json::to_writer(io::stdout().lock(), &receipts)?;
    Ok(())
}
