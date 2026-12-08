//! Offline HY4 template and tokenizer comparison. Inputs and results use pipes.
use ampweave_core::chat::{ChatTokenizer, Message};
use anyhow::{Context, Result};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{env, io, path::Path};

#[derive(Deserialize)]
struct Case {
    messages: Vec<Message>,
    tools: Vec<Value>,
    effort: Option<String>,
}

fn main() -> Result<()> {
    let root = env::args_os()
        .nth(1)
        .context("expected tokenizer directory")?;
    let chat = ChatTokenizer::load_hy4(Path::new(&root))?;
    let cases: Vec<Case> = serde_json::from_reader(io::stdin().lock())?;
    let mut results = Vec::new();
    for case in cases {
        let prompt = chat.render_chat(&case.messages, &case.tools, case.effort.as_deref())?;
        results.push(json!({"ids":chat.encode(&prompt)?,"prompt":prompt}));
    }
    serde_json::to_writer(io::stdout().lock(), &results)?;
    Ok(())
}
