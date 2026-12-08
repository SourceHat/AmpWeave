//! In-memory conformance helper for the reference DeepSeek tokenizer.
use ampweave_core::chat::{ChatTokenizer, Message};
use anyhow::{Context, Result};
use serde::Deserialize;
use serde_json::Value;
use std::{env, io, path::Path};

#[derive(Deserialize)]
struct Case {
    messages: Vec<Message>,
    #[serde(default)]
    tools: Vec<Value>,
    effort: Option<String>,
}

fn main() -> Result<()> {
    let model = env::args_os().nth(1).context("expected model directory")?;
    let chat = ChatTokenizer::load_deepseek41(Path::new(&model))?;
    let cases: Vec<Case> = serde_json::from_reader(io::stdin().lock())?;
    let out = cases
        .into_iter()
        .map(|case| {
            let text = chat.render_chat(&case.messages, &case.tools, case.effort.as_deref())?;
            let ids = chat.encode(&text)?;
            Ok((text, ids))
        })
        .collect::<Result<Vec<_>>>()?;
    serde_json::to_writer(io::stdout().lock(), &out)?;
    Ok(())
}
