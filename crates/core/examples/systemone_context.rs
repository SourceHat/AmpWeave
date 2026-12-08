//! Emit a synthetic request at an exact compiled context length for an API probe.
use ampweave_core::gguf::{
    Archive,
    clef::{Contract, Layout, SystemOne},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{env, path::Path};

fn fixture(contract: Contract, model: &str, n: usize) -> Value {
    let filler = " news".repeat(n);
    let ticket = "The same card purchase was charged twice. Please refund the duplicate.";
    let state = if contract == Contract::SourceHatRlcd {
        json!({"context": ticket, "evidence": [filler]})
    } else {
        json!({"ticket": ticket, "notes": filler})
    };
    json!({
        "model": model,
        "state": state,
        "questions": {
            "duplicate": {
                "type": "noul",
                "instructions": "Was the current purchase charged twice?",
                "criteria": {"true": "Yes, duplicate purchase.", "false": "No duplicate."},
            },
        }
    })
}

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let [path, model, len] = args.as_slice() else {
        anyhow::bail!("expected GGUF MODEL TOKENS");
    };
    let target = len.parse::<usize>()?;
    let archive = Archive::open(Path::new(path))?;
    let layout = Layout::read(&archive)?;
    ensure!(
        (1..=layout.text.max_position_embeddings + 1).contains(&target),
        "invalid fixture context"
    );
    let api = SystemOne::load(&archive, &layout)?;
    // The prefix around the repeated word can change one token at the edge.
    let base = api
        .prepare(&fixture(layout.contract, model, 64), usize::MAX)?
        .tokens
        .len();
    let guess = target.saturating_sub(base.saturating_sub(64));
    for n in [guess, guess.saturating_sub(1), guess + 1] {
        let request = fixture(layout.contract, model, n);
        if api.prepare(&request, usize::MAX)?.tokens.len() == target {
            println!("{}", request);
            return Ok(());
        }
    }
    anyhow::bail!("fixture could not reach the requested context exactly")
}
