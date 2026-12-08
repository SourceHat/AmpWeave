//! Send the real checkpoint's prompt layout to a verifier through a pipe.
use ampweave_core::minimax_h3::{Mode, PromptEncoder, Reference, TimedGrid};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::json;
use std::{io, path::Path};

#[derive(Deserialize)]
struct Case {
    text: String,
    video: bool,
    #[serde(default)]
    grids: Vec<[usize; 3]>,
    #[serde(default)]
    references: Vec<Fixture>,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum Fixture {
    Picture { grid: [usize; 3] },
    Video { blocks: Vec<TimedGrid> },
}

fn main() -> Result<()> {
    let filename = std::env::args_os()
        .nth(1)
        .context("expected TOKENIZER_JSON")?;
    let prompts: Vec<Case> = serde_json::from_reader(io::stdin().lock())?;
    let encoder = PromptEncoder::open(Path::new(&filename))?;
    let cases = prompts
        .into_iter()
        .map(|case| -> Result<_> {
            let mode = if case.video { Mode::Video } else { Mode::Image };
            let plan = if case.references.is_empty() {
                encoder.prepare(mode, &case.text, &case.grids)?
            } else {
                ensure!(case.grids.is_empty(), "choose one test reference format");
                encoder.prepare_references(
                    mode,
                    &case.text,
                    case.references.iter().map(|reference| match reference {
                        Fixture::Picture { grid } => Reference::Picture(*grid),
                        Fixture::Video { blocks } => Reference::Video(blocks),
                    }),
                )?
            };
            Ok(json!({
                "tokens": plan.tokens,
                "positions": plan.positions,
                "vision_rows": plan.vision_rows,
                "tags": plan.tags,
            }))
        })
        .collect::<Result<Vec<_>>>()?;
    serde_json::to_writer(io::stdout().lock(), &cases)?;
    Ok(())
}
