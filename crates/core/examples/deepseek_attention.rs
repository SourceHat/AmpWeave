use ampweave_core::{deepseek::AttentionLayout, model::WeightArchive};
use anyhow::{Context, Result};
use serde_json::json;
use std::{io, path::PathBuf};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let root = PathBuf::from(args.next().context("DeepSeek model directory")?);
    let pool: usize = args
        .next()
        .context("KV pool token count")?
        .to_string_lossy()
        .parse()?;
    let slots: usize = args
        .next()
        .context("active slots")?
        .to_string_lossy()
        .parse()?;
    let page: usize = args
        .next()
        .context("page tokens")?
        .to_string_lossy()
        .parse()?;
    let layout = AttentionLayout::open(&root)?;
    let weights = WeightArchive::open(&root)?;
    let checked = layout.validate_weights(&weights)?;
    let rows = layout.state_rows(pool, page, slots)?;
    serde_json::to_writer_pretty(
        io::stdout().lock(),
        &json!({
            "layout": layout, "packed_projections_verified": checked,
            "pool_tokens": pool, "slots": slots, "page_tokens": page, "state_rows": rows,
        }),
    )?;
    Ok(())
}
