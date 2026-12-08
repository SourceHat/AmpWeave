//! Inspect packed matrices without a CUDA context and hash a few decoded rows.
use ampweave_core::{model::WeightArchive, sha256, w4a8::PackedLinear};
use anyhow::{Context, Result};
use serde_json::json;
use std::{env, io, path::Path};

fn main() -> Result<()> {
    let file = env::args_os()
        .nth(1)
        .context("expected a W4A8 checkpoint")?;
    let path = Path::new(&file);
    let checkpoint = WeightArchive::open_shard(
        path.parent().context("missing checkpoint directory")?,
        path.file_name()
            .and_then(|n| n.to_str())
            .context("invalid checkpoint filename")?,
    )?;
    let mut matrices = Vec::new();
    for name in checkpoint
        .tensors
        .keys()
        .filter_map(|n| n.strip_suffix(".weight_s_rel"))
    {
        let matrix = PackedLinear::open(&checkpoint, name)?;
        let layout = matrix.layout();
        let mut decoded = Vec::with_capacity(3 * layout.columns);
        let mut scales = Vec::with_capacity(12);
        for row in [0, layout.rows / 2, layout.rows - 1] {
            let packed = matrix.read_rows(row..row + 1)?;
            decoded.extend(packed.unpack().into_iter().map(|x| x as u8));
            scales.extend(packed.channel_scales().iter().flat_map(|x| x.to_le_bytes()));
        }
        matrices.push(json!({
            "name": name,
            "layout": layout,
            "codes": sha256(&decoded),
            "channel_scales": sha256(&scales),
        }));
    }
    serde_json::to_writer(io::stdout().lock(), &matrices)?;
    Ok(())
}
