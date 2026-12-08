//! Geometry and identity of the directly loaded Inkling EXL3 expert pack.
use super::{Manifest, TextConfig, expert_prefix};
use crate::{
    exl3::{Codebook, LinearSpec},
    model::{Dtype, SnapshotSeal, WeightArchive},
};
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::{fs::File, io::Read, path::Path};

pub const FORMAT: &str = "inkling2-loop-exl3-experts-v1";
pub const FILE: &str = "inkling-pack.json";
pub const DRAFT_SHARD: &str = "mtp.safetensors";
pub const MUL1: u32 = 2212286765;
pub const WORDS_PER_TILE: usize = 128;
pub const MEMBERS: [&str; 4] = ["trellis", "suh", "svh", "mul1"];

#[derive(Deserialize)]
struct Pack {
    format: String,
    source_repository: String,
    source_revision: String,
    target_payload_bytes: u64,
    draft_payload_bytes: u64,
}

pub(super) fn inspect(
    dir: &Path,
    cfg: &TextConfig,
    archive: &WeightArchive,
    seal: &SnapshotSeal,
) -> Result<Manifest> {
    let recipe: Pack = serde_json::from_reader(File::open(dir.join(FILE))?)?;
    ensure!(
        recipe.format == FORMAT
            && recipe.source_repository == seal.repo
            && recipe.source_revision == seal.revision,
        "Inkling EXL3 seal identity mismatch"
    );
    ensure!(
        seal.sha256.contains_key(DRAFT_SHARD) && !archive.files.contains(DRAFT_SHARD),
        "Inkling EXL3 requires a separately sealed draft shard"
    );
    let mut draft = File::open(dir.join(DRAFT_SHARD))?;
    let mut header = [0; 8];
    draft.read_exact(&mut header)?;
    let header = u64::from_le_bytes(header);
    ensure!(
        (2..=100_000_000).contains(&header)
            && draft.metadata()?.len().checked_sub(header + 8) == Some(recipe.draft_payload_bytes),
        "Inkling EXL3 draft payload size differs from the manifest"
    );
    let e = cfg.experts();
    let mut expert_bytes = 0;
    for layer in 0..cfg.num_hidden_layers {
        let base = expert_prefix(layer);
        for n in 0..e.count {
            for (name, input, output) in [
                ("gate_up_proj", e.hidden, 2 * e.intermediate),
                ("down_proj", e.intermediate, e.hidden),
            ] {
                let name = format!("{base}.{n}.{name}");
                let s = LinearSpec::inspect(archive, &name, input, output)?;
                ensure!(
                    s.codebook == Codebook::Mul1 && s.tile_words == WORDS_PER_TILE,
                    "unsupported Inkling EXL3 expert layout: {name}"
                );
                for part in MEMBERS {
                    let tensor = archive.tensor(&format!("{name}.{part}"))?;
                    expert_bytes += tensor.byte_len();
                }
            }
        }
    }
    let (mut target, mut experts) = (0, 0);
    for (name, tensor) in &archive.tensors {
        if name.contains(".mlp.experts.") {
            experts += tensor.byte_len();
        } else {
            ensure!(
                (name.starts_with("model.llm.") || name.starts_with("model.visual."))
                    && matches!(tensor.dtype, Dtype::Bf16 | Dtype::F32),
                "unsupported Inkling EXL3 support tensor: {name}"
            );
            target += tensor.byte_len();
        }
    }
    ensure!(
        experts == expert_bytes && target + experts == recipe.target_payload_bytes,
        "Inkling EXL3 payload size differs from the manifest"
    );
    Ok(Manifest {
        format: recipe.format,
        source_repo: recipe.source_repository,
        source_revision: recipe.source_revision,
        calibration_sha256: String::new(),
        experts: e,
        layers: (0..cfg.num_hidden_layers).collect(),
        weight_bytes: target + experts,
    })
}
