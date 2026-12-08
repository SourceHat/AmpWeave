//! Resolve the original MTP layer, including a standalone unindexed shard.
use super::{Attention, Checkpoint, Layer, TEXT, TextConfig, layer};
use crate::{
    exl3::LinearSpec,
    model::{Dtype, WeightArchive},
};
use anyhow::{Result, ensure};
use serde::Serialize;
use std::{fs, path::Path};

const SIDECAR: &str = "mtp.safetensors";

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum Storage {
    Indexed,
    Sidecar,
}

#[derive(Serialize)]
pub struct Layout {
    storage: Storage,
    block: Layer,
    input_projection: Option<LinearSpec>,
}

pub fn inspect(dir: &Path) -> Result<Layout> {
    let checkpoint = Checkpoint::open(dir)?;
    Ok(Pack::open(dir, &checkpoint)?.layout)
}

pub struct Pack<'a> {
    pub layout: Layout,
    checkpoint: &'a Checkpoint,
    sidecar: Option<WeightArchive>,
}

impl<'a> Pack<'a> {
    pub fn open(dir: &Path, checkpoint: &'a Checkpoint) -> Result<Self> {
        let sidecar = if checkpoint.weights.files.contains(SIDECAR) {
            None
        } else {
            match fs::symlink_metadata(dir.join(SIDECAR)) {
                Ok(_) => Some(WeightArchive::open_shard(dir, SIDECAR)?),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
                Err(error) => return Err(error.into()),
            }
        };
        let layout = inspect_layout(checkpoint, sidecar.as_ref())?;
        Ok(Self {
            layout,
            checkpoint,
            sidecar,
        })
    }

    pub fn text(&self) -> &TextConfig {
        &self.checkpoint.text
    }

    pub fn weights(&self) -> &WeightArchive {
        self.sidecar.as_ref().unwrap_or(&self.checkpoint.weights)
    }

    pub fn index(&self) -> usize {
        self.layout.block.index
    }

    pub fn payload_bytes(&self) -> u64 {
        self.layout.block.payload_bytes
    }

    pub fn sidecar_file(&self) -> Option<&'static str> {
        self.sidecar.as_ref().map(|_| SIDECAR)
    }
}

fn inspect_layout(checkpoint: &Checkpoint, sidecar: Option<&WeightArchive>) -> Result<Layout> {
    let cfg = &checkpoint.text;
    ensure!(
        cfg.num_nextn_predict_layers == 1,
        "expected one GLM5 MTP layer"
    );
    let index = cfg.num_hidden_layers;
    let prefix = format!("{TEXT}{index}.");
    let in_trunk = checkpoint
        .weights
        .tensors
        .range(prefix.clone()..)
        .next()
        .is_some_and(|(name, _)| name.starts_with(&prefix));
    ensure!(
        in_trunk != sidecar.is_some(),
        "expected exactly one indexed or standalone GLM5 MTP layer"
    );
    let (storage, archive) = match sidecar {
        Some(shard) => {
            ensure!(
                shard.tensors.keys().all(|name| name.starts_with(&prefix)),
                "unexpected tensors in the GLM5 MTP shard"
            );
            (Storage::Sidecar, shard)
        }
        None => (Storage::Indexed, &checkpoint.weights),
    };
    let block = layer(archive, cfg, index, Attention::DeepseekSparseAttention)?;
    ensure!(
        block.routed_experts == cfg.n_routed_experts,
        "GLM5 MTP is missing its EXL3 expert bank"
    );
    let width = cfg.hidden_size;
    for norm in [
        "enorm",
        "hnorm",
        "input_layernorm",
        "post_attention_layernorm",
        "shared_head.norm",
    ] {
        let t = archive.tensor(&format!("{prefix}{norm}.weight"))?;
        ensure!(
            t.shape == [width] && matches!(t.dtype, Dtype::F16 | Dtype::Bf16 | Dtype::F32),
            "invalid GLM5 MTP norm: {norm}"
        );
    }
    let name = format!("{prefix}eh_proj");
    ensure!(
        !archive.tensors.contains_key(&format!("{name}.bias")),
        "unsupported GLM5 MTP input bias"
    );
    let input_projection = if archive.tensors.contains_key(&format!("{name}.trellis")) {
        ensure!(
            !archive.tensors.contains_key(&format!("{name}.weight")),
            "ambiguous GLM5 MTP input projection"
        );
        Some(LinearSpec::inspect(archive, &name, 2 * width, width)?)
    } else {
        let t = archive.tensor(&format!("{name}.weight"))?;
        ensure!(
            t.shape == [width, 2 * width]
                && matches!(t.dtype, Dtype::F16 | Dtype::Bf16 | Dtype::F32),
            "invalid GLM5 MTP dense input projection"
        );
        None
    };
    Ok(Layout {
        storage,
        block,
        input_projection,
    })
}
