//! Read the original EXL3 expert groups without repacking either quant.
use super::{Mlp, Text, json, sha};
use crate::{
    exl3::{Codebook, LinearSpec},
    model::WeightArchive,
    sha256,
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

#[derive(Deserialize)]
struct Source {
    scope: String,
    revision: String,
    source_config_sha256: String,
}

#[derive(Deserialize)]
struct Identity {
    identity: Source,
    layer: usize,
    variant: String,
    bits: Vec<usize>,
}

#[derive(Deserialize)]
struct LayerRecord {
    status: String,
    layer: usize,
    variant: String,
    identity: Identity,
    groups: Vec<GroupRecord>,
}

#[derive(Deserialize)]
struct GroupRecord {
    start: usize,
    receipt_sha256: String,
}

#[derive(Deserialize)]
struct GroupReceipt {
    status: String,
    start: usize,
    identity: Identity,
    experts: Vec<ExpertReceipt>,
    payload: Payload,
}

#[derive(Deserialize)]
struct Payload {
    bytes: u64,
    sha256: String,
}

#[derive(Deserialize)]
struct ExpertReceipt {
    expert: usize,
    bpw: usize,
}

pub struct Group {
    pub start: usize,
    pub weights: WeightArchive,
    pub sha256: String,
    pub sizes: Vec<[LinearSpec; 2]>,
}

pub struct Layer {
    pub groups: Vec<Group>,
    pub bytes: u64,
}

pub struct Pack {
    pub variant: String,
    pub layers: BTreeMap<usize, Layer>,
    pub expert_bits: BTreeMap<usize, usize>,
    pub bytes: u64,
}

impl Identity {
    fn matches(&self, revision: &str, config: &str, layer: usize, variant: &str) -> bool {
        self.identity.scope == "standard_only"
            && self.identity.revision == revision
            && self.identity.source_config_sha256 == config
            && self.layer == layer
            && self.variant == variant
    }
}

impl Pack {
    pub(super) fn open(root: &Path, text: &Text, revision: &str, config_sha: &str) -> Result<Self> {
        let mut layers = BTreeMap::new();
        let mut expert_bits = BTreeMap::new();
        let mut variant = None::<String>;
        let mut bytes = 0;
        let expected = text
            .mlp_layer_types
            .iter()
            .enumerate()
            .filter_map(|(i, kind)| (*kind == Mlp::Sparse).then_some(i))
            .collect::<BTreeSet<_>>();
        let actual = fs::read_dir(root)?
            .filter_map(|entry| {
                entry
                    .ok()?
                    .file_name()
                    .to_str()?
                    .strip_prefix("layer-")?
                    .parse::<usize>()
                    .ok()
            })
            .collect::<BTreeSet<_>>();
        ensure!(
            expected == actual,
            "HY4 expert directory does not cover exactly the routed layers"
        );
        for i in expected {
            let dir = root.join(format!("layer-{i:02}"));
            let manifest: LayerRecord = json(&dir.join("manifest.json"))?;
            let bits = &manifest.identity.bits;
            let name = variant.get_or_insert_with(|| manifest.variant.clone());
            ensure!(
                manifest.status == "verified_expert_layer"
                    && manifest.layer == i
                    && &manifest.variant == name
                    && manifest.identity.matches(revision, config_sha, i, name)
                    && bits.len() == text.n_routed_experts,
                "HY4 expert manifest differs at layer {i}"
            );
            // The catalogue names select the unchanged, per-expert Mul1 codebooks.
            let valid = match name.as_str() {
                "4p875-tp2" => {
                    bits.iter().all(|&b| matches!(b, 4 | 5))
                        && bits.iter().filter(|&&b| b == 4).count() * 8 == bits.len()
                }
                "8p0-tp3" => bits.iter().all(|&b| b == 8),
                _ => false,
            };
            ensure!(valid, "HY4 expert quant selection differs at layer {i}");
            let mut next = 0;
            let mut total = 0;
            let mut groups = Vec::new();
            for group in manifest.groups {
                ensure!(
                    group.start == next && next < bits.len(),
                    "invalid group order in HY4 layer {i}"
                );
                let path = dir.join(format!("experts-{:03}", group.start));
                let receipt = fs::read(path.join("receipt.json"))?;
                ensure!(
                    sha256(&receipt) == group.receipt_sha256,
                    "HY4 group receipt SHA differs in layer {i}"
                );
                let r: GroupReceipt = serde_json::from_slice(&receipt)?;
                let count = r.experts.len();
                ensure!(
                    r.status == "verified_expert_group"
                        && r.start == next
                        && count > 0
                        && count <= bits.len() - next
                        && r.identity.matches(revision, config_sha, i, name)
                        && r.identity.bits == *bits
                        && sha(&r.payload.sha256, 64)
                        && path.join("experts.safetensors").metadata()?.len() == r.payload.bytes,
                    "HY4 expert payload receipt differs in layer {i}"
                );
                let weights = WeightArchive::open_shard(&path, "experts.safetensors")?;
                ensure!(
                    weights.tensors.len() == count * 8,
                    "HY4 expert group has unexpected tensors"
                );
                let (latent, inner) = (text.routed_expert_hidden_size, text.moe_intermediate_size);
                let mut sizes = Vec::with_capacity(count);
                for (offset, e) in r.experts.iter().enumerate() {
                    let id = next + offset;
                    ensure!(
                        e.expert == id && e.bpw == bits[id],
                        "HY4 expert receipt differs at layer {i}, expert {id}"
                    );
                    let gu =
                        LinearSpec::inspect(&weights, &format!("{id}.gate_up"), latent, 2 * inner)?;
                    let down = LinearSpec::inspect(&weights, &format!("{id}.down"), inner, latent)?;
                    ensure!(
                        [gu, down]
                            .iter()
                            .all(|s| s.codebook == Codebook::Mul1 && s.tile_words == 16 * e.bpw),
                        "HY4 expert tile size differs at layer {i}, expert {id}"
                    );
                    sizes.push([gu, down]);
                    *expert_bits.entry(e.bpw).or_insert(0) += 1;
                }
                next += count;
                total += weights.tensors.values().map(|v| v.byte_len()).sum::<u64>();
                groups.push(Group {
                    start: group.start,
                    weights,
                    sha256: r.payload.sha256,
                    sizes,
                });
            }
            ensure!(
                next == text.n_routed_experts,
                "missing experts in HY4 layer {i}"
            );
            layers.insert(
                i,
                Layer {
                    groups,
                    bytes: total,
                },
            );
            bytes += total;
        }
        Ok(Self {
            variant: variant.context("empty HY4 expert pack")?,
            layers,
            expert_bits,
            bytes,
        })
    }

    pub fn layer_bytes(&self, layer: usize) -> u64 {
        self.layers.get(&layer).map_or(0, |layer| layer.bytes)
    }
}
