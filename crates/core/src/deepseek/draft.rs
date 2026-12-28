use super::{AttentionLayout, ExpertLayout};
use crate::{
    exl3::LinearSpec,
    model::{Dtype, WeightArchive},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{fs::File, path::Path};

#[derive(Deserialize)]
struct Model {
    model_type: String,
    text_config: Config,
}

#[derive(Deserialize)]
struct Config {
    num_hidden_layers: usize,
    num_nextn_predict_layers: usize,
    n_mtp_layers: Option<usize>,
    vocab_size: usize,
    compress_ratios: Vec<usize>,
    dspark_block_size: usize,
    dspark_noise_token_id: u32,
    dspark_target_layer_ids: Vec<usize>,
    dspark_markov_rank: usize,
    dspark_n_routed_experts: usize,
    dspark_num_experts_per_tok: usize,
    dspark_draft_topk: Option<usize>,
    draft_vocab_size: Option<usize>,
    sample_from_anchor: Option<bool>,
}

#[derive(Clone, Debug, Serialize)]
pub struct DraftLayout {
    pub layers: usize,
    pub target_layers: Vec<usize>,
    pub depth: usize,
    pub noise: u32,
    pub vocab: usize,
    pub rank: usize,
    pub experts: usize,
    pub top: usize,
    pub hidden: usize,
    pub context: usize,
    pub window: usize,
    pub weight_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct DraftRequest {
    pub anchor: u32,
    pub position: usize,
}

fn markov_weights(archive: &WeightArchive, last: &str) -> Result<[String; 2]> {
    // The EXL3 converter renames these two unquantized matrices.
    let original = ["embed", "head"].map(|name| format!("{last}.markov_head.{name}.weight"));
    let packed = ["markov_w1", "markov_w2"].map(|name| format!("{last}.markov_head.{name}.weight"));
    let present = |names: &[String; 2]| {
        names
            .each_ref()
            .map(|key| archive.tensors.contains_key(key))
    };
    match (present(&original), present(&packed)) {
        ([true, true], [false, false]) => Ok(original),
        ([false, false], [true, true]) => Ok(packed),
        _ => anyhow::bail!("unsupported DSpark Markov tensor names"),
    }
}

impl DraftLayout {
    /// Only the draft layers come from the donor. Captures, token IDs, and
    /// hidden states are interpreted by the target, so their layouts must match.
    pub fn open_external(target: &Path, donor: &Path) -> Result<WeightArchive> {
        let config = |root: &Path| -> Result<serde_json::Value> {
            Ok(serde_json::from_reader(File::open(
                root.join("config.json"),
            )?)?)
        };
        let a = config(target)?;
        let b = config(donor)?;
        ensure!(
            a["quantization_config"]["quant_method"] == "fitq"
                && b["quantization_config"]["quant_method"] == "exl3"
                && a["model_type"] == "deepseek_v41"
                && a["model_type"] == b["model_type"]
                && a["text_config"] == b["text_config"]
                && ["bos_token_id", "eos_token_id", "pad_token_id"]
                    .iter()
                    .all(|k| a[*k] == b[*k])
                && crate::sha256_file(&target.join("tokenizer.json"))?
                    == crate::sha256_file(&donor.join("tokenizer.json"))?,
            "external DSpark requires matching EXL3 text geometry and tokenizer for a FITQ target"
        );
        WeightArchive::open(donor)
    }

    pub fn inspect(dir: &Path, archive: &WeightArchive) -> Result<Self> {
        Self::inspect_with_attention(dir, archive, &AttentionLayout::open(dir)?)
    }

    pub fn inspect_with_attention(
        dir: &Path,
        archive: &WeightArchive,
        attention: &AttentionLayout,
    ) -> Result<Self> {
        let model: Model = serde_json::from_reader(File::open(dir.join("config.json"))?)?;
        let c = model.text_config;
        let layers = c.n_mtp_layers.unwrap_or(c.num_nextn_predict_layers);
        let end = c
            .num_hidden_layers
            .checked_add(layers)
            .context("DSpark layer count overflow")?;
        ensure!(
            model.model_type == "deepseek_v41"
                && (1..=8).contains(&layers)
                && c.compress_ratios
                    .get(c.num_hidden_layers..end)
                    .is_some_and(|r| r.iter().all(|&x| x == 0))
                && c.sample_from_anchor.unwrap_or(true)
                && c.draft_vocab_size.unwrap_or(c.vocab_size) == c.vocab_size
                && c.dspark_draft_topk.is_none()
                && (1..=16).contains(&c.dspark_block_size)
                && (2..=262144).contains(&c.vocab_size)
                && (c.dspark_noise_token_id as usize) < c.vocab_size
                && (16..=2048).contains(&c.dspark_markov_rank)
                && (1..=8).contains(&c.dspark_target_layer_ids.len())
                && c.dspark_target_layer_ids
                    .iter()
                    .all(|&i| (1..c.num_hidden_layers).contains(&i))
                && c.dspark_target_layer_ids.windows(2).all(|w| w[0] < w[1])
                && (1..=1024).contains(&c.dspark_n_routed_experts)
                && (1..=c.dspark_n_routed_experts.min(16)).contains(&c.dspark_num_experts_per_tok),
            "unsupported DeepSeek DSpark geometry"
        );
        let h = attention.hidden;
        if archive.fitq().is_some() {
            archive.require(
                "mtp.0.main_proj.weight",
                Dtype::Bf16,
                &[h, c.dspark_target_layer_ids.len() * h],
            )?;
        } else {
            LinearSpec::inspect(
                archive,
                "mtp.0.main_proj",
                c.dspark_target_layer_ids.len() * h,
                h,
            )?;
        }
        archive.require("mtp.0.main_norm.weight", Dtype::Bf16, &[h])?;
        let last = format!("mtp.{}", layers - 1);
        archive.require(&format!("{last}.norm.weight"), Dtype::Bf16, &[h])?;
        let [embed, head] = markov_weights(archive, &last)?;
        archive.require(&embed, Dtype::Bf16, &[c.vocab_size, c.dspark_markov_rank])?;
        let bias = archive.tensor(&head)?;
        ensure!(
            matches!(bias.dtype, Dtype::F16 | Dtype::Bf16)
                && bias.shape == [c.vocab_size, c.dspark_markov_rank],
            "unsupported DSpark Markov bias matrix"
        );
        let bytes = archive
            .tensors
            .iter()
            .filter(|(k, _)| k.starts_with("mtp."))
            .try_fold(0u64, |a, (_, t)| a.checked_add(t.byte_len()))
            .context("DSpark checkpoint span overflow")?;
        Ok(Self {
            layers,
            target_layers: c.dspark_target_layer_ids,
            depth: c.dspark_block_size,
            noise: c.dspark_noise_token_id,
            vocab: c.vocab_size,
            rank: c.dspark_markov_rank,
            experts: c.dspark_n_routed_experts,
            top: c.dspark_num_experts_per_tok,
            hidden: h,
            context: attention.context,
            window: attention.window,
            weight_bytes: bytes,
        })
    }

    pub fn context_width(&self) -> usize {
        self.hidden * self.target_layers.len()
    }

    pub fn markov_weights(&self, archive: &WeightArchive) -> Result<[String; 2]> {
        markov_weights(archive, &format!("mtp.{}", self.layers - 1))
    }

    /// V4.1 names target layer inputs, before the attention runs.
    pub fn capture_after(&self) -> Vec<usize> {
        self.target_layers.iter().map(|&layer| layer - 1).collect()
    }

    pub fn expert_layout(&self, base: ExpertLayout) -> ExpertLayout {
        ExpertLayout {
            layers: self.layers,
            experts: self.experts,
            top: self.top,
            ..base
        }
    }
}
