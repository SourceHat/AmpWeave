use crate::{
    exl3::LinearSpec,
    model::{Dtype, WeightArchive},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{fs::File, ops::Range, path::Path};

#[derive(Deserialize)]
struct Model {
    model_type: String,
    text_config: Config,
}

#[derive(Deserialize)]
struct Config {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    qk_rope_head_dim: usize,
    q_lora_rank: usize,
    o_lora_rank: usize,
    o_groups: usize,
    sliding_window: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    compress_ratios: Vec<u8>,
    kv_source_layer_ids: Vec<usize>,
    index_source_layer_ids: Vec<usize>,
    index_n_heads: usize,
    index_head_dim: usize,
    index_topk: usize,
    candidate_source_layer_id: Option<usize>,
    candidate_topk_blocks: Option<usize>,
    candidate_block_size: Option<usize>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[repr(u8)]
pub enum Compression {
    PerToken = 1,
    GatedPair = 2,
}

impl Compression {
    pub fn stride(self) -> usize {
        self as usize
    }

    pub fn span(self, start: usize, tokens: usize) -> Result<CompressedSpan> {
        let end = start
            .checked_add(tokens)
            .context("DeepSeek chunk overflow")?;
        ensure!(tokens > 0, "empty DeepSeek compression chunk");
        let stride = self.stride();
        Ok(CompressedSpan {
            stride,
            rows: start / stride..end / stride,
            first_close: stride - 1 - start % stride,
            needs_pending: self == Self::GatedPair && !start.is_multiple_of(2),
            pending_row: (self == Self::GatedPair && !end.is_multiple_of(2)).then_some(tokens - 1),
        })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompressedSpan {
    pub stride: usize,
    pub rows: Range<usize>,
    /// Input row closing the first complete group; unused when rows is empty.
    pub first_close: usize,
    pub needs_pending: bool,
    pub pending_row: Option<usize>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct SharedAttention {
    pub compression: Compression,
    /// Owns both the compressed latent and the index keys projected from it.
    pub kv_source: usize,
    /// Publishes the selected index rows; it does not necessarily own index keys.
    pub index_source: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct CandidateBlocks {
    pub source: usize,
    pub size: usize,
    pub top: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct LayerAttention {
    pub layer: usize,
    pub shared: Option<SharedAttention>,
}

impl LayerAttention {
    pub fn writes_kv(self) -> bool {
        self.shared.is_some_and(|s| s.kv_source == self.layer)
    }

    pub fn selects_rows(self) -> bool {
        self.shared.is_some_and(|s| s.index_source == self.layer)
    }
}

#[derive(Debug, Serialize)]
pub struct AttentionLayout {
    pub hidden: usize,
    pub context: usize,
    pub query_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub query_rank: usize,
    pub output_rank: usize,
    pub output_groups: usize,
    pub window: usize,
    pub epsilon: f32,
    pub index_heads: usize,
    pub index_dim: usize,
    pub index_top: usize,
    pub candidates: Option<CandidateBlocks>,
    pub layers: Vec<LayerAttention>,
}

#[derive(Debug, Serialize)]
pub struct StateRows {
    pub sliding_rows: usize,
    pub compressed_rows: usize,
    pub index_key_rows: usize,
    /// Ratio-two compressors retain one projected KV row and one gate row per slot.
    pub pending_words_f32: usize,
}

impl AttentionLayout {
    pub fn open(root: &Path) -> Result<Self> {
        let model: Model = serde_json::from_reader(File::open(root.join("config.json"))?)?;
        ensure!(
            model.model_type == "deepseek_v41",
            "expected DeepSeek V4.1 checkpoint"
        );
        Self::from_config(model.text_config)
    }

    fn from_config(c: Config) -> Result<Self> {
        let layers = c.num_hidden_layers;
        ensure!(
            (1..=256).contains(&layers)
                && c.compress_ratios.len() >= layers
                && c.compress_ratios[..layers].iter().all(|&r| r <= 2)
                && c.num_key_value_heads == 1
                && c.head_dim == 512
                && c.qk_rope_head_dim == 64
                && (1..=128).contains(&c.num_attention_heads)
                && c.o_groups != 0
                && c.num_attention_heads.is_multiple_of(c.o_groups)
                && (128..=32768).contains(&c.hidden_size)
                && c.hidden_size.is_multiple_of(128)
                && (128..=8192).contains(&c.q_lora_rank)
                && c.q_lora_rank.is_multiple_of(128)
                && (128..=8192).contains(&c.o_lora_rank)
                && c.o_lora_rank.is_multiple_of(128)
                && (1..=128).contains(&c.index_n_heads)
                && c.index_head_dim == 128
                && c.index_topk != 0
                && c.sliding_window != 0
                && c.sliding_window <= c.max_position_embeddings
                && c.rms_norm_eps.is_finite()
                && c.rms_norm_eps > 0.,
            "unsupported DeepSeek V4.1 attention geometry"
        );
        let valid_sources = |ids: &[usize]| {
            ids.windows(2).all(|w| w[0] < w[1])
                && ids.iter().all(|&i| i < layers && c.compress_ratios[i] > 0)
        };
        ensure!(
            valid_sources(&c.kv_source_layer_ids)
                && valid_sources(&c.index_source_layer_ids)
                && c.kv_source_layer_ids
                    .iter()
                    .all(|id| c.index_source_layer_ids.binary_search(id).is_ok()),
            "invalid DeepSeek shared attention sources"
        );
        let candidates = match (
            c.candidate_source_layer_id,
            c.candidate_block_size,
            c.candidate_topk_blocks,
        ) {
            (None, None, None) => None,
            (Some(source), Some(size), Some(top)) => {
                ensure!(
                    size.is_power_of_two()
                        && top > 0
                        && top.checked_mul(size).is_some()
                        && c.index_source_layer_ids.binary_search(&source).is_ok(),
                    "invalid DeepSeek candidate blocks"
                );
                Some(CandidateBlocks { source, size, top })
            }
            _ => anyhow::bail!("incomplete DeepSeek candidate-block config"),
        };
        let mut out = Vec::with_capacity(layers);
        let (mut kv, mut index) = (None, None);
        for layer in 0..layers {
            if c.kv_source_layer_ids.binary_search(&layer).is_ok() {
                kv = Some(layer);
            }
            if c.index_source_layer_ids.binary_search(&layer).is_ok() {
                index = Some(layer);
            }
            let ratio = c.compress_ratios[layer];
            let shared = if ratio == 0 {
                None
            } else {
                let kv_source = kv.context("missing DeepSeek compressed KV source")?;
                let index_source = index.context("missing DeepSeek index source")?;
                ensure!(
                    kv_source <= index_source
                        && c.compress_ratios[kv_source] == ratio
                        && c.compress_ratios[index_source] == ratio,
                    "incompatible DeepSeek attention sources at layer {layer}"
                );
                Some(SharedAttention {
                    compression: if ratio == 1 {
                        Compression::PerToken
                    } else {
                        Compression::GatedPair
                    },
                    kv_source,
                    index_source,
                })
            };
            out.push(LayerAttention { layer, shared });
        }
        if let Some(candidates) = candidates {
            let publisher = out[candidates.source]
                .shared
                .context("candidate source has no shared cache")?;
            ensure!(
                out.iter()
                    .skip(candidates.source + 1)
                    .filter(|l| l.selects_rows())
                    .all(|l| l.shared.is_some_and(|s| s.kv_source == publisher.kv_source)),
                "candidate-block reuse across unrelated DeepSeek caches"
            );
        }
        Ok(Self {
            hidden: c.hidden_size,
            context: c.max_position_embeddings,
            query_heads: c.num_attention_heads,
            head_dim: c.head_dim,
            rotary_dim: c.qk_rope_head_dim,
            query_rank: c.q_lora_rank,
            output_rank: c.o_lora_rank,
            output_groups: c.o_groups,
            window: c.sliding_window,
            epsilon: c.rms_norm_eps,
            index_heads: c.index_n_heads,
            index_dim: c.index_head_dim,
            index_top: c.index_topk,
            candidates,
            layers: out,
        })
    }

    /// Logical rows for an aligned shared pool. Padding, snapshots, and kernel scratch are separate.
    pub fn state_rows(&self, pool: usize, page: usize, slots: usize) -> Result<StateRows> {
        ensure!(
            page >= 2
                && page.is_multiple_of(2)
                && pool > 0
                && pool.is_multiple_of(page)
                && slots > 0,
            "invalid DeepSeek cache pool geometry"
        );
        let (mut compressed_rows, mut pairs) = (0usize, 0usize);
        for l in self.layers.iter().filter(|l| l.writes_kv()) {
            let mode = l.shared.context("missing compressed cache")?.compression;
            compressed_rows = compressed_rows
                .checked_add(pool / mode.stride())
                .context("compressed row overflow")?;
            pairs += usize::from(mode == Compression::GatedPair);
        }
        let sliding_rows = slots
            .checked_mul(self.layers.len())
            .and_then(|n| n.checked_mul(self.window))
            .context("sliding row overflow")?;
        let pending_words_f32 = slots
            .checked_mul(pairs)
            .and_then(|n| n.checked_mul(2 * self.head_dim))
            .context("compression state overflow")?;
        Ok(StateRows {
            sliding_rows,
            compressed_rows,
            index_key_rows: compressed_rows,
            pending_words_f32,
        })
    }

    /// Check the actual EXL3 projection and BF16 norm geometry for every target layer.
    pub fn validate_weights(&self, weights: &WeightArchive) -> Result<usize> {
        let h = self.hidden;
        let d = self.head_dim;
        let grouped_input = (self.query_heads / self.output_groups) * d;
        let mut checked = 0;
        for l in &self.layers {
            let root = format!("layers.{}.attn", l.layer);
            let mut matrix = |suffix: &str, k, n| -> Result<()> {
                let name = format!("{root}.{suffix}");
                if let Some(m) = weights.fitq() {
                    use crate::fitq::Kind;
                    let r = m.get(&format!("{name}.weight"))?;
                    ensure!(
                        r.shape == [n, k]
                            && match r.kind {
                                Kind::Exact => r.dtype == Some(Dtype::Bf16),
                                Kind::Packed | Kind::Plain8 =>
                                    r.rot_in == Some(128) && matches!(r.rot_out, Some(1 | 128)),
                                _ => false,
                            },
                        "unsupported FITQ attention matrix: {name}"
                    );
                } else if suffix == "indexer.wk"
                    && weights.tensors.contains_key(&format!("{name}.weight"))
                {
                    ensure!(
                        !weights.tensors.contains_key(&format!("{name}.trellis")),
                        "ambiguous DeepSeek index key projection"
                    );
                    weights.require(&format!("{name}.weight"), Dtype::Bf16, &[n, k])?;
                } else {
                    LinearSpec::inspect(weights, &name, k, n)?;
                }
                checked += 1;
                Ok(())
            };
            let check = |suffix: &str, dtype, dims: &[usize]| {
                weights.require(&format!("{root}.{suffix}"), dtype, dims)
            };
            matrix("wq_a", h, self.query_rank)?;
            matrix("wq_b", self.query_rank, self.query_heads * d)?;
            matrix("wkv", h, d)?;
            if weights.fitq().is_some() {
                matrix("wo_a", grouped_input, self.output_rank * self.output_groups)?;
            } else {
                for group in 0..self.output_groups {
                    matrix(
                        &format!("wo_a.slice.{group}"),
                        grouped_input,
                        self.output_rank,
                    )?;
                }
            }
            matrix("wo_b", self.output_groups * self.output_rank, h)?;
            check("attn_sink", Dtype::F32, &[self.query_heads])?;
            check("q_norm.weight", Dtype::Bf16, &[self.query_rank])?;
            check("kv_norm.weight", Dtype::Bf16, &[d])?;
            if let Some(shared) = l.shared.filter(|_| l.writes_kv()) {
                matrix("compressor.wkv", h, d)?;
                if shared.compression == Compression::GatedPair {
                    matrix("compressor.wgate", h, d)?;
                }
                check("compressor.norm.weight", Dtype::Bf16, &[d])?;
                matrix("indexer.wk", d, self.index_dim)?;
                check("indexer.k_norm.weight", Dtype::Bf16, &[self.index_dim])?;
            }
            if l.selects_rows() {
                matrix(
                    "indexer.wq_b",
                    self.query_rank,
                    self.index_heads * self.index_dim,
                )?;
                check(
                    "indexer.weights_proj.weight",
                    if weights.fitq().is_some() {
                        Dtype::Bf16
                    } else {
                        Dtype::F16
                    },
                    &[self.index_heads, h],
                )?;
            }
        }
        Ok(checked)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairs_close_once_across_each_chunk_split() -> Result<()> {
        let mode = Compression::GatedPair;
        for split in 1..12 {
            let a = mode.span(0, split)?;
            let b = mode.span(split, 12 - split)?;
            let rows: Vec<_> = a.rows.clone().chain(b.rows.clone()).collect();
            assert_eq!(rows, (0..6).collect::<Vec<_>>());
            assert_eq!(a.pending_row.is_some(), b.needs_pending);
            assert_eq!(b.pending_row, None);
            for (base, span) in [(0, a), (split, b)] {
                for (j, row) in span.rows.enumerate() {
                    assert_eq!(base + span.first_close + j * span.stride, 2 * row + 1);
                }
            }
        }
        assert!(mode.span(usize::MAX, 2).is_err());
        Ok(())
    }
}
