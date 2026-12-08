//! Gemma4 ConvRot text archive used by the LTX audio/video conditioner.
use super::{Checkpoint, archive};
use crate::model::{Dtype, WeightArchive};
use anyhow::{Context, Result, anyhow, ensure};
use serde::{Deserialize, Serialize};
use std::{os::unix::fs::FileExt, path::Path};
use tokenizers::Tokenizer;

mod positions;
mod prompt;
pub use positions::{TextPositions, TextRope};
pub use prompt::{TextPrompt, TextTokenizer};

const EMBEDDING_WEIGHT: &str = "model.embed_tokens.weight";

#[derive(Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TextLayerKind {
    SlidingAttention,
    FullAttention,
}

#[derive(Deserialize, Serialize)]
pub struct Gemma4Text {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub bos_token_id: u32,
    pub pad_token_id: u32,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_global_key_value_heads: Option<usize>,
    pub head_dim: usize,
    pub global_head_dim: usize,
    pub sliding_window: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub layer_types: Vec<TextLayerKind>,
    pub rope_parameters: TextRope,
    pub attention_k_eq_v: bool,
    pub num_kv_shared_layers: usize,
    pub hidden_size_per_layer_input: usize,
    pub attention_bias: bool,
    pub enable_moe_block: bool,
    pub hidden_activation: String,
}

#[derive(Serialize)]
pub struct TextLayer {
    pub kind: TextLayerKind,
    pub head_dim: usize,
    pub kv_heads: usize,
    pub shares_key_value_projection: bool,
}

pub struct TextCheckpoint {
    pub weights: WeightArchive,
    pub text: Gemma4Text,
    pub layers: Vec<TextLayer>,
    pub projection_columns: usize,
    pub projection_outputs: [usize; 2],
    pub convrot_matrices: usize,
}

#[derive(Deserialize)]
struct Config {
    text_config: Gemma4Text,
}

#[derive(Deserialize)]
struct Quantization {
    format: String,
    convrot: bool,
    convrot_groupsize: usize,
}

impl TextCheckpoint {
    pub fn open(path: &Path, dit: &Checkpoint) -> Result<Self> {
        let (weights, file) = archive::open(path)?;
        let metadata = weights.shard_metadata(&file)?;
        let Config { text_config: text } = serde_json::from_str(
            metadata
                .get("gemma_config")
                .context("missing LTX Gemma4 config")?,
        )?;
        ensure!(
            text.num_hidden_layers > 0
                && text.layer_types.len() == text.num_hidden_layers
                && text.num_attention_heads > 0
                && text.hidden_size > 0
                && text.intermediate_size > 0
                && text.rms_norm_eps.is_finite()
                && text.rms_norm_eps > 0.0,
            "invalid LTX Gemma4 geometry"
        );
        ensure!(
            text.num_kv_shared_layers == 0
                && text.hidden_size_per_layer_input == 0
                && !text.enable_moe_block
                && !text.attention_bias
                && text.hidden_activation == "gelu_pytorch_tanh",
            "unsupported conditioning Gemma4 variant"
        );
        let h = text.hidden_size;
        weights.require(EMBEDDING_WEIGHT, Dtype::Bf16, &[text.vocab_size, h])?;
        weights.require("model.norm.weight", Dtype::Bf16, &[h])?;
        let layers = text
            .layer_types
            .iter()
            .map(|&kind| {
                let full = kind == TextLayerKind::FullAttention;
                TextLayer {
                    kind,
                    head_dim: if full {
                        text.global_head_dim
                    } else {
                        text.head_dim
                    },
                    kv_heads: if full {
                        text.num_global_key_value_heads
                            .unwrap_or(text.num_key_value_heads)
                    } else {
                        text.num_key_value_heads
                    },
                    shares_key_value_projection: full && text.attention_k_eq_v,
                }
            })
            .collect::<Vec<_>>();
        let mut convrot_matrices = 0;
        let f = text.intermediate_size;
        for (i, layer) in layers.iter().enumerate() {
            ensure!(
                layer.head_dim > 0
                    && layer.head_dim.is_multiple_of(2)
                    && layer.kv_heads > 0
                    && text.num_attention_heads.is_multiple_of(layer.kv_heads),
                "invalid Gemma4 attention geometry"
            );
            let q = text
                .num_attention_heads
                .checked_mul(layer.head_dim)
                .context("Gemma4 query width")?;
            let kv = layer
                .kv_heads
                .checked_mul(layer.head_dim)
                .context("Gemma4 key/value width")?;
            let root = format!("model.layers.{i}");
            for (name, width) in [
                ("input_layernorm.weight", h),
                ("post_attention_layernorm.weight", h),
                ("pre_feedforward_layernorm.weight", h),
                ("post_feedforward_layernorm.weight", h),
                ("self_attn.q_norm.weight", layer.head_dim),
                ("self_attn.k_norm.weight", layer.head_dim),
                ("layer_scalar", 1),
            ] {
                weights.require(&format!("{root}.{name}"), Dtype::Bf16, &[width])?;
            }
            for (name, input, output) in [
                ("self_attn.q_proj", h, q),
                ("self_attn.k_proj", h, kv),
                ("self_attn.v_proj", h, kv),
                ("self_attn.o_proj", q, h),
                ("mlp.gate_proj", h, f),
                ("mlp.up_proj", h, f),
                ("mlp.down_proj", f, h),
            ] {
                if layer.shares_key_value_projection && name == "self_attn.v_proj" {
                    continue;
                }
                let name = format!("{root}.{name}");
                weights.require(&format!("{name}.weight"), Dtype::I8, &[output, input])?;
                weights.require(&format!("{name}.weight_scale"), Dtype::F32, &[output, 1])?;
                let tag = format!("{name}.comfy_quant");
                let tensor = weights.tensor(&tag)?;
                ensure!(tensor.dtype == Dtype::U8, "invalid Gemma4 quantization tag");
                let quant: Quantization = serde_json::from_reader(weights.open_tensor(&tag)?)?;
                ensure!(
                    quant.format == "int8_tensorwise"
                        && quant.convrot
                        && matches!(quant.convrot_groupsize, 4 | 16 | 64 | 256)
                        && input.is_multiple_of(quant.convrot_groupsize),
                    "unsupported Gemma4 ConvRot matrix {name}"
                );
                convrot_matrices += 1;
            }
        }
        let projection_columns = layers
            .len()
            .checked_add(1)
            .and_then(|n| n.checked_mul(h))
            .context("LTX text projection width")?;
        let projection_outputs = [dit.video_text_width, dit.audio_text_width];
        for (stream, width) in ["video", "audio"].into_iter().zip(projection_outputs) {
            let name = format!("text_embedding_projection.{stream}_aggregate_embed");
            weights.require(
                &format!("{name}.weight"),
                Dtype::Bf16,
                &[width, projection_columns],
            )?;
            weights.require(&format!("{name}.bias"), Dtype::Bf16, &[width])?;
        }
        let tokenizer = weights.tensor("tokenizer_json")?;
        ensure!(
            tokenizer.dtype == Dtype::U8 && tokenizer.shape.len() == 1,
            "invalid LTX tokenizer layout"
        );
        Ok(Self {
            weights,
            text,
            layers,
            projection_columns,
            projection_outputs,
            convrot_matrices,
        })
    }

    pub fn tokenizer(&self) -> Result<Tokenizer> {
        Tokenizer::from_bytes(self.weights.read("tokenizer_json")?)
            .map_err(|error| anyhow!("LTX tokenizer: {error}"))
    }

    pub fn prompt_tokenizer(&self) -> Result<TextTokenizer> {
        TextTokenizer::new(self.tokenizer()?, &self.text)
    }

    /// Look up only the requested rows and apply Gemma4's embedding scale in FP32.
    pub fn embeddings(&self, ids: &[u32]) -> Result<Vec<f32>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let width = self.text.hidden_size;
        let vocab = self.text.vocab_size;
        self.weights
            .require(EMBEDDING_WEIGHT, Dtype::Bf16, &[vocab, width])?;
        ensure!(
            ids.iter().all(|&id| (id as usize) < vocab),
            "LTX token outside the Gemma4 vocabulary"
        );
        let elements = ids.len().checked_mul(width).context("LTX embedding size")?;
        let mut output = vec![0.0; elements];
        let (file, offset) = self.weights.open_tensor_file(EMBEDDING_WEIGHT)?;
        let mut bytes = vec![0; width * size_of::<u16>()];
        let scale = (width as f64).sqrt() as f32;

        let mut ordered = ids.iter().copied().zip(0..ids.len()).collect::<Vec<_>>();
        ordered.sort_unstable();
        for occurrences in ordered.chunk_by(|a, b| a.0 == b.0) {
            let (id, first) = occurrences[0];
            file.read_exact_at(&mut bytes, offset + u64::from(id) * (width as u64 * 2))?;
            let start = first * width;
            for (value, word) in output[start..start + width]
                .iter_mut()
                .zip(bytes.chunks_exact(2))
            {
                let bits = u32::from(u16::from_le_bytes([word[0], word[1]]));
                *value = f32::from_bits(bits << 16) * scale;
            }
            for &(_, index) in &occurrences[1..] {
                output.copy_within(start..start + width, index * width);
            }
        }
        Ok(output)
    }
}
