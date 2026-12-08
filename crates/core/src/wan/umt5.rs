//! Original Wan UMT5 encoder tensors and embedded SentencePiece vocabulary.
use super::open_shard;
use crate::model::{Dtype, WeightArchive};
use anyhow::{Context, Result, ensure};
use half::{bf16, f16};
use sentencepiece::SentencePieceProcessor;
use std::{collections::HashMap, path::Path};

pub struct Umt5Xxl {
    pub weights: WeightArchive,
    tokenizer: SentencePieceProcessor,
    pub dtype: Dtype,
}

pub struct PromptRows {
    /// Only rows with a valid attention key, including EOS.
    pub ids: Vec<u32>,
    /// The denoiser also receives zero-filled rows up to this length.
    pub output_rows: usize,
}

impl Umt5Xxl {
    pub const HIDDEN: usize = 4096;
    pub const HEADS: usize = 64;
    pub const HEAD_WIDTH: usize = 64;
    pub const INTERMEDIATE: usize = 10240;
    pub const LAYERS: usize = 24;
    pub const BUCKETS: usize = 32;
    const VOCAB: usize = 256384;
    const MIN_ROWS: usize = 512;

    pub fn open(path: &Path) -> Result<Self> {
        let weights = open_shard(path)?;
        let dtype = weights.tensor("shared.weight")?.dtype;
        ensure!(
            matches!(dtype, Dtype::F16 | Dtype::Bf16),
            "UMT5 requires FP16 or BF16 tensors"
        );
        let require = |name: &str, shape: &[usize]| weights.require(name, dtype, shape);
        let width = Self::HIDDEN;
        let ff = Self::INTERMEDIATE;
        require("shared.weight", &[Self::VOCAB, width])?;
        require("encoder.final_layer_norm.weight", &[width])?;
        for layer in 0..Self::LAYERS {
            let prefix = format!("encoder.block.{layer}.layer");
            for op in ["q", "k", "v", "o"] {
                require(
                    &format!("{prefix}.0.SelfAttention.{op}.weight"),
                    &[width, width],
                )?;
            }
            require(
                &format!("{prefix}.0.SelfAttention.relative_attention_bias.weight"),
                &[Self::BUCKETS, Self::HEADS],
            )?;
            for norm in [0, 1] {
                require(&format!("{prefix}.{norm}.layer_norm.weight"), &[width])?;
            }
            for (op, shape) in [
                ("wi_0", [ff, width]),
                ("wi_1", [ff, width]),
                ("wo", [width, ff]),
            ] {
                require(&format!("{prefix}.1.DenseReluDense.{op}.weight"), &shape)?;
            }
        }
        let proto = weights.tensor("spiece_model")?;
        ensure!(
            proto.dtype == Dtype::U8 && proto.shape.len() == 1 && proto.byte_len() > 0,
            "invalid embedded Wan SentencePiece payload"
        );
        let tokenizer =
            SentencePieceProcessor::from_serialized_proto(&weights.read("spiece_model")?)?;
        ensure!(
            tokenizer.pad_id() == Some(0)
                && tokenizer.eos_id() == Some(1)
                && tokenizer.len() <= Self::VOCAB,
            "Wan SentencePiece metadata does not match its embedding table"
        );
        Ok(Self {
            weights,
            tokenizer,
            dtype,
        })
    }

    pub fn tokenize(&self, text: &str) -> Result<PromptRows> {
        let mut ids = self
            .tokenizer
            .encode(text)?
            .into_iter()
            .map(|piece| piece.id)
            .collect::<Vec<_>>();
        ids.push(1);
        let output_rows = ids.len().max(Self::MIN_ROWS);
        Ok(PromptRows { ids, output_rows })
    }

    /// Read and expand only requested rows. The 2 GiB embedding table stays on disk.
    pub fn embeddings(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let width = Self::HIDDEN;
        let capacity = ids
            .len()
            .checked_mul(width)
            .context("Wan prompt span overflow")?;
        let bytes = 2 * width;
        let mut out = Vec::with_capacity(capacity);
        let mut offsets = HashMap::new();
        for &id in ids {
            ensure!(
                (id as usize) < Self::VOCAB,
                "Wan token outside the embedding table"
            );
            if let Some(&start) = offsets.get(&id) {
                out.extend_from_within(start..start + width);
            } else {
                offsets.insert(id, out.len());
                let data = self.weights.read_slice(
                    "shared.weight",
                    u64::from(id) * bytes as u64,
                    bytes,
                )?;
                out.extend(
                    data.chunks_exact(2)
                        .map(|word| self.word(u16::from_le_bytes([word[0], word[1]]))),
                );
            }
        }
        Ok(out)
    }

    pub fn word(&self, bits: u16) -> f32 {
        if self.dtype == Dtype::Bf16 {
            bf16::from_bits(bits).to_f32()
        } else {
            f16::from_bits(bits).to_f32()
        }
    }
}

/// Bidirectional buckets use key position minus query position.
pub fn relative_bucket(delta: i32) -> u8 {
    let distance = delta.unsigned_abs().min(128);
    let bucket = if distance < 8 {
        distance
    } else {
        (8 + ((distance as f32 / 8.).ln() / 16_f32.ln() * 8.) as u32).min(15)
    } as u8;
    if delta > 0 { bucket + 16 } else { bucket }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn umt5_uses_direction_and_saturating_log_distance() {
        let cuts = [
            (0, 0),
            (1, 17),
            (-7, 7),
            (8, 24),
            (-11, 8),
            (-12, 9),
            (16, 26),
            (-32, 12),
            (64, 30),
            (128, 31),
            (i32::MIN, 15),
        ];
        for (delta, expected) in cuts {
            assert_eq!(relative_bucket(delta), expected);
        }
    }
}
