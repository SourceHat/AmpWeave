use super::{Archive, WeightType};
use crate::ampweave::{Inkling, LoopConfig, TextConfig};
use anyhow::{Context, Result, ensure};

const ARCH: &str = "inkling2_loop";
const BOOL: u32 = 7;
const F32: u32 = 6;
const I32: u32 = 5;

#[derive(Debug)]
pub struct InklingExpertBank {
    pub tensor: String,
    pub weight_type: WeightType,
    pub input: usize,
    pub output: usize,
    pub expert_bytes: u64,
}

impl Archive {
    /// Return the original gate/up and down banks for each physical layer.
    pub fn inkling_expert_banks(&self, t: &TextConfig) -> Result<Vec<[InklingExpertBank; 2]>> {
        t.validate_serving()?;
        let e = t.experts();
        let bank = |layer, kind, input, output| -> Result<_> {
            let name = format!("blk.{layer}.ffn_{kind}_exps.weight");
            let tensor = self
                .tensors()
                .get(&name)
                .with_context(|| format!("missing {name}"))?;
            ensure!(
                tensor.dimensions == [input as u64, output as u64, e.count as u64]
                    && tensor.ty.projection_type().is_some(),
                "unsupported Inkling GGUF expert tensor: {name}"
            );
            Ok(InklingExpertBank {
                tensor: name,
                weight_type: tensor.ty,
                input,
                output,
                expert_bytes: tensor.bytes / e.count as u64,
            })
        };
        (0..t.num_hidden_layers)
            .map(|layer| {
                Ok([
                    bank(layer, "gate_up", e.hidden, 2 * e.intermediate)?,
                    bank(layer, "down", e.intermediate, e.hidden)?,
                ])
            })
            .collect()
    }

    /// Derive the fixed-loop text geometry directly from GGUF metadata.
    pub fn inkling_config(&self) -> Result<Inkling> {
        ensure!(
            self.string("general.architecture")?.as_deref() == Some(ARCH),
            "expected an Inkling 2 Loop GGUF"
        );
        let key = |field| format!("{ARCH}.{field}");
        let number = |field| -> Result<usize> {
            let key = key(field);
            Ok(self
                .unsigned(&key)?
                .with_context(|| format!("missing GGUF metadata {key}"))? as usize)
        };
        let float = |field| -> Result<f32> {
            let key = key(field);
            Ok(f32::from_le_bytes(
                self.scalar(&key, F32)?
                    .with_context(|| format!("missing GGUF metadata {key}"))?,
            ))
        };
        let layers = number("block_count")?;
        ensure!(
            (1..=256).contains(&layers),
            "unsupported GGUF physical layer count"
        );
        ensure!(
            self.scalar::<1>(&key("loop.varying"), BOOL)? == Some([0]),
            "variable GGUF loop counts are unsupported"
        );
        let count = |field| -> Result<usize> {
            let values = self.fixed_array::<4>(&key(field), I32, layers)?;
            let first = i32::from_le_bytes(values[0]);
            ensure!(
                first > 0 && values.iter().all(|&x| i32::from_le_bytes(x) == first),
                "nonuniform GGUF head counts are unsupported"
            );
            Ok(first as usize)
        };
        let heads = count("attention.head_count")?;
        let kv_heads = count("attention.head_count_kv")?;
        let head_dim = number("attention.key_length")?;
        let swa_dim = number("attention.key_length_swa")?;
        ensure!(
            number("attention.value_length")? == head_dim
                && number("attention.value_length_swa")? == swa_dim
                && number("rope.dimension_count")? == 0,
            "unsupported Inkling GGUF attention geometry"
        );
        let local =
            self.fixed_array::<1>(&key("attention.sliding_window_pattern"), BOOL, layers)?;
        ensure!(
            local.iter().all(|v| v[0] <= 1),
            "invalid GGUF sliding-window pattern"
        );
        let text_config = TextConfig {
            model_max_length: number("context_length")?,
            num_hidden_layers: layers,
            hidden_size: number("embedding_length")?,
            intermediate_size: number("expert_feed_forward_length")?,
            n_routed_experts: number("expert_count")?,
            num_experts_per_tok: number("expert_used_count")?,
            num_key_value_heads: kv_heads,
            num_attention_heads: heads,
            head_dim,
            swa_num_key_value_heads: kv_heads,
            swa_num_attention_heads: heads,
            swa_head_dim: swa_dim,
            sliding_window_size: number("attention.sliding_window")?,
            sconv_kernel_size: number("shortconv.l_cache")?,
            local_layer_ids: local
                .iter()
                .enumerate()
                .filter_map(|(i, &[v])| (v == 1).then_some(i))
                .collect(),
            loop_config: LoopConfig {
                core_start: number("loop.start")?,
                core_end: number("loop.end")?,
                num_passes: number("loop.count")?,
                gate_rank: number("loop.gate_rank")?,
            },
            mlp_gate_softcap: float("activation.situ_beta")?,
            mlp_up_softcap: float("activation.situ_linear_beta")?,
            route_scale: float("expert_weights_scale")?,
            rms_norm_eps: float("attention.layer_norm_rms_epsilon")?,
            d_rel: number("attention.relative_length")?,
            rel_extent: number("attention.relative_extent")?,
            qk_l2_clip_threshold: float("attention.qk_clip")?,
            rel_l2_clip_threshold: float("attention.relative_clip")?,
            log_scaling_alpha: float("attention.log_scale_alpha")?,
            log_scaling_n_floor: number("attention.log_scale_floor")? as f32,
            n_layers_per_attn_res_block: number("attn_res.block_size")?,
            vocab_size: number("vocab_size")?,
            unpadded_vocab_size: number("vocab_size_unpadded")?,
            final_logit_softcapping: float("final_logit_softcapping")?,
        };
        text_config.validate_serving()?;
        let eos_token_id = self
            .unsigned("tokenizer.ggml.eos_token_id")?
            .context("missing GGUF EOS token")?;
        ensure!(
            (eos_token_id as usize) < text_config.unpadded_vocab_size,
            "GGUF EOS token outside the vocabulary"
        );
        Ok(Inkling {
            model_type: ARCH.into(),
            text_config,
            eos_token_id,
            vision_config: None,
        })
    }
}
