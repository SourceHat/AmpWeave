//! Clef GGUF layout shared by the Cloudflare and SourceHat decision checkpoints.

use super::{Archive, Tensor, WeightType};
use crate::qwen_hybrid::{Architecture, LayerKind, Rope, TextConfig};
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Contract {
    Clef,
    SourceHatRlcd,
}

mod systemone;
pub use systemone::{Prompt, SystemOne};

#[derive(Serialize)]
pub struct Layout {
    pub contract: Contract,
    pub text: TextConfig,
    pub routing_layers: usize,
    pub joint_layers: usize,
    pub head_width: usize,
    pub head_heads: usize,
    pub head_intermediate: usize,
    pub head_norm_eps: f32,
    pub largest_trunk_matrix: usize,
    pub trunk_bytes: u64,
    /// Decision projections expand to FP32 even if the checkpoint packs them.
    pub head_bytes: u64,
}

impl Layout {
    pub fn read(archive: &Archive) -> Result<Self> {
        use WeightType::{Bf16, F32, Q8_0};
        ensure!(
            archive.string("general.architecture")?.as_deref() == Some("clef")
                && archive.string("clef.decision.type")?.as_deref() == Some("clef")
                && archive.string("tokenizer.ggml.model")?.as_deref() == Some("gpt2")
                && archive.string("tokenizer.ggml.pre")?.as_deref() == Some("qwen35"),
            "expected a Clef decision checkpoint with Qwen3.5 text tokenization"
        );
        let contract = match archive.string("clef.decision.input_contract")?.as_deref() {
            None => Contract::Clef,
            Some("sourcehat-rlcd-v1") => Contract::SourceHatRlcd,
            Some(other) => bail!("unsupported Clef decision contract {other}"),
        };
        let u = |name: &str| -> Result<usize> {
            Ok(archive
                .unsigned(name)?
                .with_context(|| format!("missing {name}"))? as usize)
        };
        let f = |name: &str| -> Result<f32> {
            let v = archive
                .float(name)?
                .with_context(|| format!("missing {name}"))?;
            ensure!(v.is_finite() && v > 0.0, "invalid {name}");
            Ok(v)
        };
        let tensor = |name: &str| -> Result<&Tensor> {
            archive
                .tensors()
                .get(name)
                .with_context(|| format!("missing {name}"))
        };
        let depth = u("clef.block_count")?;
        let rank = u("clef.ssm.time_step_rank")?;
        let d = u("clef.attention.key_length")?;
        let dim = u("clef.rope.dimension_count")?;
        let inner = u("clef.ssm.inner_size")?;
        let groups = u("clef.ssm.group_count")?;
        let state = u("clef.ssm.state_size")?;
        ensure!(
            (1..=128).contains(&depth)
                && rank > 0
                && inner.is_multiple_of(rank)
                && matches!(d, 128 | 256)
                && u("clef.attention.value_length")? == d,
            "invalid Clef backbone dimensions"
        );
        let h = u("clef.embedding_length")?;
        let iv = u("clef.feed_forward_length")?;
        let embedding = tensor("token_embd.weight")?;
        let [_, vocab] = embedding.dimensions.as_slice() else {
            bail!("invalid Clef embedding shape");
        };
        let vocab = (*vocab).try_into()?;
        let text = TextConfig {
            model_type: "qwen3_5_text".into(),
            layer_types: archive
                .bools("clef.attention.recurrent_layers", depth)?
                .into_iter()
                .map(|recurrent| {
                    if recurrent {
                        LayerKind::LinearAttention
                    } else {
                        LayerKind::FullAttention
                    }
                })
                .collect(),
            num_hidden_layers: depth,
            hidden_size: h,
            intermediate_size: iv,
            vocab_size: vocab,
            max_position_embeddings: u("clef.context_length")?,
            eos_token_id: u("tokenizer.ggml.eos_token_id")?.try_into()?,
            tie_word_embeddings: false,
            mtp_num_hidden_layers: 0,
            mtp_use_dedicated_embeddings: false,
            num_attention_heads: u("clef.attention.head_count")?,
            num_key_value_heads: u("clef.attention.head_count_kv")?,
            head_dim: d,
            linear_num_key_heads: groups,
            linear_num_value_heads: rank,
            linear_key_head_dim: state,
            linear_value_head_dim: inner / rank,
            linear_conv_kernel_dim: u("clef.ssm.conv_kernel")?,
            rms_norm_eps: f("clef.attention.layer_norm_rms_epsilon")?,
            rope_parameters: Rope {
                rope_theta: f("clef.rope.freq_base")?.into(),
                partial_rotary_factor: dim as f64 / d as f64,
                rope_type: "default".into(),
                factor: None,
                original_max_position_embeddings: None,
                attention_factor: None,
                beta_fast: None,
                beta_slow: None,
                truncate: None,
                mrope_section: None,
                mrope_interleaved: None,
            },
            hidden_act: "silu".into(),
            attention_bias: false,
            attn_output_gate: true,
            use_sliding_window: false,
            num_experts: None,
        };
        text.validate(Architecture::Qwen)?;

        let mut trunk_bytes = 0;
        let mut largest_trunk_matrix = 0;
        let mut trunk = |name: &str, shape: &[usize], ty: WeightType| -> Result<()> {
            trunk_bytes += checked(archive, name, shape, &[ty])?.bytes;
            if shape.len() == 2
                && ty == Q8_0
                && !matches!(name, "token_embd.weight" | "output.weight")
            {
                largest_trunk_matrix = largest_trunk_matrix.max(shape[0] * shape[1]);
            }
            Ok(())
        };
        trunk("token_embd.weight", &[h, vocab], Q8_0)?;
        trunk("output.weight", &[h, vocab], Q8_0)?;
        trunk("output_norm.weight", &[h], F32)?;
        let (q, kv) = (text.q_width(), text.kv_width());
        let conv = text.conv_width();
        for (i, kind) in text.layer_types.iter().enumerate() {
            let mut layer =
                |name, shape: &[usize], ty| trunk(&format!("blk.{i}.{name}"), shape, ty);
            layer("attn_norm.weight", &[h], F32)?;
            layer("post_attention_norm.weight", &[h], F32)?;
            layer("ffn_up.weight", &[h, iv], Q8_0)?;
            layer("ffn_gate.weight", &[h, iv], Q8_0)?;
            layer("ffn_down.weight", &[iv, h], Q8_0)?;
            match kind {
                LayerKind::FullAttention => {
                    layer("attn_q.weight", &[h, 2 * q], Q8_0)?;
                    layer("attn_k.weight", &[h, kv], Q8_0)?;
                    layer("attn_v.weight", &[h, kv], Q8_0)?;
                    layer("attn_output.weight", &[q, h], Q8_0)?;
                    layer("attn_q_norm.weight", &[d], F32)?;
                    layer("attn_k_norm.weight", &[d], F32)?;
                }
                LayerKind::LinearAttention => {
                    layer("attn_qkv.weight", &[h, conv], Q8_0)?;
                    layer("attn_gate.weight", &[h, inner], Q8_0)?;
                    layer("ssm_out.weight", &[inner, h], Q8_0)?;
                    layer("ssm_alpha.weight", &[h, rank], Q8_0)?;
                    layer("ssm_beta.weight", &[h, rank], Q8_0)?;
                    layer("ssm_a", &[rank], F32)?;
                    layer("ssm_dt.bias", &[rank], F32)?;
                    layer(
                        "ssm_conv1d.weight",
                        &[text.linear_conv_kernel_dim, conv],
                        F32,
                    )?;
                    layer("ssm_norm.weight", &[inner / rank], F32)?;
                }
            }
        }

        let routing_layers = u("clef.decision.routing_block_count")?;
        let joint_layers = u("clef.decision.block_count")?;
        let head_heads = u("clef.decision.head_count")?;
        let head_norm_eps = f("clef.attention.layer_norm_epsilon")?;
        let [_, w] = tensor("decision.proj_memory.weight")?.dimensions.as_slice() else {
            bail!("invalid Clef decision projection");
        };
        let [_, ff] = tensor("dec.blk.0.ffn_up.weight")?.dimensions.as_slice() else {
            bail!("invalid Clef decision FFN projection");
        };
        let (w, ff) = (*w as usize, *ff as usize);
        ensure!(
            (1..=32).contains(&routing_layers)
                && (1..=32).contains(&joint_layers)
                && (1..=128).contains(&head_heads)
                && (32..=8192).contains(&w)
                && w.is_multiple_of(head_heads)
                && (32..=32768).contains(&ff),
            "invalid Clef decision geometry"
        );
        let mut head_bytes = 0;
        let mut check = |name: &str, shape: &[usize]| -> Result<()> {
            checked(archive, name, shape, &[F32, Bf16, Q8_0])?;
            head_bytes += 4 * shape.iter().product::<usize>() as u64;
            Ok(())
        };
        let mut pair = |name: &str, input: usize, output: usize, matrix: bool| -> Result<()> {
            let shape = [input, output];
            check(
                &format!("{name}.weight"),
                if matrix { &shape } else { &shape[..1] },
            )?;
            check(&format!("{name}.bias"), &[output])
        };
        for i in 0..routing_layers + joint_layers {
            let prefix = format!("dec.blk.{i}");
            for block in [
                "cross_attn",
                if i < routing_layers {
                    "cross_attn_norm_kv"
                } else {
                    "attn"
                },
            ] {
                if block == "cross_attn_norm_kv" {
                    pair(&format!("{prefix}.{block}"), w, w, false)?;
                    continue;
                }
                pair(&format!("{prefix}.{block}_norm"), w, w, false)?;
                for x in ["q", "k", "v", "o"] {
                    pair(&format!("{prefix}.{block}_{x}"), w, w, true)?;
                }
            }
            pair(&format!("{prefix}.ffn_norm"), w, w, false)?;
            pair(&format!("{prefix}.ffn_up"), w, ff, true)?;
            pair(&format!("{prefix}.ffn_down"), ff, w, true)?;
        }
        for (name, size) in [
            ("hidden_norm", h),
            ("field_norm", w),
            ("option_norm", w),
            ("option_summary_norm", w),
        ] {
            pair(&format!("decision.{name}"), size, size, false)?;
        }
        pair("decision.scorer", 4 * w, w, true)?;
        let scorer = tensor("decision.scorer_out.weight")?;
        match scorer.dimensions.len() {
            1 => check("decision.scorer_out.weight", &[w])?,
            _ => check("decision.scorer_out.weight", &[w, 1])?,
        }
        check("decision.scorer_out.bias", &[1])?;
        check("decision.scales", &[3])?;
        check("token_types.weight", &[w, 3])?;
        for x in [
            "memory",
            "question",
            "option_question",
            "global",
            "option_context",
            "option_lexical",
        ] {
            check(&format!("decision.proj_{x}.weight"), &[h, w])?;
        }
        Ok(Self {
            contract,
            text,
            routing_layers,
            joint_layers,
            head_width: w,
            head_heads,
            head_intermediate: ff,
            head_norm_eps,
            largest_trunk_matrix,
            trunk_bytes,
            head_bytes,
        })
    }
}

fn checked<'a>(
    archive: &'a Archive,
    name: &str,
    shape: &[usize],
    types: &[WeightType],
) -> Result<&'a Tensor> {
    let tensor = archive
        .tensors()
        .get(name)
        .with_context(|| format!("missing {name}"))?;
    ensure!(
        types.contains(&tensor.ty)
            && tensor
                .dimensions
                .iter()
                .copied()
                .eq(shape.iter().map(|&x| x as u64)),
        "invalid Clef tensor type or shape: {name}"
    );
    Ok(tensor)
}
