use super::Mode;
use crate::model::{Dtype, WeightArchive};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::path::Path;

pub struct DenoiserPack {
    pub weights: WeightArchive,
    pub mode: Mode,
    pub heads_per_output: usize,
    pdd_sigmas: Option<Vec<f64>>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Metadata {
    transformer: Transformer,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Transformer {
    pdd_steps: Option<usize>,
    pdd_sigmas: Option<Vec<f64>>,
}

#[derive(Deserialize)]
struct Quantization {
    format: String,
    convrot: bool,
    convrot_groupsize: usize,
}

impl DenoiserPack {
    pub const LAYERS: usize = 50;
    pub const REFINERS: usize = 2;
    pub const HIDDEN: usize = 5376;
    pub const HEADS: usize = 56;
    pub const HEAD_WIDTH: usize = 128;
    pub const BRANCHES: usize = 14336;
    pub const TIME_DIM: usize = 8;
    pub const VIDEO_PATCH: usize = 96;
    pub const AUDIO_PATCH: usize = 32;

    /// The curve-based INT8 H3 denoiser with its original output heads.
    pub fn open(file: &Path) -> Result<Self> {
        let shard = file
            .file_name()
            .and_then(|n| n.to_str())
            .context("invalid H3 denoiser filename")?;
        let weights = WeightArchive::open_shard(
            file.parent().context("missing H3 denoiser directory")?,
            shard,
        )?;
        let audio = weights.tensors.contains_key("audio_patch_proj.weight");
        let hidden = Self::HIDDEN;
        let heads = weights.tensor("final_layer.video_out.weight")?;
        let num = heads.shape.first().copied().unwrap_or(0);
        ensure!(
            num.is_multiple_of(Self::VIDEO_PATCH) && (1..=64).contains(&(num / Self::VIDEO_PATCH)),
            "invalid MiniMax H3 output head bank"
        );
        let bank = num / Self::VIDEO_PATCH;
        let meta = weights.shard_metadata(shard)?;
        let config: Metadata = meta
            .get("config")
            .map(|value| serde_json::from_str(value))
            .transpose()
            .context("invalid MiniMax H3 checkpoint configuration")?
            .unwrap_or_default();
        let Transformer {
            pdd_steps,
            pdd_sigmas,
        } = config.transformer;
        ensure!(
            pdd_steps.unwrap_or(1) == bank,
            "MiniMax H3 checkpoint metadata and head count differ"
        );
        if let Some(grid) = &pdd_sigmas {
            super::layout::check_grid(grid)?;
            ensure!(
                grid.len() == bank + 1,
                "MiniMax H3 sigma grid and head count differ"
            );
        }
        ensure!(
            audio || bank == 1 || pdd_sigmas.is_some(),
            "missing MiniMax H3 Image PDD grid"
        );
        let bias = if audio { Dtype::F16 } else { Dtype::Bf16 };
        for (name, input, output, kind) in [
            ("condition_proj", 5120, hidden, Dtype::Bf16),
            ("video_patch_proj", Self::VIDEO_PATCH, hidden, Dtype::F32),
            ("final_layer.video_out", hidden, num, Dtype::F32),
        ] {
            Self::affine(&weights, name, input, output, kind, kind)?;
        }
        if audio {
            Self::affine(
                &weights,
                "audio_patch_proj",
                Self::AUDIO_PATCH,
                hidden,
                Dtype::F32,
                Dtype::F32,
            )?;
            Self::affine(
                &weights,
                "final_layer.audio_out",
                hidden,
                bank * Self::AUDIO_PATCH,
                Dtype::F32,
                Dtype::F32,
            )?;
        } else {
            ensure!(
                !weights.tensors.contains_key("final_layer.audio_out.weight"),
                "MiniMax H3 audio head requires an audio input"
            );
        }
        weights.require("adaln_t_table", Dtype::F32, &[1025, Self::TIME_DIM])?;
        weights.require("rope.inv_freq", Dtype::F32, &[16])?;
        weights.require("token_refiner.final_norm.weight", Dtype::Bf16, &[hidden])?;
        weights.require("final_layer.norm.weight", Dtype::Bf16, &[hidden])?;
        Self::affine(
            &weights,
            "final_layer.adaln_proj.linear",
            Self::TIME_DIM,
            2 * hidden,
            Dtype::F16,
            bias,
        )?;
        for i in 0..Self::REFINERS {
            Self::block(&weights, &format!("token_refiner.blocks.{i}"), false)?;
        }
        for i in 0..Self::LAYERS {
            let root = format!("blocks.{i}");
            Self::block(&weights, &root, true)?;
            Self::affine(
                &weights,
                &format!("{root}.adaln_proj.linear"),
                Self::TIME_DIM,
                6 * 3 * hidden,
                Dtype::F16,
                bias,
            )?;
        }
        ensure!(
            !weights
                .tensors
                .contains_key(&format!("blocks.{}.norm1.weight", Self::LAYERS)),
            "unexpected extra MiniMax H3 denoiser layer"
        );
        Ok(Self {
            weights,
            mode: if audio { Mode::Video } else { Mode::Image },
            heads_per_output: bank,
            pdd_sigmas,
        })
    }

    /// The image checkpoint's native decreasing sigma grid, if present.
    pub fn pdd_sigmas(&self) -> Option<&[f64]> {
        self.pdd_sigmas.as_deref()
    }

    fn affine(
        w: &WeightArchive,
        name: &str,
        input: usize,
        output: usize,
        weight: Dtype,
        bias: Dtype,
    ) -> Result<()> {
        w.require(&format!("{name}.weight"), weight, &[output, input])?;
        w.require(&format!("{name}.bias"), bias, &[output])?;
        Ok(())
    }

    fn block(w: &WeightArchive, root: &str, packed: bool) -> Result<()> {
        let hidden = Self::HIDDEN;
        let attn = Self::HEADS * Self::HEAD_WIDTH;
        for (name, width) in [
            ("norm1", hidden),
            ("norm2", hidden),
            ("attn.q_norm", Self::HEAD_WIDTH),
            ("attn.k_norm", Self::HEAD_WIDTH),
        ] {
            w.require(&format!("{root}.{name}.weight"), Dtype::Bf16, &[width])?;
        }
        for (name, input, output) in [
            ("attn.qkv_proj", hidden, 3 * attn),
            ("attn.out_proj", attn, hidden),
            ("mlp.fc1", hidden, 2 * Self::BRANCHES),
            ("mlp.fc2", Self::BRANCHES, hidden),
        ] {
            let key = format!("{root}.{name}");
            let dtype = if packed { Dtype::I8 } else { Dtype::Bf16 };
            w.require(&format!("{key}.weight"), dtype, &[output, input])?;
            if packed {
                w.require(&format!("{key}.weight_scale"), Dtype::F32, &[output, 1])?;
                let tag = format!("{key}.comfy_quant");
                ensure!(
                    w.tensor(&tag)?.dtype == Dtype::U8 && w.tensor(&tag)?.byte_len() <= 1024,
                    "invalid MiniMax H3 quantization metadata"
                );
                let quant: Quantization = serde_json::from_reader(w.open_tensor(&tag)?)?;
                ensure!(
                    quant.format == "int8_tensorwise"
                        && quant.convrot
                        && quant.convrot_groupsize == 256,
                    "unsupported MiniMax H3 projection at {key}"
                );
            }
        }
        Ok(())
    }
}
