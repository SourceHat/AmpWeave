use super::{Architecture, TextConfig, TextPack};
use crate::{
    ampweave::vision::ImageInput,
    exl3::LinearSpec,
    model::{Dtype, WeightArchive},
};
use anyhow::{Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use half::{bf16, f16};
use image::{ImageFormat, ImageReader, RgbImage, imageops::FilterType};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::Cursor,
    path::Path,
};

const PREFIX: &str = "model.visual";

#[derive(Debug, Deserialize, Serialize)]
pub struct Config {
    pub model_type: String,
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_position_embeddings: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub out_hidden_size: usize,
    hidden_act: String,
    deepstack_visual_indexes: Vec<usize>,
}

impl Config {
    pub fn patch_width(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size.pow(2)
    }

    pub fn padded_intermediate(&self) -> usize {
        self.intermediate_size.next_multiple_of(128)
    }

    pub fn merged_width(&self) -> usize {
        self.hidden_size * self.spatial_merge_size.pow(2)
    }

    fn validate(&self, model_type: &str, text_hidden: usize) -> Result<()> {
        ensure!(
            self.model_type == model_type
                && self.hidden_act == "gelu_pytorch_tanh"
                && self.deepstack_visual_indexes.is_empty()
                && (1..=64).contains(&self.depth)
                && (128..=8192).contains(&self.hidden_size)
                && self.hidden_size.is_multiple_of(128)
                && (128..=32768).contains(&self.intermediate_size)
                && (1..=64).contains(&self.num_heads)
                && self.hidden_size.is_multiple_of(self.num_heads * 4)
                && (16..=16384).contains(&self.num_position_embeddings)
                && self.num_position_embeddings.isqrt().pow(2) == self.num_position_embeddings
                && self.in_channels == 3
                && (1..=32).contains(&self.patch_size)
                && (1..=4).contains(&self.temporal_patch_size)
                && (1..=4).contains(&self.spatial_merge_size)
                && self.out_hidden_size == text_hidden,
            "unsupported Qwen vision geometry"
        );
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct PixelBudget {
    shortest_edge: usize,
    longest_edge: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Processor {
    image_processor_type: String,
    patch_size: usize,
    temporal_patch_size: usize,
    merge_size: usize,
    image_mean: [f64; 3],
    image_std: [f64; 3],
    rescale_factor: f64,
    size: PixelBudget,
    resample: u8,
    do_convert_rgb: bool,
    do_resize: bool,
    do_rescale: bool,
    do_normalize: bool,
}

pub struct Image {
    /// Patch rows in merge-group order. Each row is channel, frame, pixel.
    pub patches: Vec<u16>,
    pub grid: [usize; 3],
    pub text_tokens: usize,
}

#[derive(Clone, Copy)]
pub struct ImageSpan {
    pub first: usize,
    pub rows: usize,
    pub cols: usize,
}

impl ImageSpan {
    pub fn positions(spans: impl IntoIterator<Item = Self>, index: usize) -> [i32; 3] {
        let mut removed = 0;
        for span in spans {
            if index < span.first {
                break;
            }
            let offset = index - span.first;
            let length = span.rows * span.cols;
            let base = span.first - removed;
            if offset < length {
                return [
                    base as i32,
                    (base + offset / span.cols) as i32,
                    (base + offset % span.cols) as i32,
                ];
            }
            removed += length - span.rows.max(span.cols);
        }
        [(index - removed) as i32; 3]
    }
}

impl Processor {
    pub(crate) fn open_fast(path: &Path, geometry: [usize; 3]) -> Result<Self> {
        let processor = Self::read_fast(path)?;
        processor.validate(geometry)?;
        Ok(processor)
    }

    fn validate(&self, geometry: [usize; 3]) -> Result<()> {
        let [patch, temporal, merge] = geometry;
        ensure!(
            matches!(
                self.image_processor_type.as_str(),
                "Qwen2VLImageProcessor" | "Qwen2VLImageProcessorFast"
            ) && self.patch_size == patch
                && self.temporal_patch_size == temporal
                && self.merge_size == merge
                && self.resample == 3
                && self.do_convert_rgb
                && self.do_resize
                && self.do_rescale
                && self.do_normalize
                && self.image_mean.iter().all(|v| v.is_finite())
                && self.image_std.iter().all(|v| v.is_finite() && *v > 0.)
                && self.rescale_factor.is_finite()
                && self.rescale_factor > 0.
                && (self.patch_size * self.merge_size).pow(2) <= self.size.shortest_edge
                && self.size.shortest_edge <= self.size.longest_edge
                && self.size.longest_edge <= 1 << 26,
            "unsupported Qwen2-VL image processor"
        );
        Ok(())
    }

    fn read_fast(path: &Path) -> Result<Self> {
        use serde_json::{Map, Value, json};
        let mut metadata: Map<String, Value> = serde_json::from_reader(File::open(path)?)?;
        ensure!(
            metadata.get("image_processor_type").and_then(Value::as_str)
                == Some("Qwen2VLImageProcessorFast"),
            "unsupported Flash Next image processor"
        );
        // These defaults are implicit in the original Qwen3-VL processor.
        for (name, value) in [
            ("resample", json!(3)),
            ("rescale_factor", json!(1. / 255.)),
            ("do_convert_rgb", json!(true)),
            ("do_resize", json!(true)),
            ("do_rescale", json!(true)),
            ("do_normalize", json!(true)),
        ] {
            metadata.entry(name).or_insert(value);
        }
        Ok(serde_json::from_value(Value::Object(metadata))?)
    }

    /// The Qwen2.5-VL processor records its pixel bounds as flat fields.
    pub(crate) fn read_legacy(path: &Path, geometry: [usize; 3]) -> Result<Self> {
        #[derive(Deserialize)]
        struct Metadata {
            image_processor_type: String,
            patch_size: usize,
            temporal_patch_size: usize,
            merge_size: usize,
            image_mean: [f64; 3],
            image_std: [f64; 3],
            min_pixels: usize,
            max_pixels: usize,
        }
        let cfg: Metadata = serde_json::from_reader(File::open(path)?)?;
        let processor = Self {
            image_processor_type: cfg.image_processor_type,
            patch_size: cfg.patch_size,
            temporal_patch_size: cfg.temporal_patch_size,
            merge_size: cfg.merge_size,
            image_mean: cfg.image_mean,
            image_std: cfg.image_std,
            size: PixelBudget {
                shortest_edge: cfg.min_pixels,
                longest_edge: cfg.max_pixels,
            },
            rescale_factor: 1. / 255.,
            resample: 3,
            do_convert_rgb: true,
            do_resize: true,
            do_rescale: true,
            do_normalize: true,
        };
        processor.validate(geometry)?;
        Ok(processor)
    }

    pub fn resize(&self, width: usize, height: usize) -> Result<(usize, usize)> {
        let factor = self.patch_size * self.merge_size;
        ensure!(
            factor > 0
                && width.min(height) >= factor
                && width.max(height) <= width.min(height).saturating_mul(200),
            "invalid image size or aspect ratio"
        );
        let f = factor as f64;
        let (w, h) = (width as f64, height as f64);
        let mut wr = (w / f).round_ties_even();
        let mut hr = (h / f).round_ties_even();
        let pixels = wr * hr * f * f;
        if pixels > self.size.longest_edge as f64 {
            let beta = (w * h / self.size.longest_edge as f64).sqrt();
            wr = (w / beta / f).floor().max(1.);
            hr = (h / beta / f).floor().max(1.);
        } else if pixels < self.size.shortest_edge as f64 {
            let beta = (self.size.shortest_edge as f64 / (w * h)).sqrt();
            wr = (w * beta / f).ceil();
            hr = (h * beta / f).ceil();
        }
        let (width, height) = (wr as usize * factor, hr as usize * factor);
        ensure!(
            width * height <= self.size.longest_edge,
            "resized image exceeds the checkpoint pixel budget"
        );
        Ok((width, height))
    }

    pub fn prepare_rgb(&self, input: &RgbImage) -> Result<Image> {
        self.prepare_rgb_with(input, false, |v| f16::from_f32(v).to_bits())
    }

    pub(crate) fn prepare_rgb_bf16(&self, input: &RgbImage) -> Result<Image> {
        self.prepare_rgb_with(input, true, |v| bf16::from_f32(v).to_bits())
    }

    fn prepare_rgb_with(
        &self,
        input: &RgbImage,
        fused_rescale: bool,
        cast: impl Fn(f32) -> u16,
    ) -> Result<Image> {
        let (width, height) = self.resize(input.width() as usize, input.height() as usize)?;
        let resized;
        let rgb = if (width, height) == (input.width() as usize, input.height() as usize) {
            input
        } else {
            resized =
                image::imageops::resize(input, width as u32, height as u32, FilterType::CatmullRom);
            &resized
        };
        let p = self.patch_size;
        let group = p * self.merge_size;
        let fused = self.image_mean.map(|v| (v / self.rescale_factor) as f32);
        let fused_std = self.image_std.map(|v| (v / self.rescale_factor) as f32);
        let mut patches = Vec::with_capacity(width * height * 3 * self.temporal_patch_size);
        for by in (0..height).step_by(group) {
            for bx in (0..width).step_by(group) {
                for py in (0..group).step_by(p) {
                    for px in (0..group).step_by(p) {
                        for ch in 0..3 {
                            for _ in 0..self.temporal_patch_size {
                                for y in by + py..by + py + p {
                                    for x in bx + px..bx + px + p {
                                        let value =
                                            f32::from(rgb.get_pixel(x as u32, y as u32)[ch]);
                                        let normalized = if fused_rescale {
                                            (value - fused[ch]) / fused_std[ch]
                                        } else {
                                            (value * self.rescale_factor as f32
                                                - self.image_mean[ch] as f32)
                                                / self.image_std[ch] as f32
                                        };
                                        patches.push(cast(normalized));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(Image {
            patches,
            grid: [1, height / p, width / p],
            text_tokens: (height / group) * (width / group),
        })
    }

    pub fn prepare_rgb8(&self, width: u32, height: u32, pixels: Vec<u8>) -> Result<Image> {
        let input = RgbImage::from_raw(width, height, pixels)
            .ok_or_else(|| anyhow::anyhow!("RGB image span differs from its dimensions"))?;
        self.prepare_rgb(&input)
    }

    pub fn max_tokens(&self) -> usize {
        self.size.longest_edge / (self.patch_size * self.merge_size).pow(2)
    }

    pub fn inlined(&self, uri: &str, tokens_left: usize) -> Result<ImageInput> {
        let Some((media, content)) = uri.split_once(";base64,") else {
            anyhow::bail!("use a base64 data URL for images");
        };
        let format = match media {
            "data:image/png" => ImageFormat::Png,
            "data:image/jpeg" => ImageFormat::Jpeg,
            _ => anyhow::bail!("expected an inline PNG or JPEG"),
        };
        let bytes = STANDARD.decode(content)?;
        let input = || ImageReader::with_format(Cursor::new(&bytes), format);
        let (width, height) = input().into_dimensions()?;
        let (w, h) = self.resize(width as usize, height as usize)?;
        ensure!(
            w * h / (self.patch_size * self.merge_size).pow(2) <= tokens_left,
            "request exceeds the vision patch budget"
        );
        let rgba = input().decode()?.into_rgba8();
        let rgb = RgbImage::from_fn(width, height, |x, y| {
            let p = rgba.get_pixel(x, y).0;
            let alpha = u16::from(p[3]);
            image::Rgb(std::array::from_fn(|i| {
                ((u16::from(p[i]) * alpha + 255 * (255 - alpha) + 127) / 255) as u8
            }))
        });
        let prepared = self.prepare_rgb(&rgb)?;
        Ok(ImageInput {
            embeddings: None,
            patches: prepared.patches,
            patch_rows: prepared.grid[1],
            patch_cols: prepared.grid[2],
            first_token: 0,
            tokens: prepared.text_tokens,
            digest: crate::sha_bytes(&bytes),
        })
    }
}

#[derive(Debug, Deserialize)]
struct VisionMetadata {
    vision_config: Config,
    image_token_id: u32,
    vision_start_token_id: u32,
    vision_end_token_id: u32,
}

pub struct Layout {
    pub host_encoder: bool,
    pub config: Config,
    pub processor: Processor,
    pub special_ids: [u32; 3],
    pub projections: BTreeMap<String, LinearSpec>,
    /// Dense visual projections are kept separate from EXL3 text weights.
    pub dense: BTreeSet<String>,
    pub weight_bytes: u64,
}

impl Layout {
    pub fn inspect(pack: &TextPack, dir: &Path) -> Result<Self> {
        ensure!(
            pack.architecture == Architecture::SenseNova,
            "unsupported hybrid vision model"
        );
        Self::inspect_weights(dir, &pack.config, &pack.weights, "qwen3_5_vision")
    }

    pub fn inspect_flash_next(
        dir: &Path,
        text: &TextConfig,
        weights: &WeightArchive,
    ) -> Result<Self> {
        ensure!(
            matches!(
                text.model_type.as_str(),
                "qwen4_exp_text" | "qwen4_moe_text"
            ),
            "expected Flash Next text configuration"
        );
        let model_type = if text.model_type == "qwen4_exp_text" {
            "qwen4_exp"
        } else {
            "qwen4_moe_vision"
        };
        Self::inspect_weights(dir, text, weights, model_type)
    }

    fn inspect_weights(
        dir: &Path,
        text: &TextConfig,
        weights: &WeightArchive,
        model_type: &str,
    ) -> Result<Self> {
        let metadata: VisionMetadata =
            serde_json::from_reader(File::open(dir.join("config.json"))?)?;
        let cfg = metadata.vision_config;
        cfg.validate(model_type, text.hidden_size)?;
        let ids = [
            metadata.vision_start_token_id,
            metadata.image_token_id,
            metadata.vision_end_token_id,
        ];
        ensure!(
            ids.iter().all(|id| (*id as usize) < text.vocab_size)
                && ids[0] != ids[1]
                && ids[0] != ids[2]
                && ids[1] != ids[2],
            "invalid vision token IDs"
        );
        let path = dir.join("preprocessor_config.json");
        let processor = if matches!(model_type, "qwen4_exp" | "qwen4_moe_vision") {
            Processor::read_fast(&path)?
        } else {
            serde_json::from_reader(File::open(path)?)?
        };
        processor.validate([
            cfg.patch_size,
            cfg.temporal_patch_size,
            cfg.spatial_merge_size,
        ])?;
        let mut projections = BTreeMap::new();
        let mut dense = BTreeSet::new();
        let h = cfg.hidden_size;
        let inner = if model_type == "qwen4_moe_vision" {
            cfg.intermediate_size
        } else {
            cfg.padded_intermediate()
        };
        let m = cfg.merged_width();
        let norm = |prefix: &str| -> Result<()> {
            for suffix in ["weight", "bias"] {
                let name = format!("{prefix}.{suffix}");
                let dtype = weights.tensor(&name)?.dtype;
                ensure!(
                    matches!(dtype, Dtype::F16 | Dtype::Bf16),
                    "invalid visual norm dtype"
                );
                ensure!(
                    weights.tensor(&name)?.shape == [h],
                    "invalid visual norm shape"
                );
            }
            Ok(())
        };
        let mut add = |name: String, input, output| -> Result<()> {
            if weights.tensors.contains_key(&format!("{name}.trellis")) {
                let spec = LinearSpec::inspect(weights, &name, input, output)?;
                projections.insert(name, spec);
                return Ok(());
            }
            let weight = weights.tensor(&format!("{name}.weight"))?;
            let bias = weights.tensor(&format!("{name}.bias"))?;
            ensure!(matches!(weight.dtype, Dtype::F16 | Dtype::Bf16));
            ensure!(matches!(bias.dtype, Dtype::F16 | Dtype::Bf16));
            ensure!(
                weight.shape == [output, input] && bias.shape == [output],
                "invalid dense visual projection geometry: {name} expected [{output}, {input}] [{output}], got {:?} {:?}",
                weight.shape,
                bias.shape
            );
            dense.insert(name);
            Ok(())
        };
        let patch = weights.tensor(&format!("{PREFIX}.patch_embed.proj.weight"))?;
        let patch_bias = weights.tensor(&format!("{PREFIX}.patch_embed.proj.bias"))?;
        ensure!(matches!(patch.dtype, Dtype::F16 | Dtype::Bf16));
        ensure!(matches!(patch_bias.dtype, Dtype::F16 | Dtype::Bf16));
        ensure!(
            patch.shape
                == [
                    h,
                    cfg.in_channels,
                    cfg.temporal_patch_size,
                    cfg.patch_size,
                    cfg.patch_size
                ]
        );
        ensure!(patch_bias.shape == [h]);
        let position = weights.tensor(&format!("{PREFIX}.pos_embed.weight"))?;
        ensure!(matches!(position.dtype, Dtype::F16 | Dtype::Bf16));
        ensure!(position.shape == [cfg.num_position_embeddings, h]);
        for i in 0..cfg.depth {
            let b = format!("{PREFIX}.blocks.{i}");
            for name in ["norm1", "norm2"] {
                norm(&format!("{b}.{name}"))?;
            }
            if weights
                .tensors
                .contains_key(&format!("{b}.attn.qkv.weight"))
            {
                add(format!("{b}.attn.qkv"), h, h * 3)?;
            } else {
                for part in ["q_proj", "k_proj", "v_proj"] {
                    add(format!("{b}.attn.{part}"), h, h)?;
                }
            }
            add(format!("{b}.attn.proj"), h, h)?;
            add(format!("{b}.mlp.linear_fc1"), h, inner)?;
            add(format!("{b}.mlp.linear_fc2"), inner, h)?;
        }
        norm(&format!("{PREFIX}.merger.norm"))?;
        add(format!("{PREFIX}.merger.linear_fc1"), m, m)?;
        add(
            format!("{PREFIX}.merger.linear_fc2"),
            m,
            cfg.out_hidden_size,
        )?;
        let weight_bytes = weights
            .tensors
            .iter()
            .filter(|(name, _)| name.starts_with("model.visual."))
            .map(|(_, tensor)| tensor.byte_len())
            .sum();
        Ok(Self {
            host_encoder: false,
            config: cfg,
            processor,
            special_ids: ids,
            projections,
            dense,
            weight_bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_and_patches_follow_the_projection_layout() -> Result<()> {
        let p: Processor = serde_json::from_value(serde_json::json!({
            "image_processor_type": "Qwen2VLImageProcessor", "patch_size": 16,
            "temporal_patch_size": 2, "merge_size": 2, "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5], "rescale_factor": 1.0 / 255.0,
            "size": {"shortest_edge": 4096, "longest_edge": 65536}, "resample": 3,
            "do_convert_rgb": true, "do_resize": true, "do_rescale": true, "do_normalize": true,
        }))?;
        let pixels = RgbImage::from_fn(64, 64, |x, y| image::Rgb([x as u8, y as u8, 255]));
        let packed = p.prepare_rgb(&pixels)?;
        assert_eq!(packed.grid, [1, 4, 4]);
        assert_eq!(packed.text_tokens, 4);
        let row = 1536;
        let area = 256;
        let f16_bits = |value| f16::from_f32(value).to_bits();
        assert_eq!(packed.patches.len(), row * 16);
        assert_eq!(&packed.patches[0..area], &packed.patches[area..2 * area]);
        assert_eq!(packed.patches[row], f16_bits(16. / 127.5 - 1.));
        assert_eq!(
            packed.patches[2 * row + 2 * area],
            f16_bits(16. / 127.5 - 1.)
        );
        assert_eq!(packed.patches[4 * row], f16_bits(32. / 127.5 - 1.));
        assert_eq!(packed.patches[4 * area], f16_bits(1.));
        Ok(())
    }

    #[test]
    fn text_positions_follow_each_image_extent_after_a_restored_prefix() {
        let spans = [
            ImageSpan {
                first: 2,
                rows: 2,
                cols: 3,
            },
            ImageSpan {
                first: 10,
                rows: 3,
                cols: 2,
            },
        ];
        assert_eq!(ImageSpan::positions(spans, 1), [1; 3]);
        assert_eq!(ImageSpan::positions(spans, 7), [2, 3, 4]);
        assert_eq!(ImageSpan::positions(spans, 8), [5; 3]);
        assert_eq!(ImageSpan::positions(spans, 14), [7, 9, 7]);
        assert_eq!(ImageSpan::positions(spans, 16), [10; 3]);
    }
}
