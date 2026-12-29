//! GLM5 Next vision checkpoint and single-image preprocessing.
use super::Checkpoint;
use crate::{ampweave::vision::ImageInput, exl3::LinearSpec, model::Dtype};
use anyhow::{Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use half::f16;
use image::{ImageFormat, ImageReader, Rgb, RgbImage, imageops};
use serde::{Deserialize, Serialize};
use std::{fs::File, io::Cursor, path::Path};

pub const VISUAL: &str = "model.visual";

#[derive(Clone, Deserialize, Serialize)]
pub struct Config {
    pub model_type: String,
    pub depth: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub projection_intermediate_size: usize,
    pub out_hidden_size: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub in_channels: usize,
    pub rms_norm_eps: f32,
    pub hidden_act: String,
    pub attention_bias: bool,
    pub swiglu_limit: f32,
}

impl Config {
    fn check(&self, hidden: usize) -> Result<()> {
        ensure!(
            self.model_type == "glm5_next_vision"
                && self.hidden_act == "silu"
                && self.attention_bias
                && (1..=64).contains(&self.depth)
                && (1..=64).contains(&self.num_heads)
                && self.hidden_size == 64 * self.num_heads
                && self.out_hidden_size == hidden
                && (1..=16_384).contains(&self.intermediate_size)
                && (1..=32_768).contains(&self.projection_intermediate_size)
                && self.in_channels == 3
                && (1..=32).contains(&self.patch_size)
                && self.temporal_patch_size == 2
                && self.spatial_merge_size == 2
                && self.rms_norm_eps.is_finite()
                && self.rms_norm_eps > 0.
                && self.swiglu_limit.is_finite()
                && self.swiglu_limit >= 0.,
            "unsupported GLM5 vision geometry"
        );
        Ok(())
    }

    pub fn patch_values(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size.pow(2)
    }
}

#[derive(Clone, Deserialize, Serialize)]
pub struct Processor {
    image_processor_type: String,
    patch_size: usize,
    temporal_patch_size: usize,
    merge_size: usize,
    do_rescale: bool,
    patch_expand_factor: usize,
    image_mean: [f32; 3],
    image_std: [f32; 3],
    min_image_tokens: usize,
    max_image_tokens: usize,
}

impl Processor {
    fn check(&self, cfg: &Config) -> Result<()> {
        ensure!(
            self.image_processor_type == "Glm5NextImageProcessor"
                && self.patch_size == cfg.patch_size
                && self.temporal_patch_size == cfg.temporal_patch_size
                && self.merge_size == cfg.spatial_merge_size
                && self.do_rescale
                && self.patch_expand_factor == 1
                && self.image_mean.iter().all(|x| x.is_finite())
                && self.image_std.iter().all(|x| x.is_finite() && *x > 0.)
                && self.min_image_tokens > 0
                && self.min_image_tokens <= self.max_image_tokens
                && self.max_image_tokens <= 65_536 / cfg.spatial_merge_size.pow(2),
            "unsupported GLM5 vision processor"
        );
        Ok(())
    }

    pub fn max_tokens(&self) -> usize {
        self.max_image_tokens
    }

    fn canvas(&self, width: usize, height: usize) -> Result<(usize, usize)> {
        ensure!(
            width > 0
                && height > 0
                && width
                    .checked_mul(height)
                    .is_some_and(|n| n <= 64 * 1024 * 1024),
            "invalid GLM5 image size"
        );
        let edge = self.patch_size * self.merge_size;
        let aligned = |n: usize| n.div_ceil(edge);
        let (mut w, mut h) = (aligned(width), aligned(height));
        if w * h < self.min_image_tokens {
            let scale =
                ((self.min_image_tokens * edge * edge) as f64 / (width * height) as f64).sqrt();
            w = aligned((width as f64 * scale).ceil() as usize);
            h = aligned((height as f64 * scale).ceil() as usize);
        }
        if w * h > self.max_image_tokens {
            // Largest aligned canvas that fits the budget along the source aspect ratio.
            let (mut low, mut high) = (1, height);
            (w, h) = (1, 1);
            while low <= high {
                let mid = low + (high - low) / 2;
                let (x, y) = (aligned((width * mid / height).max(1)), aligned(mid));
                if x * y <= self.max_image_tokens {
                    (w, h) = (x, y);
                    low = mid + 1;
                } else {
                    high = mid - 1;
                }
            }
        }
        Ok((w * edge, h * edge))
    }

    pub fn prepare_rgb(&self, source: &RgbImage, digest: [u8; 32]) -> Result<ImageInput> {
        let (w, h) = (source.width() as usize, source.height() as usize);
        let (canvas_w, canvas_h) = self.canvas(w, h)?;
        let group = self.patch_size * self.merge_size;
        let (cols, rows) = (canvas_w / group, canvas_h / group);
        let mut scale = (canvas_w as f64 / w as f64).min(canvas_h as f64 / h as f64);
        if w * h >= group.pow(2) * self.min_image_tokens {
            scale = scale.min(1.);
        }
        let (content_w, content_h) = (
            ((w as f64 * scale) as usize).clamp(1, canvas_w),
            ((h as f64 * scale) as usize).clamp(1, canvas_h),
        );
        let resized;
        let rgb = if (w, h) == (content_w, content_h) {
            source
        } else {
            resized = imageops::resize(
                source,
                content_w as u32,
                content_h as u32,
                imageops::CatmullRom,
            );
            &resized
        };
        let p = self.patch_size;
        let mut patches = Vec::with_capacity(canvas_w * canvas_h * 3 * self.temporal_patch_size);
        for y in (0..canvas_h).step_by(group) {
            for x in (0..canvas_w).step_by(group) {
                for dy in (0..group).step_by(p) {
                    for dx in (0..group).step_by(p) {
                        for ch in 0..3 {
                            let first = patches.len();
                            for py in y + dy..y + dy + p {
                                for px in x + dx..x + dx + p {
                                    let sample = if px < content_w && py < content_h {
                                        rgb.get_pixel(px as u32, py as u32).0[ch]
                                    } else {
                                        0
                                    };
                                    let x = (f32::from(sample) * (1. / 255.) - self.image_mean[ch])
                                        / self.image_std[ch];
                                    patches.push(f16::from_f32(x).to_bits());
                                }
                            }
                            // One image contributes two copies to the temporal convolution.
                            let end = patches.len();
                            for _ in 1..self.temporal_patch_size {
                                patches.extend_from_within(first..end);
                            }
                        }
                    }
                }
            }
        }
        Ok(ImageInput {
            embeddings: None,
            patches,
            patch_rows: rows * self.merge_size,
            patch_cols: cols * self.merge_size,
            first_token: 0,
            tokens: rows * cols,
            digest,
        })
    }

    pub fn inlined(&self, uri: &str, tokens_left: usize) -> Result<ImageInput> {
        let Some((media, data)) = uri.split_once(";base64,") else {
            anyhow::bail!("use a base64 data URL for images");
        };
        let format = match media {
            "data:image/png" => ImageFormat::Png,
            "data:image/jpeg" => ImageFormat::Jpeg,
            _ => anyhow::bail!("expected an inline PNG or JPEG"),
        };
        let bytes = STANDARD.decode(data)?;
        let reader = || ImageReader::with_format(Cursor::new(&bytes), format);
        let (width, height) = reader().into_dimensions()?;
        let (w, h) = self.canvas(width as usize, height as usize)?;
        ensure!(
            w * h / (self.patch_size * self.merge_size).pow(2) <= tokens_left,
            "request exceeds the GLM5 image token budget"
        );
        let pixels = reader().decode()?.into_rgba8();
        let rgb = RgbImage::from_fn(width, height, |x, y| {
            let rgba = pixels.get_pixel(x, y).0;
            let a = u16::from(rgba[3]);
            Rgb(std::array::from_fn(|i| {
                ((a * u16::from(rgba[i]) + (255 - a) * 255 + 127) / 255) as u8
            }))
        });
        self.prepare_rgb(&rgb, crate::sha_bytes(&bytes))
    }

    pub fn prepare_rgb8(&self, width: u32, height: u32, pixels: Vec<u8>) -> Result<ImageInput> {
        let digest = crate::sha_bytes(&pixels);
        let image = RgbImage::from_raw(width, height, pixels)
            .ok_or_else(|| anyhow::anyhow!("GLM5 RGB span differs from its dimensions"))?;
        self.prepare_rgb(&image, digest)
    }
}

#[derive(Deserialize)]
struct VisionConfig {
    vision_config: Config,
    image_start_token_id: u32,
    image_token_id: u32,
    image_end_token_id: u32,
}

#[derive(Deserialize)]
struct ProcessorConfig {
    image_processor: Processor,
}

#[derive(Serialize)]
pub struct Layout {
    #[serde(skip)]
    pub host_encoder: bool,
    pub config: Config,
    pub processor: Processor,
    pub image_ids: [u32; 3],
    pub indexed_bytes: u64,
    pub projections: usize,
    pub fused_qkv: Vec<bool>,
}

impl Layout {
    pub fn inspect(dir: &Path, pack: &Checkpoint) -> Result<Self> {
        let meta: VisionConfig = serde_json::from_reader(File::open(dir.join("config.json"))?)?;
        let cfg = meta.vision_config;
        cfg.check(pack.text.hidden_size)?;
        let processor: ProcessorConfig =
            serde_json::from_reader(File::open(dir.join("processor_config.json"))?)?;
        processor.image_processor.check(&cfg)?;
        let image_ids = [
            meta.image_start_token_id,
            meta.image_token_id,
            meta.image_end_token_id,
        ];
        ensure!(
            image_ids
                .iter()
                .all(|&id| (id as usize) < pack.text.vocab_size)
                && image_ids[0] != image_ids[1]
                && image_ids[1] != image_ids[2]
                && image_ids[0] != image_ids[2],
            "invalid GLM5 image marker IDs"
        );
        let w = &pack.weights;
        let half = |name: &str, dim: &[usize]| -> Result<()> {
            let t = w.tensor(name)?;
            ensure!(
                t.shape == dim && matches!(t.dtype, Dtype::F16 | Dtype::Bf16),
                "invalid GLM5 vision half tensor: {name}"
            );
            Ok(())
        };
        let norm = |name: &str, width: usize| -> Result<()> {
            let t = w.tensor(&format!("{name}.weight"))?;
            ensure!(
                t.shape == [width] && matches!(t.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32),
                "invalid GLM5 vision norm: {name}"
            );
            Ok(())
        };
        let mut projections = 0;
        let mut projection = |name: &str, input, output, bias| -> Result<()> {
            if w.tensors.contains_key(&format!("{name}.trellis")) {
                LinearSpec::inspect(w, name, input, output)?;
            } else {
                half(&format!("{name}.weight"), &[output, input])?;
            }
            if bias {
                half(&format!("{name}.bias"), &[output])?;
            }
            projections += 1;
            Ok(())
        };
        let (h, text, p, m) = (
            cfg.hidden_size,
            cfg.out_hidden_size,
            cfg.patch_size,
            cfg.spatial_merge_size,
        );
        half(
            &format!("{VISUAL}.patch_embed.proj.weight"),
            &[h, cfg.in_channels, cfg.temporal_patch_size, p, p],
        )?;
        half(&format!("{VISUAL}.patch_embed.proj.bias"), &[h])?;
        let mut fused_qkv = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            let b = format!("{VISUAL}.blocks.{i}");
            for part in ["norm1", "norm2"] {
                norm(&format!("{b}.{part}"), h)?;
            }
            for part in ["q_norm", "k_norm"] {
                norm(&format!("{b}.attn.{part}"), h / cfg.num_heads)?;
            }
            // GLM retains dense fused shadow tensors alongside the indexed
            // split EXL3 projections. Apex and Sage have only the fused plane.
            let fused = !["q_proj", "k_proj", "v_proj"].into_iter().any(|part| {
                ["weight", "trellis"]
                    .into_iter()
                    .any(|kind| w.tensors.contains_key(&format!("{b}.attn.{part}.{kind}")))
            });
            if fused {
                half(&format!("{b}.attn.qkv.weight"), &[3 * h, h])?;
                half(&format!("{b}.attn.qkv.bias"), &[3 * h])?;
            } else {
                for part in ["q_proj", "k_proj", "v_proj"] {
                    projection(&format!("{b}.attn.{part}"), h, h, true)?;
                }
            }
            fused_qkv.push(fused);
            projection(&format!("{b}.attn.proj"), h, h, true)?;
            for part in ["gate_proj", "up_proj"] {
                projection(&format!("{b}.mlp.{part}"), h, cfg.intermediate_size, true)?;
            }
            projection(
                &format!("{b}.mlp.down_proj"),
                cfg.intermediate_size,
                h,
                true,
            )?;
        }
        norm(&format!("{VISUAL}.post_layernorm"), h)?;
        half(&format!("{VISUAL}.downsample.weight"), &[text, h, m, m])?;
        half(&format!("{VISUAL}.downsample.bias"), &[text])?;
        projection(&format!("{VISUAL}.merger.proj"), text, text, false)?;
        for part in ["weight", "bias"] {
            half(
                &format!("{VISUAL}.merger.post_projection_norm.{part}"),
                &[text],
            )?;
        }
        for part in ["gate_proj", "up_proj"] {
            projection(
                &format!("{VISUAL}.merger.{part}"),
                text,
                cfg.projection_intermediate_size,
                false,
            )?;
        }
        projection(
            &format!("{VISUAL}.merger.down_proj"),
            cfg.projection_intermediate_size,
            text,
            false,
        )?;
        let indexed_bytes = w
            .tensors
            .range(format!("{VISUAL}.")..)
            .take_while(|(name, _)| name.starts_with("model.visual."))
            .map(|(_, t)| t.byte_len())
            .sum();
        Ok(Self {
            config: cfg,
            processor: processor.image_processor,
            host_encoder: false,
            image_ids,
            indexed_bytes,
            projections,
            fused_qkv,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn processor() -> Processor {
        Processor {
            image_processor_type: "Glm5NextImageProcessor".into(),
            patch_size: 14,
            temporal_patch_size: 2,
            merge_size: 2,
            do_rescale: true,
            patch_expand_factor: 1,
            image_mean: [0.; 3],
            image_std: [1.; 3],
            min_image_tokens: 16,
            max_image_tokens: 8_000,
        }
    }

    #[test]
    fn image_canvas_matches_aligned_reference_cases() -> Result<()> {
        let p = processor();
        assert_eq!(p.canvas(84, 62)?, (140, 112));
        assert_eq!(p.canvas(130, 112)?, (140, 112));
        assert_eq!(p.canvas(6000, 3000)?, (3528, 1764));
        Ok(())
    }

    #[test]
    fn partial_image_tiles_are_padded_and_each_frame_is_repeated() -> Result<()> {
        let source = RgbImage::from_fn(130, 112, |x, _| Rgb([x as u8, 255, 0]));
        let out = processor().prepare_rgb(&source, [0; 32])?;
        assert_eq!((out.patch_rows, out.patch_cols, out.tokens), (8, 10, 20));
        let area = 14 * 14;
        let patch = 6 * area;
        assert_eq!(&out.patches[..area], &out.patches[area..2 * area]);
        let last_top_patch = (4 * 4 + 1) * patch;
        assert_eq!(
            out.patches[last_top_patch],
            f16::from_f32(126. / 255.).to_bits()
        );
        assert_eq!(out.patches[last_top_patch + 4], 0);
        assert_eq!(out.patches[last_top_patch + 2 * area], f16::ONE.to_bits());
        Ok(())
    }
}
