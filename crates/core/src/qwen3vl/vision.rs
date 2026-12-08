use crate::qwen_hybrid::vision::{Image, Processor};
use anyhow::{Context, Result, ensure};
use image::{Rgb, RgbImage, RgbaImage};
use serde::Deserialize;
use std::{fs::File, ops::Range, path::Path};

#[derive(Deserialize)]
struct Checkpoint {
    model_type: String,
    text_config: Text,
    vision_config: Config,
}

#[derive(Deserialize)]
struct Text {
    hidden_size: usize,
}

#[derive(Deserialize)]
struct Config {
    depth: usize,
    hidden_size: usize,
    hidden_act: String,
    intermediate_size: usize,
    num_heads: usize,
    in_channels: usize,
    patch_size: usize,
    spatial_merge_size: usize,
    temporal_patch_size: usize,
    out_hidden_size: usize,
    num_position_embeddings: usize,
    deepstack_visual_indexes: Vec<usize>,
    rope_parameters: Option<Rope>,
}

#[derive(Deserialize)]
struct Rope {
    rope_type: String,
    rope_theta: f32,
}

pub struct VisionLayout {
    pub(crate) config: ConfigView,
}

pub struct ConfigView {
    pub depth: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub channels: usize,
    pub patch: usize,
    pub merge: usize,
    pub temporal_patch: usize,
    pub out_hidden: usize,
    pub position_side: usize,
    pub deepstack: Vec<usize>,
    pub theta: f32,
}

pub struct VisionPlan {
    frames: Vec<Range<usize>>,
    coords: Vec<[i32; 2]>,
    taps: Vec<[i32; 4]>,
    weights: Vec<[f32; 4]>,
    merged: usize,
}

impl VisionLayout {
    pub const PREFIX: &str = "model.visual";

    /// Vision tower shared by the MiniMax H3 image and video text encoders.
    pub fn minimax_h3() -> Self {
        Self {
            config: ConfigView {
                depth: 27,
                hidden: 1152,
                intermediate: 4304,
                heads: 16,
                channels: 3,
                patch: 16,
                merge: 2,
                temporal_patch: 2,
                out_hidden: 5120,
                position_side: 48,
                deepstack: vec![8, 16, 24],
                theta: 10000.,
            },
        }
    }

    pub fn open(model: &Path) -> Result<Self> {
        let m: Checkpoint = serde_json::from_reader(File::open(model.join("config.json"))?)?;
        let c = m.vision_config;
        let side = c.num_position_embeddings.isqrt();
        let theta = if let Some(rope) = c.rope_parameters {
            ensure!(
                rope.rope_type == "axial",
                "unsupported Qwen3-VL vision rotary type"
            );
            rope.rope_theta
        } else {
            10000.
        };
        ensure!(
            m.model_type == "qwen3_vl"
                && (1..=64).contains(&c.depth)
                && c.hidden_act == "gelu_pytorch_tanh"
                && (128..=8192).contains(&c.hidden_size)
                && (1..=64).contains(&c.num_heads)
                && c.hidden_size.is_multiple_of(c.num_heads * 4)
                && c.hidden_size / c.num_heads <= 128
                && (128..=32768).contains(&c.intermediate_size)
                && c.in_channels == 3
                && (1..=32).contains(&c.patch_size)
                && (1..=4).contains(&c.temporal_patch_size)
                && (1..=4).contains(&c.spatial_merge_size)
                && c.out_hidden_size == m.text_config.hidden_size
                && (128..=16384).contains(&c.out_hidden_size)
                && (4..=128).contains(&side)
                && side * side == c.num_position_embeddings
                && c.deepstack_visual_indexes.iter().all(|&i| i < c.depth)
                && c.deepstack_visual_indexes.windows(2).all(|w| w[0] < w[1])
                && theta.is_finite()
                && theta > 1.,
            "unsupported Qwen3-VL vision layout"
        );
        Ok(Self {
            config: ConfigView {
                depth: c.depth,
                hidden: c.hidden_size,
                intermediate: c.intermediate_size,
                heads: c.num_heads,
                channels: c.in_channels,
                patch: c.patch_size,
                merge: c.spatial_merge_size,
                temporal_patch: c.temporal_patch_size,
                out_hidden: c.out_hidden_size,
                position_side: side,
                deepstack: c.deepstack_visual_indexes,
                theta,
            },
        })
    }

    pub fn config(&self) -> &ConfigView {
        &self.config
    }

    pub fn patch_width(&self) -> usize {
        let c = &self.config;
        c.channels * c.temporal_patch * c.patch.pow(2)
    }

    pub fn processor(&self, path: &Path) -> Result<Processor> {
        let c = &self.config;
        Processor::open_fast(path, [c.patch, c.temporal_patch, c.merge])
    }

    pub fn prepare_reference(&self, processor: &Processor, image: &RgbaImage) -> Result<Image> {
        // The image encoder sees transparent pixels over white. The caller
        // passes the original RGBA image separately to the VAE.
        let rgb = RgbImage::from_fn(image.width(), image.height(), |x, y| {
            let p = image.get_pixel(x, y);
            let alpha = u32::from(p[3]);
            Rgb(std::array::from_fn(|i| {
                ((u32::from(p[i]) * alpha + 255 * (255 - alpha) + 127) / 255) as u8
            }))
        });
        processor.prepare_rgb_bf16(&rgb)
    }

    pub fn prepare_rgba8(
        &self,
        processor: &Processor,
        width: u32,
        height: u32,
        pixels: Vec<u8>,
    ) -> Result<Image> {
        let image = RgbaImage::from_raw(width, height, pixels)
            .context("RGBA reference does not match its dimensions")?;
        self.prepare_reference(processor, &image)
    }

    pub fn plan(&self, grids: &[[usize; 3]]) -> Result<VisionPlan> {
        let c = &self.config;
        ensure!(!grids.is_empty(), "empty Qwen3-VL vision input");
        let mut frames = Vec::new();
        let mut coords = Vec::new();
        let mut taps = Vec::new();
        let mut weights = Vec::new();
        let axis = |p: usize, dim: usize| {
            let src = p as f32 * (c.position_side - 1) as f32 / (dim - 1).max(1) as f32;
            let floor = src.floor() as usize;
            let d = src - floor as f32;
            ([floor, (floor + 1).min(c.position_side - 1)], [1. - d, d])
        };
        for &[t, h, w] in grids {
            let span = h
                .checked_mul(w)
                .and_then(|n| n.checked_mul(t))
                .context("Qwen3-VL grid size overflow")?;
            ensure!(
                span > 0
                    && h.is_multiple_of(c.merge)
                    && w.is_multiple_of(c.merge)
                    && span <= 65536 - coords.len(),
                "unsupported Qwen3-VL vision grid"
            );
            for _ in 0..t {
                frames.push(coords.len()..coords.len() + h * w);
                for by in (0..h).step_by(c.merge) {
                    for bx in (0..w).step_by(c.merge) {
                        for y in by..by + c.merge {
                            for x in bx..bx + c.merge {
                                let (yy, wy) = axis(y, h);
                                let (xx, wx) = axis(x, w);
                                coords.push([y as i32, x as i32]);
                                taps.push(std::array::from_fn(|i| {
                                    (yy[i / 2] * c.position_side + xx[i % 2]) as i32
                                }));
                                weights.push(std::array::from_fn(|i| wy[i / 2] * wx[i % 2]));
                            }
                        }
                    }
                }
            }
        }
        let merged = coords.len() / c.merge.pow(2);
        Ok(VisionPlan {
            frames,
            coords,
            taps,
            weights,
            merged,
        })
    }
}

impl VisionPlan {
    pub fn frames(&self) -> &[Range<usize>] {
        &self.frames
    }
    pub fn coordinates(&self) -> &[[i32; 2]] {
        &self.coords
    }
    pub fn interpolation(&self) -> (&[[i32; 4]], &[[f32; 4]]) {
        (&self.taps, &self.weights)
    }
    pub fn output_rows(&self) -> usize {
        self.merged
    }
}
