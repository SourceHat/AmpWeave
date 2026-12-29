use anyhow::{Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use half::bf16;
use image::{ImageFormat, ImageReader};
use serde::Deserialize;
use std::io::Cursor;

pub const IMAGE_TOKEN: &str = "<|unused_200054|>";
pub const MAX_IMAGE_TOKENS: usize = 2048;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageRejection {
    Unsupported,
    DeviceMemory,
}

impl std::fmt::Display for ImageRejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Unsupported => "the model does not support images",
            Self::DeviceMemory => "not enough device memory to process images",
        })
    }
}

impl std::error::Error for ImageRejection {}

#[derive(Clone, Debug, Deserialize)]
pub struct Vision {
    pub model_type: String,
    pub text_hidden_size: usize,
    pub native_patch_size: usize,
    pub adapter_merge_size: usize,
    pub projection_hidden_dim: usize,
    pub projector_bias: bool,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub mlp_ratio: f32,
    pub posemb_grid_size: usize,
    pub layer_norm_eps: f32,
}

impl Vision {
    pub fn validate(&self, text_hidden: usize) -> Result<()> {
        ensure!(
            self.model_type == "inkling2_vision"
                && self.text_hidden_size == text_hidden
                && (1..=32).contains(&self.native_patch_size)
                && (1..=4).contains(&self.adapter_merge_size)
                && (1..=16384).contains(&self.projection_hidden_dim)
                && !self.projector_bias
                && (32..=4096).contains(&self.hidden_size)
                && (1..=64).contains(&self.num_hidden_layers)
                && (1..=64).contains(&self.num_attention_heads)
                && self.hidden_size.is_multiple_of(self.num_attention_heads)
                && self.hidden_size / self.num_attention_heads == 64
                && (1.0..=8.0).contains(&self.mlp_ratio)
                && (1..=128).contains(&self.posemb_grid_size)
                && self.layer_norm_eps.is_finite()
                && self.layer_norm_eps > 0.0,
            "unsupported Inkling vision model"
        );
        Ok(())
    }

    pub fn max_patch_rows(&self) -> usize {
        MAX_IMAGE_TOKENS * self.adapter_merge_size * self.adapter_merge_size + 1
    }
}

#[derive(Clone)]
pub struct ImageInput {
    pub patches: Vec<u16>,
    /// Projected tokens in the target model's embedding dtype, host mode only.
    pub embeddings: Option<Vec<u16>>,
    pub patch_rows: usize,
    pub patch_cols: usize,
    pub first_token: usize,
    pub tokens: usize,
    pub digest: [u8; 32],
}

impl ImageInput {
    pub fn inlined(uri: &str, config: &Vision) -> Result<Self> {
        let Some((media, contents)) = uri.split_once(";base64,") else {
            anyhow::bail!("use a base64 data URL for images");
        };
        let format = match media {
            "data:image/png" => ImageFormat::Png,
            "data:image/jpeg" => ImageFormat::Jpeg,
            _ => anyhow::bail!("expected an inline PNG or JPEG"),
        };
        let bytes = STANDARD.decode(contents)?;
        let reader = || ImageReader::with_format(Cursor::new(&bytes), format);
        let (width, height) = reader().into_dimensions()?;
        let (width, height) = (width as usize, height as usize);
        let patch = config.native_patch_size;
        let merge = config.adapter_merge_size;
        let size = patch * merge;
        let (block_rows, block_cols) = (height.div_ceil(size), width.div_ceil(size));
        let tokens = block_rows
            .checked_mul(block_cols)
            .ok_or_else(|| anyhow::anyhow!("image dimensions overflow"))?;
        ensure!(
            (1..=MAX_IMAGE_TOKENS).contains(&tokens),
            "image exceeds the Inkling patch budget"
        );
        let img = reader().decode()?.into_rgba8();
        let mut patches = Vec::with_capacity(tokens * size * size * 3);
        for br in 0..block_rows {
            for bc in 0..block_cols {
                for sr in 0..merge {
                    for sc in 0..merge {
                        for row in 0..patch {
                            for col in 0..patch {
                                let y = br * size + sr * patch + row;
                                let x = bc * size + sc * patch + col;
                                let pix = (y < height && x < width)
                                    .then(|| img.get_pixel(x as u32, y as u32).0);
                                let background = if (x / 8 + y / 8).is_multiple_of(2) {
                                    204
                                } else {
                                    153
                                };
                                patches.extend((0..3).map(|ch| {
                                    let pixel = pix.map_or(-1, |p| {
                                        let alpha = i32::from(p[3]);
                                        (i32::from(p[ch]) * alpha
                                            + background * (255 - alpha)
                                            + 127)
                                            / 255
                                    });
                                    bf16::from_f32(pixel as f32 * (2.0 / 255.0) - 1.0).to_bits()
                                }));
                            }
                        }
                    }
                }
            }
        }
        Ok(Self {
            patches,
            embeddings: None,
            patch_rows: block_rows * merge,
            patch_cols: block_cols * merge,
            first_token: 0,
            tokens,
            digest: crate::sha_bytes(&bytes),
        })
    }
}
