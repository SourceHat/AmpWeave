use anyhow::{Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use half::bf16;
use image::{ImageFormat, ImageReader};
use serde::Deserialize;
use std::io::Cursor;

pub const IMAGE_TOKEN: &str = "<|unused_200054|>";
pub const MAX_IMAGE_TOKENS: usize = 2048;
pub(crate) const MAX_SOURCE_PIXELS: usize = 64 << 20;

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

/// An inline image with known positions and deferred pixel expansion. Keeping
/// compressed bytes here lets us validate the whole context before projection.
pub struct PlannedImage<'a> {
    pub input: ImageInput,
    decode: Box<dyn FnOnce() -> Result<Vec<u16>> + 'a>,
}

impl<'a> PlannedImage<'a> {
    pub(crate) fn new(input: ImageInput, decode: impl FnOnce() -> Result<Vec<u16>> + 'a) -> Self {
        Self {
            input,
            decode: Box::new(decode),
        }
    }

    pub fn prepare(mut self) -> Result<ImageInput> {
        self.input.patches = (self.decode)()?;
        Ok(self.input)
    }
}

pub(crate) struct InlineImage {
    format: ImageFormat,
    bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

impl InlineImage {
    pub fn read(uri: &str) -> Result<Self> {
        let Some((media, contents)) = uri.split_once(";base64,") else {
            anyhow::bail!("use a base64 data URL for images");
        };
        let format = match media {
            "data:image/png" => ImageFormat::Png,
            "data:image/jpeg" => ImageFormat::Jpeg,
            _ => anyhow::bail!("expected an inline PNG or JPEG"),
        };
        let bytes = STANDARD.decode(contents)?;
        let (width, height) =
            ImageReader::with_format(Cursor::new(&bytes), format).into_dimensions()?;
        ensure!(
            (1..=32768).contains(&width)
                && (1..=32768).contains(&height)
                && u64::from(width) * u64::from(height) <= MAX_SOURCE_PIXELS as u64,
            "image dimensions exceed the 64 Mi-pixel decode budget or 32768-pixel side limit"
        );
        Ok(Self {
            format,
            bytes,
            width,
            height,
        })
    }

    pub fn layout(&self, patch_rows: usize, patch_cols: usize, tokens: usize) -> ImageInput {
        ImageInput {
            patches: Vec::new(),
            embeddings: None,
            patch_rows,
            patch_cols,
            first_token: 0,
            tokens,
            digest: crate::sha_bytes(&self.bytes),
        }
    }

    pub fn decode(self) -> Result<image::DynamicImage> {
        let pixels = ImageReader::with_format(Cursor::new(self.bytes), self.format).decode()?;
        ensure!(
            (pixels.width(), pixels.height()) == (self.width, self.height),
            "image dimensions changed during decoding"
        );
        Ok(pixels)
    }

    pub fn on_white(self) -> Result<image::RgbImage> {
        let rgba = self.decode()?.into_rgba8();
        Ok(image::RgbImage::from_fn(
            rgba.width(),
            rgba.height(),
            |x, y| {
                let p = rgba.get_pixel(x, y).0;
                let alpha = u16::from(p[3]);
                image::Rgb(std::array::from_fn(|i| {
                    ((u16::from(p[i]) * alpha + 255 * (255 - alpha) + 127) / 255) as u8
                }))
            },
        ))
    }
}

impl ImageInput {
    pub fn inlined(uri: &str, config: &Vision) -> Result<Self> {
        Self::plan(uri, config)?.prepare()
    }

    pub fn plan(uri: &str, config: &Vision) -> Result<PlannedImage<'static>> {
        let source = InlineImage::read(uri)?;
        let (width, height) = (source.width as usize, source.height as usize);
        let patch = config.native_patch_size;
        let merge = config.adapter_merge_size;
        let size = patch * merge;
        // Keep the full frame. Find the largest aspect-preserving size that
        // fits the tower, including the partially filled edge blocks.
        let (width, height) = inkling_size(width, height, size);
        let (block_rows, block_cols) = (height.div_ceil(size), width.div_ceil(size));
        let tokens = block_rows
            .checked_mul(block_cols)
            .ok_or_else(|| anyhow::anyhow!("image dimensions overflow"))?;
        ensure!(
            (1..=MAX_IMAGE_TOKENS).contains(&tokens),
            "image exceeds the Inkling patch budget"
        );
        let input = source.layout(block_rows * merge, block_cols * merge, tokens);
        Ok(PlannedImage::new(input, move || {
            let mut img = source.decode()?.into_rgba8();
            if img.dimensions() != (width as u32, height as u32) {
                img = image::imageops::resize(
                    &img,
                    width as u32,
                    height as u32,
                    image::imageops::CatmullRom,
                );
            }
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
            Ok(patches)
        }))
    }
}

fn inkling_size(width: usize, height: usize, block: usize) -> (usize, usize) {
    let side = width.max(height);
    let fit = |n: usize| ((width * n / side).max(1), (height * n / side).max(1));
    let mut low = 1;
    let mut high = side;
    while low < high {
        let midpoint = (low + high).div_ceil(2);
        let (w, h) = fit(midpoint);
        if w.div_ceil(block) * h.div_ceil(block) <= MAX_IMAGE_TOKENS {
            low = midpoint;
        } else {
            high = midpoint - 1;
        }
    }
    fit(low)
}
