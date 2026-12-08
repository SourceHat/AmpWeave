use anyhow::{Context, Result, ensure};
use image::RgbImage;

const PATCH: usize = 16;
const TILE: usize = PATCH * 2;
const MIN_PIXELS: usize = 3136;
const MAX_PIXELS: usize = 12845056;
const REFERENCE_PIXELS: u64 = 16 * 1024 * 1024;

pub struct VisionInput {
    pub grid: [usize; 3],
    pub patches: Vec<f32>,
}

pub struct ImageReference {
    pub vision: VisionInput,
    pub vae: RgbImage,
}

impl ImageReference {
    /// Prepare tightly packed RGB8 pixels in width, height order.
    pub fn from_rgb8([w, h]: [u32; 2], pixels: Vec<u8>) -> Result<Self> {
        ensure!(
            (u64::from(w) * u64::from(h)).checked_mul(3) == Some(pixels.len() as u64),
            "invalid MiniMax H3 RGB span"
        );
        let image = RgbImage::from_raw(w, h, pixels).context("invalid MiniMax H3 RGB size")?;
        prepare_image_reference(image)
    }
}

fn reference_size([w, h]: [u32; 2], max_short_edge: u32) -> Result<[u32; 2]> {
    let short = w.min(h);
    ensure!(short != 0, "empty MiniMax H3 reference");
    let scale = f64::from(short.clamp(1024, max_short_edge)) / f64::from(short);
    let align = |n| ((f64::from(n) * scale / TILE as f64).round_ties_even() as u64).max(1);
    let (w, h) = (align(w) * TILE as u64, align(h) * TILE as u64);
    ensure!(
        w.checked_mul(h).is_some_and(|n| n <= REFERENCE_PIXELS),
        "MiniMax H3 resized reference exceeds the pixel budget"
    );
    Ok([w as u32, h as u32])
}

/// Reference images use independent canvases for the vision tower and the VAE.
pub fn prepare_image_reference(image: RgbImage) -> Result<ImageReference> {
    let size = [image.width(), image.height()];
    let vision_size = reference_size(size, 1024)?;
    let vae_size = reference_size(size, 2048)?;
    let (vision, vae) = if vision_size == vae_size {
        let resized = super::resize::resize(image, vae_size);
        (prepare_vision(&[&resized])?, resized)
    } else {
        let vision = if size == vision_size {
            prepare_vision(&[&image])?
        } else {
            prepare_vision(&[&super::resize::resize(image.clone(), vision_size)])?
        };
        (vision, super::resize::resize(image, vae_size))
    };
    Ok(ImageReference { vision, vae })
}

fn grid_size(width: usize, height: usize) -> Result<(usize, usize)> {
    ensure!(width > 0 && height > 0, "empty MiniMax H3 reference");
    let (w, h, f) = (width as f64, height as f64, TILE as f64);
    let (mut tw, mut th) = ((w / f).round_ties_even(), (h / f).round_ties_even());
    let area = tw * th * f * f;
    if area > MAX_PIXELS as f64 {
        let ratio = (w * h / MAX_PIXELS as f64).sqrt();
        tw = (w / ratio / f).floor().max(1.);
        th = (h / ratio / f).floor().max(1.);
    } else if area < MIN_PIXELS as f64 {
        let ratio = (MIN_PIXELS as f64 / (w * h)).sqrt();
        tw = (w * ratio / f).ceil();
        th = (h * ratio / f).ceil();
    }
    ensure!(
        tw > 0. && th > 0. && tw * th * f * f <= MAX_PIXELS as f64,
        "MiniMax H3 reference exceeds the patch budget"
    );
    Ok((tw as usize * TILE, th as usize * TILE))
}

fn samples(source: u32, target: usize) -> Vec<(u32, u32, f32)> {
    let scale = source as f32 / target as f32;
    (0..target)
        .map(|i| {
            let at = (i as f32 + 0.5).mul_add(scale, -0.5).max(0.);
            let left = (at as u32).min(source - 1);
            (left, (left + 1).min(source - 1), at - left as f32)
        })
        .collect()
}

/// Pack a still image or an equal-size frame pair for the H3 vision tower.
/// Reference canvas resizing, when requested, precedes this operation.
pub fn prepare_vision(frames: &[&RgbImage]) -> Result<VisionInput> {
    ensure!(
        (1..=2).contains(&frames.len()),
        "expected one image or two frames"
    );
    let first = frames[0];
    ensure!(
        frames
            .iter()
            .all(|image| image.dimensions() == first.dimensions()),
        "MiniMax H3 frame sizes differ"
    );
    let (width, height) = grid_size(first.width() as usize, first.height() as usize)?;
    let xs = samples(first.width(), width);
    let ys = samples(first.height(), height);
    let second = *frames.get(1).unwrap_or(&first);
    let mut patches = Vec::with_capacity(width * height * 6);
    for by in (0..height).step_by(TILE) {
        for bx in (0..width).step_by(TILE) {
            for py in [0, PATCH] {
                for px in [0, PATCH] {
                    for ch in 0..3 {
                        for frame in [first, second] {
                            let pixel = |x, y| f32::from(frame.get_pixel(x, y)[ch]) / 255.;
                            for &(y0, y1, dy) in &ys[by + py..by + py + PATCH] {
                                for &(x0, x1, dx) in &xs[bx + px..bx + px + PATCH] {
                                    let top = (1. - dx) * pixel(x0, y0) + dx * pixel(x1, y0);
                                    let bottom = (1. - dx) * pixel(x0, y1) + dx * pixel(x1, y1);
                                    let v = (1. - dy) * top + dy * bottom;
                                    patches.push((v - 0.5) * 2.);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(VisionInput {
        grid: [1, height / PATCH, width / PATCH],
        patches,
    })
}
