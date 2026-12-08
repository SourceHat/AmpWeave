//! Compare the H3 patch layout in memory without a CUDA device.
use ampweave_core::minimax_h3::prepare_vision;
use anyhow::Result;
use image::{Rgb, RgbImage};
use serde_json::json;
use std::io;

fn frame(width: u32, height: u32, index: u32) -> RgbImage {
    RgbImage::from_fn(width, height, |x, y| {
        Rgb([
            (3 * x + y + 19 * index) as u8,
            (x + 5 * y + 11 * index) as u8,
            (7 * x + 11 * y + 23 * index) as u8,
        ])
    })
}

fn main() -> Result<()> {
    let mut cases = Vec::new();
    for (width, height, count) in [(320, 256, 1), (193, 117, 1), (127, 101, 2), (32, 27, 1)] {
        let images = (0..count)
            .map(|i| frame(width, height, i))
            .collect::<Vec<_>>();
        let output = prepare_vision(&images.iter().collect::<Vec<_>>())?;
        cases.push(json!({
            "width": width, "height": height, "frames": count,
            "grid": output.grid, "patches": output.patches,
        }));
    }
    serde_json::to_writer(io::stdout().lock(), &cases)?;
    Ok(())
}
