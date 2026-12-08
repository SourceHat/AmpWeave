//! Geometry of the stock H3 visual VAE, shared by encoding and decoding.
use anyhow::{Context, Result, ensure};
use std::ops::Range;

#[derive(Clone, Copy)]
pub struct SpatialTile {
    pub start: usize,
    pub length: usize,
    pub overlap: usize,
}

/// One spatial axis in latent cells (16 pixels per cell).
pub fn visual_tiles(length: usize) -> Result<Vec<SpatialTile>> {
    const TILE: usize = 16;
    const MIN_OVERLAP: usize = 4;
    ensure!(
        (1..=i32::MAX as usize / TILE).contains(&length),
        "invalid H3 VAE spatial extent"
    );
    if length <= TILE {
        return Ok(vec![SpatialTile {
            start: 0,
            length,
            overlap: 0,
        }]);
    }
    let gaps = (length - TILE).div_ceil(TILE - MIN_OVERLAP);
    let excess = (gaps + 1) * TILE - length;
    let mut tiles = Vec::with_capacity(gaps + 1);
    let mut start = 0;
    for i in 0..=gaps {
        let overlap = if i == 0 {
            0
        } else {
            excess / gaps + usize::from(i <= excess % gaps)
        };
        if i > 0 {
            start += TILE - overlap;
        }
        tiles.push(SpatialTile {
            start,
            length: TILE,
            overlap,
        });
    }
    Ok(tiles)
}

pub struct VisualClip {
    /// Repeat the last input latent for indices beyond the source.
    pub latent_start: usize,
    pub latent_frames: usize,
    /// Only these decoded frames contribute to the output.
    pub frames: Range<usize>,
    /// The transition tail is blended with the start of the next clip.
    pub tail: Option<Range<usize>>,
    pub blend: usize,
}

/// The checkpoint's 17-frame decode clips advance five latent frames,
/// with two overlapping latents and three leading frames cropped.
pub fn visual_clips(latents: usize) -> Result<Vec<VisualClip>> {
    ensure!(latents > 0, "empty H3 VAE video");
    if latents == 1 {
        return Ok(vec![VisualClip {
            latent_start: 0,
            latent_frames: 5,
            frames: 3..4,
            tail: None,
            blend: 0,
        }]);
    }
    let output = latents
        .checked_mul(4)
        .context("H3 VAE frame extent overflow")?
        - 3 * latents.div_ceil(5);
    let clips = ((latents + 3).div_ceil(5) - 1).max(1);
    let mut remaining = output;
    let mut plan = Vec::with_capacity(clips);
    for i in 0..clips {
        let last = i + 1 == clips;
        let frames = remaining.min(17);
        remaining -= frames;
        let tail = if last {
            (remaining > 0).then_some(23..23 + remaining)
        } else {
            Some(23..28)
        };
        plan.push(VisualClip {
            latent_start: i * 5,
            latent_frames: 7,
            frames: 3..3 + frames,
            tail,
            blend: if i == 0 { 0 } else { 5.min(frames) },
        });
    }
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_plan_evenly_distributes_extra_overlap_and_covers_edges() {
        let tiles = visual_tiles(39).unwrap();
        assert_eq!(
            tiles
                .iter()
                .map(|s| (s.start, s.overlap))
                .collect::<Vec<_>>(),
            [(0, 0), (11, 5), (23, 4)]
        );
        let production = visual_tiles(256).unwrap();
        assert_eq!(production.len(), 21);
        assert_eq!(production.last().unwrap().start, 240);
        assert_eq!(visual_tiles(9).unwrap()[0].length, 9);
    }

    #[test]
    fn video_decode_keeps_reference_overlap_and_trims_final_padding() {
        let short = visual_clips(2).unwrap();
        assert_eq!(short[0].frames, 3..8);
        assert!(short[0].tail.is_none());
        let full = visual_clips(107).unwrap();
        let (last, earlier) = full.split_last().unwrap();
        assert_eq!(last.latent_start, 100);
        assert_eq!(last.tail, Some(23..28));
        assert_eq!(last.blend, 5);
        assert_eq!(earlier.len() * 17 + last.frames.len() + 5, 362);
    }
}
