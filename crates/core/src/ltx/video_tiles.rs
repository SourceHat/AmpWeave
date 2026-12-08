//! Tile placement for a decoder that emits 8n+1 frames at the clip origin.
use super::{DecodeGrid, VideoDecoderLayout};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::ops::Range;

#[derive(Clone, Copy, Debug)]
pub struct VideoTileSettings {
    /// Time, height, and width in latent coordinates.
    pub shape: [usize; 3],
    pub overlap: [usize; 3],
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct VideoTile {
    pub source: [usize; 3],
    pub latent: [usize; 3],
    pub destination: [usize; 3],
    pub pixels: [usize; 3],
}

#[derive(Debug, Serialize)]
pub struct VideoBand {
    pub tiles: Vec<VideoTile>,
    /// Frames to emit after accumulating this band and before starting the next one.
    pub ready: Range<usize>,
}

#[derive(Debug, Serialize)]
pub struct VideoDecodePlan {
    pub output: DecodeGrid,
    pub feather: [usize; 3],
    pub resident_frames: usize,
    pub bands: Vec<VideoBand>,
}

struct Span {
    input: usize,
    latent: usize,
    offset: usize,
    pixels: usize,
}

impl VideoDecodePlan {
    pub fn new(
        layout: &VideoDecoderLayout,
        latent: [usize; 3],
        tiles: VideoTileSettings,
    ) -> Result<Self> {
        let output = layout.pixel_grid(latent, true)?;
        let scale = layout.pixel_grid([1, 1, 1], false)?.axes;
        let length = |axis: usize, n: usize| -> Result<usize> {
            let full = n
                .checked_mul(scale[axis])
                .context("LTX tile extent overflow")?;
            Ok(if axis == 0 {
                full.saturating_sub(scale[0] - 1)
            } else {
                full
            })
        };
        let mut axes = [Vec::new(), Vec::new(), Vec::new()];
        let mut feather = [0; 3];
        let tiled = (0..3).any(|i| latent[i] > tiles.shape[i]);
        for (i, spans) in axes.iter_mut().enumerate() {
            let n = latent[i];
            let tile = tiles.shape[i];
            let overlap = tiles.overlap[i];
            ensure!(
                tile > overlap,
                "LTX tile overlap must be smaller than its extent"
            );
            let stop = if n <= tile { 1 } else { n - overlap };
            let mut covered = 0;
            for input in (0..stop).step_by(tile - overlap) {
                let latent = tile.min(n - input);
                let offset = input
                    .checked_mul(scale[i])
                    .context("LTX tile offset overflow")?;
                let pixels = length(i, latent)?;
                ensure!(
                    offset <= covered,
                    "LTX temporal tiles need overlap to cover the output"
                );
                covered = offset
                    .checked_add(pixels)
                    .context("LTX tile end overflow")?;
                spans.push(Span {
                    input,
                    latent,
                    offset,
                    pixels,
                });
            }
            ensure!(
                covered == output.axes[i],
                "LTX tiles do not cover the output"
            );
            if tiled {
                feather[i] = length(i, overlap)?;
            }
        }
        let mut bands = Vec::with_capacity(axes[0].len());
        let mut resident_frames = 0;
        for (i, t) in axes[0].iter().enumerate() {
            let end = axes[0]
                .get(i + 1)
                .map_or(output.axes[0], |span| span.offset);
            resident_frames = resident_frames.max(t.pixels);
            let mut tiles = Vec::new();
            for y in &axes[1] {
                for x in &axes[2] {
                    tiles.push(VideoTile {
                        source: [t.input, y.input, x.input],
                        latent: [t.latent, y.latent, x.latent],
                        destination: [t.offset, y.offset, x.offset],
                        pixels: [t.pixels, y.pixels, x.pixels],
                    });
                }
            }
            bands.push(VideoBand {
                tiles,
                ready: t.offset..end,
            });
        }
        Ok(Self {
            output,
            feather,
            bands,
            resident_frames,
        })
    }
}
