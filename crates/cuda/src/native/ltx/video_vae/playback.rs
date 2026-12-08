//! Decode overlapping LTX tiles into a rolling frame buffer.
use super::{Const, Gpu, Grid, Ptr, VideoVaeContext, VideoVaePixels, status};
use ampweave_core::{
    ltx::{DecodeGrid, VideoDecodePlan, VideoDecoderLayout, VideoTileSettings},
    model::WeightArchive,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;

unsafe extern "C" {
    fn ampweave_ltx_playback_gather(
        s: Ptr,
        x: Const,
        dst: Ptr,
        volume: Grid,
        base: Grid,
        tile: Grid,
        channels: i32,
    ) -> i32;
    fn ampweave_ltx_playback_noise(s: Ptr, dst: Ptr, words: usize) -> i32;
    fn ampweave_ltx_playback_blend(
        s: Ptr,
        accum: Ptr,
        x: Const,
        ring: Grid,
        at: Grid,
        tile: Grid,
        ramp: Grid,
    ) -> i32;
    fn ampweave_ltx_playback_emit(
        s: Ptr,
        accum: Ptr,
        rgb: Ptr,
        ring: Grid,
        first: i32,
        frames: i32,
    ) -> i32;
}

pub struct RgbFrames {
    pub shape: [usize; 3],
    pub pixels: CudaSlice<u8>,
}

pub struct VideoPlayback {
    context: VideoVaeContext,
    pixels: VideoVaePixels,
}

/// BF16 channel-first noise. Each tile starts with the codec's fixed seed.
#[doc(hidden)]
pub fn pixel_noise(g: &Gpu, words: usize) -> Result<CudaSlice<u16>> {
    ensure!(words > 0, "empty LTX video noise");
    let mut noise = unsafe { g.overwritten(words)? };
    status(
        unsafe { ampweave_ltx_playback_noise(g.raw(), g.write(&mut noise), words) },
        "LTX pixel decoder noise",
    )?;
    Ok(noise)
}

impl VideoPlayback {
    pub fn load(g: &Gpu, weights: &WeightArchive) -> Result<Self> {
        Ok(Self {
            context: VideoVaeContext::load(g, weights)?,
            pixels: VideoVaePixels::load(g, weights)?,
        })
    }

    pub fn layout(&self) -> &VideoDecoderLayout {
        &self.context.layout
    }

    /// Decode the channel-first clip and emit finished RGB frames in order.
    pub fn decode_tiled(
        &self,
        g: &Gpu,
        latent: &CudaSlice<f32>,
        axes: [usize; 3],
        settings: VideoTileSettings,
        cancelled: impl Fn() -> bool,
        mut emit: impl FnMut(RgbFrames) -> Result<()>,
    ) -> Result<()> {
        let src = self.layout().latent_grid(axes, false)?;
        let plan = VideoDecodePlan::new(self.layout(), axes, settings)?;
        ensure!(
            latent.len() == src.words()? && plan.output.channels == 3,
            "invalid LTX video playback input"
        );
        let channels: i32 = src.channels.try_into()?;
        let volume = Grid::from_volume(src)?;
        let [_, height, width] = plan.output.axes;
        let ring = DecodeGrid {
            axes: [plan.resident_frames, height, width],
            channels: 4,
        };
        let mut accumulator = g.zeros::<f32>(ring.words()?)?;
        let canvas = Grid::from_volume(ring)?;
        let ramp = Grid::from_axes(plan.feather)?;

        for band in &plan.bands {
            for tile in &band.tiles {
                ensure!(!cancelled(), "video decode cancelled");
                let source = self.layout().latent_grid(tile.latent, false)?;
                let mut z = unsafe { g.overwritten(source.words()?)? };
                status(
                    unsafe {
                        ampweave_ltx_playback_gather(
                            g.raw(),
                            g.read(latent),
                            g.write(&mut z),
                            volume,
                            Grid::from_axes(tile.source)?,
                            Grid::from_volume(source)?,
                            channels,
                        )
                    },
                    "LTX video tile gather",
                )?;
                let context = self.context.forward(g, &z, tile.latent, true, true)?;
                drop(z);
                let expected = self.layout().pixels_from_context(context.grid)?;
                let noise = pixel_noise(g, expected.words()?)?;
                let pixels = self.pixels.forward(g, &context, &noise)?;
                ensure!(
                    pixels.grid.axes == tile.pixels,
                    "incorrect LTX video tile span"
                );
                status(
                    unsafe {
                        ampweave_ltx_playback_blend(
                            g.raw(),
                            g.write(&mut accumulator),
                            g.read(&pixels.words),
                            canvas,
                            Grid::from_axes(tile.destination)?,
                            Grid::from_volume(pixels.grid)?,
                            ramp,
                        )
                    },
                    "LTX video overlap blend",
                )?;
            }
            // Later bands can only touch frames at or after this band's ready range.
            for first in band.ready.clone().step_by(4) {
                ensure!(!cancelled(), "video decode cancelled");
                let shape = [(band.ready.end - first).min(4), height, width];
                let rgb = DecodeGrid {
                    axes: shape,
                    channels: 3,
                }
                .words()
                .context("LTX RGB frame size")?;
                let mut pixels = unsafe { g.overwritten(rgb)? };
                status(
                    unsafe {
                        ampweave_ltx_playback_emit(
                            g.raw(),
                            g.write(&mut accumulator),
                            g.write(&mut pixels),
                            canvas,
                            first.try_into()?,
                            shape[0].try_into()?,
                        )
                    },
                    "LTX finalized RGB frames",
                )?;
                emit(RgbFrames { shape, pixels })?;
            }
        }
        Ok(())
    }
}
