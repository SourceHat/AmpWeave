//! LTX dual projection of the Gemma4 layer stack, before the modality connectors.
use super::{Const, EncodedText, Gpu, Linear, Ptr, status};
use crate::native::inkling::loader::Stager;
use ampweave_core::ltx::TextCheckpoint;
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::ops::Range;

#[repr(C)]
#[derive(Clone, Copy)]
struct Tile {
    layers: u32,
    width: u32,
    rows: u32,
    first: u32,
    count: u32,
}

unsafe extern "C" {
    fn ampweave_ltx_text_inverse(stream: Ptr, states: Const, inverse: Ptr, tile: Tile) -> i32;
    fn ampweave_ltx_text_pack(
        stream: Ptr,
        states: Const,
        inverse: Const,
        packed: Ptr,
        tile: Tile,
        gain: f32,
    ) -> i32;
}

pub struct TextProjection {
    hidden: usize,
    layers: usize,
    video: Linear,
    audio: Linear,
}

pub struct TextProjectionWork {
    tile_rows: usize,
    inverse: CudaSlice<u16>,
    packed: CudaSlice<u16>,
    accumulator: CudaSlice<f32>,
}

/// Row-major audio and video features prior to the denoiser's text connectors.
pub struct ProjectedText {
    pub video: CudaSlice<u16>,
    pub audio: CudaSlice<u16>,
}

impl TextProjection {
    pub fn load(g: &Gpu, checkpoint: &TextCheckpoint) -> Result<Self> {
        let archive = &checkpoint.weights;
        let mut stage = Stager::new(g)?;
        let mut open = |stream, output| {
            Linear::load_with(
                archive,
                &format!("text_embedding_projection.{stream}_aggregate_embed"),
                checkpoint.projection_columns,
                output,
                true,
                |key, bytes| stage.upload(&mut archive.open_tensor(key)?, bytes, |_| Ok(())),
            )
        };
        let [video_width, audio_width] = checkpoint.projection_outputs;
        Ok(Self {
            hidden: checkpoint.text.hidden_size,
            layers: checkpoint.layers.len() + 1,
            video: open("video", video_width)?,
            audio: open("audio", audio_width)?,
        })
    }

    pub fn project(&self, g: &Gpu, text: &EncodedText) -> Result<ProjectedText> {
        self.forward(
            g,
            &text.states,
            0..text.rows,
            &mut self.workspace(g, text.rows)?,
        )
    }

    pub fn workspace(&self, g: &Gpu, tile_rows: usize) -> Result<TextProjectionWork> {
        let tile_rows = tile_rows.min(128);
        ensure!(tile_rows > 0, "empty LTX text projection workspace");
        let size = |width| {
            tile_rows
                .checked_mul(width)
                .context("LTX text projection tile overflow")
        };
        Ok(TextProjectionWork {
            tile_rows,
            inverse: unsafe { g.overwritten(size(self.layers)?)? },
            packed: unsafe { g.overwritten(size(self.video.width)?)? },
            accumulator: unsafe {
                g.overwritten(size(self.video.columns.max(self.audio.columns))?)?
            },
        })
    }

    /// Take [layer, token, hidden] BF16 from Gemma4 and project only the requested token rows.
    pub fn forward(
        &self,
        g: &Gpu,
        states: &CudaSlice<u16>,
        retain: Range<usize>,
        work: &mut TextProjectionWork,
    ) -> Result<ProjectedText> {
        let rows = self.video.rows(states.len())?;
        ensure!(
            retain.start < retain.end && retain.end <= rows,
            "LTX retained text span exceeds its layer stack"
        );
        let length = retain.len();
        let inputs = self.video.width;
        ensure!(
            work.tile_rows * inputs <= work.packed.len()
                && work.tile_rows * self.layers <= work.inverse.len(),
            "LTX text workspace does not match its projection"
        );
        let size = |width| {
            length
                .checked_mul(width)
                .context("LTX projected text size overflow")
        };
        let mut video = unsafe { g.overwritten(size(self.video.columns)?)? };
        let mut audio = unsafe { g.overwritten(size(self.audio.columns)?)? };
        for first in retain.clone().step_by(work.tile_rows) {
            let count = work.tile_rows.min(retain.end - first);
            let tile = Tile {
                layers: self.layers.try_into()?,
                width: self.hidden.try_into()?,
                rows: rows.try_into()?,
                first: first.try_into()?,
                count: count.try_into()?,
            };
            status(
                unsafe {
                    ampweave_ltx_text_inverse(
                        g.raw(),
                        g.read(states),
                        g.write(&mut work.inverse),
                        tile,
                    )
                },
                "LTX text inverse RMS",
            )?;
            let start = first - retain.start;
            for (projection, output) in [(&self.video, &mut video), (&self.audio, &mut audio)] {
                let gain = (projection.columns as f64 / self.hidden as f64).sqrt() as f32;
                let mut packed = work.packed.slice_mut(..count * inputs);
                status(
                    unsafe {
                        ampweave_ltx_text_pack(
                            g.raw(),
                            g.read(states),
                            g.read(&work.inverse),
                            g.write(&mut packed),
                            tile,
                            gain,
                        )
                    },
                    "LTX text feature packing",
                )?;
                let n = projection.columns;
                let mut dest = output.slice_mut(start * n..(start + count) * n);
                projection.forward_f32_bias(g, &packed, &mut dest, &mut work.accumulator)?;
            }
        }
        Ok(ProjectedText { video, audio })
    }
}
