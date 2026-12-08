use super::{Gpu, Linear, Ptr, status};
use crate::native::ltx_modulation::{AffineMode, BlockModulations, Modulation};
use ampweave_core::{
    ltx::{Checkpoint, TimeRole},
    model::WeightArchive,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtrMut};

unsafe extern "C" {
    fn ampweave_qwen_image_activation(stream: Ptr, x: Ptr, count: i32, gelu: i32) -> i32;
}

pub(super) struct FeedForward {
    up: Linear,
    down: Linear,
}

impl FeedForward {
    fn load(
        g: &Gpu,
        pack: &Checkpoint,
        layer: usize,
        name: &str,
        width: usize,
        bias: bool,
    ) -> Result<Self> {
        Self::load_named(
            g,
            &pack.denoiser,
            &format!("transformer_blocks.{layer}.{name}"),
            width,
            bias,
        )
    }

    pub(super) fn load_named(
        g: &Gpu,
        weights: &WeightArchive,
        prefix: &str,
        width: usize,
        bias: bool,
    ) -> Result<Self> {
        let up = format!("{prefix}.net.0.proj");
        let down = format!("{prefix}.net.2");
        let shape = &weights
            .tensor(&format!("model.diffusion_model.{up}.weight"))?
            .shape;
        let [inner, input] = shape.as_slice() else {
            anyhow::bail!("invalid LTX feed-forward matrix shape");
        };
        ensure!(
            *input == width && *inner > 0,
            "invalid LTX feed-forward width"
        );
        Ok(Self {
            up: Linear::load(g, weights, &up, width, *inner, bias)?,
            down: Linear::load(g, weights, &down, *inner, width, bias)?,
        })
    }

    pub(super) fn forward(
        &self,
        g: &Gpu,
        state: &CudaSlice<u16>,
        scratch: &mut CudaSlice<u8>,
    ) -> Result<CudaSlice<u16>> {
        let mut expanded = self.up.forward(g, state, scratch)?;
        gelu(g, &mut expanded)?;
        self.down.forward(g, &expanded, scratch)
    }

    fn apply(
        &self,
        g: &Gpu,
        state: &mut CudaSlice<u16>,
        clock: &Modulation<'_>,
        mode: AffineMode,
        work: &mut FeedForwardWork,
    ) -> Result<()> {
        let rows = self.up.rows(state.len())?;
        let (width, inner) = (self.up.width, self.up.columns);
        ensure!(
            work.tile_rows
                .checked_mul(width)
                .is_some_and(|n| n <= work.hidden.len())
                && work
                    .tile_rows
                    .checked_mul(inner)
                    .is_some_and(|n| n <= work.inner.len()),
            "LTX feed-forward workspace shape mismatch"
        );
        for first in (0..rows).step_by(work.tile_rows) {
            let count = work.tile_rows.min(rows - first);
            let mut row = state.slice_mut(first * width..(first + count) * width);
            let mut hidden = work.hidden.slice_mut(..count * width);
            let mut expanded = work.inner.slice_mut(..count * inner);
            clock.transform(g, first, &row, &mut hidden, [3, 4], mode)?;
            self.up
                .forward_into(g, &hidden, &mut expanded, &mut work.affine)?;
            gelu(g, &mut expanded)?;
            self.down
                .forward_into(g, &expanded, &mut hidden, &mut work.affine)?;
            clock.add_residual(g, first, &mut row, &hidden, 5, true)?;
        }
        Ok(())
    }
}

fn gelu(g: &Gpu, expanded: &mut impl DevicePtrMut<u16>) -> Result<()> {
    let count = expanded.len().try_into()?;
    status(
        unsafe { ampweave_qwen_image_activation(g.raw(), g.write(expanded), count, 1) },
        "LTX tanh GELU",
    )
}

/// Full precision checkpoint feed-forward branches, sharing scratch across the two streams.
pub struct AvFeedForward {
    video: FeedForward,
    audio: FeedForward,
}

pub struct FeedForwardWork {
    tile_rows: usize,
    hidden: CudaSlice<u16>,
    inner: CudaSlice<u16>,
    affine: CudaSlice<u8>,
}

impl AvFeedForward {
    pub fn load(g: &Gpu, pack: &Checkpoint, layer: usize) -> Result<Self> {
        ensure!(layer < pack.layers, "LTX feed-forward block out of range");
        Ok(Self {
            video: FeedForward::load(g, pack, layer, "ff", pack.video.width, pack.video_ff_bias)?,
            audio: FeedForward::load(
                g,
                pack,
                layer,
                "audio_ff",
                pack.audio.width,
                pack.audio_ff_bias,
            )?,
        })
    }

    pub fn workspace(&self, g: &Gpu, tile_rows: usize) -> Result<FeedForwardWork> {
        ensure!(tile_rows > 0, "empty LTX feed-forward workspace");
        let words =
            |a: usize, b: usize| tile_rows.checked_mul(a.max(b)).context("LTX tile overflow");
        let hidden = words(self.video.up.width, self.audio.up.width)?;
        let inner = words(self.video.up.columns, self.audio.up.columns)?;
        Ok(FeedForwardWork {
            tile_rows,
            hidden: unsafe { g.overwritten(hidden)? },
            inner: unsafe { g.overwritten(inner)? },
            affine: unsafe { g.overwritten(1 << 20)? },
        })
    }

    pub fn apply(
        &self,
        g: &Gpu,
        video: &mut CudaSlice<u16>,
        audio: &mut CudaSlice<u16>,
        mods: &BlockModulations<'_>,
        work: &mut FeedForwardWork,
    ) -> Result<()> {
        self.apply_enabled(g, Some(video), Some(audio), mods, work)
    }

    pub(super) fn apply_enabled(
        &self,
        g: &Gpu,
        video: Option<&mut CudaSlice<u16>>,
        audio: Option<&mut CudaSlice<u16>>,
        mods: &BlockModulations<'_>,
        work: &mut FeedForwardWork,
    ) -> Result<()> {
        if let Some(video) = video {
            self.video.apply(
                g,
                video,
                mods.get(TimeRole::VideoSelf)?,
                AffineMode::FusedRms,
                work,
            )?;
        }
        if let Some(audio) = audio {
            self.audio.apply(
                g,
                audio,
                mods.get(TimeRole::AudioSelf)?,
                AffineMode::StagedRms,
                work,
            )?;
        }
        Ok(())
    }
}
