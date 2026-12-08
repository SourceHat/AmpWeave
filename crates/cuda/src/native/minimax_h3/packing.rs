use crate::native::{Const, Gpu, Ptr, status};
use ampweave_core::minimax_h3::{DenoiserPack as P, LatentVideo};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;

unsafe extern "C" {
    fn ampweave_h3_video_latents(
        stream: Ptr,
        input: Const,
        output: Ptr,
        frames: i32,
        height: i32,
        width: i32,
        inverse: bool,
    ) -> i32;
    fn ampweave_h3_audio_latents(
        stream: Ptr,
        input: Const,
        output: Ptr,
        frames: i32,
        inverse: bool,
    ) -> i32;
}

#[derive(Clone, Copy)]
pub enum LatentPacking {
    /// Channel-major [24, frames, height, width].
    Video(LatentVideo),
    /// Channel-major [32, 2, frames].
    Stereo { frames: usize },
}

impl LatentPacking {
    pub fn padded_video(shape: LatentVideo) -> Result<LatentVideo> {
        Self::Video(shape).lengths()?;
        Ok(LatentVideo {
            frames: shape.frames,
            height: shape.height.next_multiple_of(2),
            width: shape.width.next_multiple_of(2),
        })
    }

    fn lengths(self) -> Result<(usize, usize)> {
        match self {
            Self::Video(s) => {
                ensure!(
                    [s.frames, s.height, s.width]
                        .into_iter()
                        .all(|n| n > 0 && n < i32::MAX as usize),
                    "invalid MiniMax H3 latent dimensions"
                );
                let count = |height: usize, width: usize| {
                    s.frames
                        .checked_mul(height)
                        .and_then(|n| n.checked_mul(width))
                        .and_then(|n| n.checked_mul(P::VIDEO_PATCH / 4))
                        .filter(|&n| n <= i32::MAX as usize)
                        .context("MiniMax H3 latent exceeds CUDA span")
                };
                Ok((
                    count(s.height, s.width)?,
                    count(s.height.next_multiple_of(2), s.width.next_multiple_of(2))?,
                ))
            }
            Self::Stereo { frames } => {
                let count = frames
                    .checked_mul(P::AUDIO_PATCH * 2)
                    .filter(|n| (1..=i32::MAX as usize).contains(n))
                    .context("invalid H3 audio span")?;
                Ok((count, count))
            }
        }
    }

    pub fn pack(self, g: &Gpu, input: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        self.transform(g, input, false)
    }

    pub fn unpack(self, g: &Gpu, rows: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        self.transform(g, rows, true)
    }

    fn transform(self, g: &Gpu, input: &CudaSlice<f32>, inverse: bool) -> Result<CudaSlice<f32>> {
        let (a, b) = self.lengths()?;
        let (expected, size) = if inverse { (b, a) } else { (a, b) };
        ensure!(
            input.len() == expected,
            "MiniMax H3 latent buffer has the wrong shape"
        );
        let mut out = unsafe { g.overwritten(size)? };
        let (stream, input, output) = (g.raw(), g.read(input), g.write(&mut out));
        status(
            unsafe {
                match self {
                    Self::Video(s) => ampweave_h3_video_latents(
                        stream,
                        input,
                        output,
                        s.frames.try_into()?,
                        s.height.try_into()?,
                        s.width.try_into()?,
                        inverse,
                    ),
                    Self::Stereo { frames } => ampweave_h3_audio_latents(
                        stream,
                        input,
                        output,
                        frames.try_into()?,
                        inverse,
                    ),
                }
            },
            "MiniMax H3 latent packing",
        )?;
        Ok(out)
    }
}
