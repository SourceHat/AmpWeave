use super::{Gpu, Ptr, status};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;

unsafe extern "C" {
    fn ampweave_h3_stereo_noise(
        stream: Ptr,
        video: Ptr,
        audio: Ptr,
        video_words: usize,
        audio_words: usize,
        seed: u64,
        counter: &mut u64,
    ) -> i32;
}

/// Match successive CUDA randn draws of one video-then-audio tensor.
pub(super) struct PackedAvNoise {
    seed: u64,
    counter: u64,
}

impl PackedAvNoise {
    pub(super) fn new(seed: u64) -> Self {
        Self { seed, counter: 0 }
    }

    pub(super) fn fill(
        &mut self,
        g: &Gpu,
        video: &mut CudaSlice<f32>,
        audio: &mut CudaSlice<f32>,
    ) -> Result<()> {
        ensure!(
            !video.is_empty()
                && !audio.is_empty()
                && video.len().checked_add(audio.len()).is_some(),
            "invalid packed AV noise span"
        );
        let (v, a) = (video.len(), audio.len());
        status(
            unsafe {
                ampweave_h3_stereo_noise(
                    g.raw(),
                    g.write(video),
                    g.write(audio),
                    v,
                    a,
                    self.seed,
                    &mut self.counter,
                )
            },
            "packed AV Philox noise",
        )
    }
}
