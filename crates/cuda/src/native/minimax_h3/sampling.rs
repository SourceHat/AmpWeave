//! Flow updates on channel-major FP32 latents, with checkpoint BF16 boundaries.
use crate::native::{Const, Gpu, Ptr, status};
use ampweave_core::minimax_h3::DenoiseTime;
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;
use half::bf16;
use std::ptr;

unsafe extern "C" {
    fn ampweave_h3_model_input(stream: Ptr, x: Const, out: Ptr, count: i32, carry: f32) -> i32;
    fn ampweave_h3_sampler_step(
        stream: Ptr,
        state: Ptr,
        head: Const,
        noise: Const,
        count: i32,
        sigma: f32,
        next: f32,
        carry: f32,
        source_scale: f32,
        velocity_scale: f32,
        euler: bool,
    ) -> i32;
    fn ampweave_h3_scale_sample(stream: Ptr, state: Ptr, count: i32, gain: f32) -> i32;
}

#[derive(Clone, Copy)]
pub struct AudioCarry {
    input: f32,
    source_scale: f32,
    velocity_scale: f32,
}

impl AudioCarry {
    pub fn at(time: DenoiseTime) -> Result<Self> {
        ensure!(
            (0. ..=1.).contains(&time.sigma)
                && time.video_shift.is_finite()
                && time.video_shift > 0.
                && time.audio_shift.is_finite()
                && time.audio_shift > 0.,
            "invalid Pika audio timestep"
        );
        let v = time.pika_model_sigma();
        let base = v / (time.video_shift + v * (1. - time.video_shift));
        let a = time.audio_shift * base / (1. + (time.audio_shift - 1.) * base);
        let scale = time.video_shift / time.audio_shift;
        let bf = |x| bf16::from_f32(x).to_f32();
        let input = if scale == 1. { 1. } else { bf(a / v) };
        let velocity_scale = bf(1. + (scale - 1.) * a);
        ensure!(
            scale.is_finite() && input.is_finite() && velocity_scale.is_finite(),
            "invalid Pika audio carry"
        );
        Ok(Self {
            input,
            source_scale: 1. - scale,
            velocity_scale,
        })
    }
}

/// Round the current sampler state to the model's input dtype. Pika audio
/// passes the carried state before patchification.
pub fn model_latents(
    g: &Gpu,
    state: &CudaSlice<f32>,
    audio: Option<AudioCarry>,
) -> Result<CudaSlice<f32>> {
    let mut out = unsafe { g.overwritten(state.len())? };
    status(
        unsafe {
            ampweave_h3_model_input(
                g.raw(),
                g.read(state),
                g.write(&mut out),
                state.len().try_into()?,
                audio.map_or(1., |a| a.input),
            )
        },
        "MiniMax H3 sampler input",
    )?;
    Ok(out)
}

pub(super) fn finish_audio(g: &Gpu, state: &mut CudaSlice<f32>, time: DenoiseTime) -> Result<()> {
    let gain = time.audio_shift / time.video_shift;
    status(
        unsafe { ampweave_h3_scale_sample(g.raw(), g.write(state), state.len().try_into()?, gain) },
        "MiniMax H3 audio sampler output",
    )
}

pub enum FlowUpdate<'a> {
    Euler,
    /// The terminal Pika step returns x0; other steps take fresh FP32 noise.
    Renoise {
        noise: Option<&'a CudaSlice<f32>>,
        audio: Option<AudioCarry>,
    },
}

/// Apply a saved sampler step to an unpacked, positive output head prediction.
/// Audio remains in the sampler's carried representation.
pub fn flow_update(
    g: &Gpu,
    state: &mut CudaSlice<f32>,
    head: &CudaSlice<f32>,
    (sigma, next): (f32, f32),
    update: FlowUpdate<'_>,
) -> Result<()> {
    ensure!(
        !state.is_empty()
            && state.len() == head.len()
            && (0. ..=1.).contains(&sigma)
            && next >= 0.
            && next < sigma,
        "invalid MiniMax H3 flow update"
    );
    let (noise, audio, euler) = match update {
        FlowUpdate::Euler => (None, None, true),
        FlowUpdate::Renoise { noise, audio } => {
            ensure!(
                noise.is_some() == (next > 0.) && noise.is_none_or(|n| n.len() == state.len()),
                "invalid Pika renoise input"
            );
            (noise, audio, false)
        }
    };
    let carry = audio.unwrap_or(AudioCarry {
        input: 1.,
        source_scale: 0.,
        velocity_scale: 1.,
    });
    status(
        unsafe {
            ampweave_h3_sampler_step(
                g.raw(),
                g.write(state),
                g.read(head),
                noise.map_or(ptr::null(), |n| g.read(n)),
                state.len().try_into()?,
                sigma,
                next,
                carry.input,
                carry.source_scale,
                carry.velocity_scale,
                euler,
            )
        },
        "MiniMax H3 flow update",
    )
}
