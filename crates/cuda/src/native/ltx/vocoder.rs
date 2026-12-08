//! Stereo LTX audio synthesis, including the checkpoint's bandwidth extension.
use super::{Const, DecodedMel, Gpu, Ptr, status};
use crate::native::vocoder::{Filter, Generator, Names, Spec, parameter};
use ampweave_core::{
    ltx::{AudioVocoderLayout, GeneratorLayout},
    model::WeightArchive,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;

type Device = CudaSlice<f32>;

unsafe extern "C" {
    fn ampweave_ltx_audio_vocoder_pack(s: Ptr, x: Const, out: Ptr, bins: i32, count: usize) -> i32;
    fn ampweave_ltx_bwe_columns(
        s: Ptr,
        pcm: Const,
        col: Ptr,
        samples: i32,
        fft: i32,
        hop: i32,
        first: i32,
        rows: i32,
    ) -> i32;
    fn ampweave_ltx_bwe_magnitude(
        s: Ptr,
        uv: Const,
        magnitude: Ptr,
        bins: i32,
        count: usize,
    ) -> i32;
    fn ampweave_ltx_bwe_log(s: Ptr, x: Ptr, count: usize) -> i32;
    fn ampweave_ltx_bwe_skip(
        s: Ptr,
        pcm: Const,
        residual: Const,
        window: Const,
        out: Ptr,
        samples: i32,
        padded: i32,
        ratio: i32,
        wing: i32,
        count: usize,
    ) -> i32;
}

/// The untrained, replicate-padded Hann sinc filter on the skip path.
#[doc(hidden)]
pub fn hann_skip_filter(ratio: usize) -> Result<(usize, Vec<f32>)> {
    const LOBES: f32 = 6.;
    const ROLLOFF: f32 = 0.99;
    let wing = (LOBES / ROLLOFF).ceil() as usize;
    let taps = (2 * wing)
        .checked_mul(ratio)
        .and_then(|n| n.checked_add(1))
        .context("LTX resampler extent")?;
    ensure!(
        ratio > 0 && i32::try_from(taps).is_ok(),
        "invalid LTX resampling ratio"
    );
    let pi = std::f32::consts::PI;
    let weights = (0..taps)
        .map(|i| {
            let t = (i as f32 / ratio as f32 - wing as f32) * ROLLOFF;
            let window = (t.clamp(-LOBES, LOBES) * pi / LOBES / 2.).cos();
            let z = t * pi;
            let sinc = if z == 0. { 1. } else { z.sin() / z };
            sinc * (window * window) * ROLLOFF / ratio as f32
        })
        .collect();
    Ok((wing, weights))
}

fn load_generator(
    g: &Gpu,
    a: &WeightArchive,
    c: &GeneratorLayout,
    root: &str,
    bins: usize,
    clamp: bool,
) -> Result<Generator> {
    let filters = c
        .resblock_kernel_sizes
        .iter()
        .zip(&c.resblock_dilation_sizes)
        .map(|(&taps, d)| Filter { taps, dilation: d })
        .collect::<Vec<_>>();
    let upsamples = c
        .upsample_rates
        .iter()
        .copied()
        .zip(c.upsample_kernel_sizes.iter().copied())
        .collect::<Vec<_>>();
    Generator::load(
        g,
        a,
        Spec {
            root,
            names: Names::Split,
            input: 2 * bins,
            hidden: c.upsample_initial_channel,
            output: 2,
            upsamples: &upsamples,
            filters: &filters,
            post_bias: c.use_bias_at_final,
            clamp,
        },
    )
}

pub struct AudioPcm {
    pub sample_rate: u32,
    pub samples_per_channel: usize,
    /// Time-major stereo FP32, with left followed by right.
    pub interleaved: CudaSlice<f32>,
}

pub struct AudioVocoder {
    pub layout: AudioVocoderLayout,
    base: Generator,
    extension: Generator,
    dft: Device,
    filters: Device,
    skip: Device,
    wing: usize,
}

impl AudioVocoder {
    pub fn load(g: &Gpu, archive: &WeightArchive) -> Result<Self> {
        let layout = AudioVocoderLayout::open(archive)?;
        let fft = layout.analysis_fft;
        let mels = layout.analysis_mels;
        let bins = fft / 2 + 1;
        let (wing, hann) = hann_skip_filter(layout.ratio)?;
        Ok(Self {
            base: load_generator(
                g,
                archive,
                &layout.base,
                "vocoder.vocoder",
                layout.mel_bins,
                true,
            )?,
            extension: load_generator(
                g,
                archive,
                &layout.extension,
                "vocoder.bwe_generator",
                mels,
                false,
            )?,
            dft: parameter(
                g,
                archive,
                AudioVocoderLayout::FORWARD_BASIS,
                &[2 * bins, 1, fft],
            )?,
            filters: parameter(g, archive, AudioVocoderLayout::MEL_BASIS, &[mels, bins])?,
            skip: g.upload(&hann)?,
            wing,
            layout,
        })
    }

    fn analyse(
        &self,
        g: &Gpu,
        x: &Device,
        frames: usize,
        cancelled: &impl Fn() -> bool,
    ) -> Result<Device> {
        let (fft, hop, mels) = (
            self.layout.analysis_fft,
            self.layout.analysis_hop,
            self.layout.analysis_mels,
        );
        let bins = fft / 2 + 1;
        let samples: i32 = (x.len() / 2).try_into()?;
        let rows = 2 * frames;
        let tile = rows.min(256);
        let (mut columns, mut spectral, mut energy, mut mel): (Device, Device, Device, Device) = unsafe {
            (
                g.overwritten(tile * fft)?,
                g.overwritten(tile * 2 * bins)?,
                g.overwritten(tile * bins)?,
                g.overwritten(rows * mels)?,
            )
        };
        for first in (0..rows).step_by(tile) {
            ensure!(!cancelled(), "audio decode cancelled");
            let count = tile.min(rows - first);
            let mut col = columns.slice_mut(..count * fft);
            let mut spec = spectral.slice_mut(..count * 2 * bins);
            let mut amp = energy.slice_mut(..count * bins);
            let mut out = mel.slice_mut(first * mels..(first + count) * mels);
            status(
                unsafe {
                    ampweave_ltx_bwe_columns(
                        g.raw(),
                        g.read(x),
                        g.write(&mut col),
                        samples,
                        fft.try_into()?,
                        hop.try_into()?,
                        first.try_into()?,
                        count.try_into()?,
                    )
                },
                "LTX causal waveform windows",
            )?;
            g.gemm_f32_view(&col, &self.dft, &mut spec, (count, fft, 2 * bins), true)?;
            status(
                unsafe {
                    ampweave_ltx_bwe_magnitude(
                        g.raw(),
                        g.read_view(&spec),
                        g.write(&mut amp),
                        bins.try_into()?,
                        count * bins,
                    )
                },
                "LTX spectrum magnitude",
            )?;
            g.gemm_f32_view(&amp, &self.filters, &mut out, (count, bins, mels), true)?;
        }
        status(
            unsafe { ampweave_ltx_bwe_log(g.raw(), g.write(&mut mel), rows * mels) },
            "LTX log-mel analysis",
        )?;
        Ok(mel)
    }

    pub fn render(
        &self,
        g: &Gpu,
        mel: &DecodedMel,
        cancelled: impl Fn() -> bool,
    ) -> Result<AudioPcm> {
        self.render_observed(g, mel, cancelled, |_, _, _| Ok(()))
    }

    #[doc(hidden)]
    pub fn render_observed(
        &self,
        g: &Gpu,
        mel: &DecodedMel,
        cancelled: impl Fn() -> bool,
        mut observe: impl FnMut(&'static str, [usize; 2], &Device) -> Result<()>,
    ) -> Result<AudioPcm> {
        let [frames, bins, channels] = mel.shape;
        ensure!(
            channels == 2
                && bins == self.layout.mel_bins
                && frames.checked_mul(2 * bins) == Some(mel.values.len()),
            "LTX vocoder requires stereo mel frames"
        );
        let (low_frames, high_frames) = self.layout.samples(frames)?;
        let _: i32 = high_frames
            .checked_add(2 * self.wing * self.layout.ratio)
            .context("LTX PCM extent overflow")?
            .try_into()?;
        let mut packed = unsafe { g.overwritten(mel.values.len())? };
        status(
            unsafe {
                ampweave_ltx_audio_vocoder_pack(
                    g.raw(),
                    g.read(&mel.values),
                    g.write(&mut packed),
                    bins.try_into()?,
                    mel.values.len(),
                )
            },
            "LTX stereo mel layout",
        )?;
        let mut work = self.base.work(g, frames)?;
        let low = self.base.run(g, &packed, &mut work, &cancelled)?;
        drop(work);
        drop(packed);
        ensure!(
            low.len() == 2 * low_frames,
            "wrong low-rate LTX waveform length"
        );
        observe("low_pcm", [low_frames, 2], &low)?;

        let hop = self.layout.analysis_hop;
        let analysis = low_frames.div_ceil(hop);
        let padded = analysis * hop;
        let mel = self.analyse(g, &low, analysis, &cancelled)?;
        observe(
            "analysis_mel",
            [analysis, 2 * self.layout.analysis_mels],
            &mel,
        )?;
        let mut work = self.extension.work(g, analysis)?;
        let residual = self.extension.run(g, &mel, &mut work, &cancelled)?;
        drop(work);
        let ratio = self.layout.ratio;
        ensure!(
            residual.len() == 2 * padded * ratio,
            "wrong LTX bandwidth residual length"
        );
        observe("residual", [padded * ratio, 2], &residual)?;

        let count = high_frames * 2;
        let mut out = unsafe { g.overwritten(count)? };
        status(
            unsafe {
                ampweave_ltx_bwe_skip(
                    g.raw(),
                    g.read(&low),
                    g.read(&residual),
                    g.read(&self.skip),
                    g.write(&mut out),
                    low_frames.try_into()?,
                    padded.try_into()?,
                    ratio.try_into()?,
                    self.wing.try_into()?,
                    count,
                )
            },
            "LTX resampled skip and bandwidth residual",
        )?;
        Ok(AudioPcm {
            sample_rate: self.layout.output_rate.try_into()?,
            samples_per_channel: high_frames,
            interleaved: out,
        })
    }
}
