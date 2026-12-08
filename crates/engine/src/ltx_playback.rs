//! Turn native LTX sampler latents into an MP4, one band at a time.
use crate::video_mp4::Mp4;
use ampweave_core::{
    ltx::{AudioGeometry, Geometry, VideoTileSettings},
    model::WeightArchive,
};
use ampweave_cuda::native::{
    Gpu,
    ltx::{AudioMelDecoder, AudioVocoder, SampledLatents, VideoPlayback},
};
use anyhow::{Context, Result, ensure};
use axum::body::Bytes;
use std::path::Path;

pub struct LtxPlayback {
    video: VideoPlayback,
    mel: AudioMelDecoder,
    vocoder: AudioVocoder,
}

pub struct ClipWriter {
    mp4: Mp4,
    size: [usize; 2],
    fps: u32,
    rate: u32,
    frames: usize,
}

pub struct ClipChunk<'a> {
    pub latents: &'a SampledLatents,
    pub video: Geometry,
    pub audio: AudioGeometry,
    pub overlap: usize,
    pub tiles: VideoTileSettings,
}

impl LtxPlayback {
    pub fn load(g: &Gpu, video: &WeightArchive, audio: &WeightArchive) -> Result<Self> {
        Ok(Self {
            video: VideoPlayback::load(g, video)?,
            mel: AudioMelDecoder::load(g, audio)?,
            vocoder: AudioVocoder::load(g, audio)?,
        })
    }

    pub fn writer(&self, ffmpeg: &Path, size: [u32; 2], fps: u32) -> Result<ClipWriter> {
        ClipWriter::new(
            ffmpeg,
            size,
            fps,
            self.vocoder.layout.output_rate.try_into()?,
        )
    }

    pub fn append(
        &self,
        g: &Gpu,
        writer: &mut ClipWriter,
        chunk: ClipChunk<'_>,
        cancelled: impl Fn() -> bool,
    ) -> Result<()> {
        let [width, height] = writer.size;
        let [left, top] = chunk.video.crop;
        let output = self.video.layout().pixel_grid(chunk.video.latent, true)?;
        let [count, canvas_h, canvas_w] = output.axes;
        ensure!(
            chunk.video.padded == [canvas_w, canvas_h]
                && left + width <= canvas_w
                && top + height <= canvas_h
                && chunk.overlap < count,
            "invalid LTX clip geometry"
        );
        ensure!(!cancelled(), "video decode cancelled");
        let [c, time, f] = chunk.audio.shape;
        ensure!(
            c == self.mel.layout.latent.channels && f == self.mel.layout.latent.frequencies,
            "invalid LTX clip audio geometry"
        );
        let mel = self.mel.forward(g, &chunk.latents.audio, time)?;
        let pcm = self.vocoder.render(g, &mel, &cancelled)?;
        ensure!(
            pcm.sample_rate == writer.rate,
            "invalid LTX clip sample rate"
        );
        let kept = count - chunk.overlap;
        writer.queue_audio(g.download(&pcm.interleaved)?, kept, chunk.overlap > 0)?;
        drop(pcm);
        drop(mel);

        let mut decoded = 0;
        let mut cropped = Vec::new();
        self.video.decode_tiled(
            g,
            &chunk.latents.video,
            chunk.video.latent,
            chunk.tiles,
            &cancelled,
            |group| {
                let [n, h, w] = group.shape;
                ensure!([h, w] == [canvas_h, canvas_w], "wrong LTX RGB output shape");
                let skip = chunk.overlap.saturating_sub(decoded).min(n);
                decoded += n;
                if skip == n {
                    return Ok(());
                }
                let data = g.download(&group.pixels)?;
                let stride = 3 * w;
                let pixels = &data[skip * h * stride..];
                if [width, height] == [w, h] {
                    writer.mp4.write(pixels)?;
                } else {
                    cropped.clear();
                    cropped.reserve((n - skip) * height * width * 3);
                    for frame in pixels.chunks_exact(h * stride) {
                        for row in frame.chunks_exact(stride).skip(top).take(height) {
                            cropped.extend_from_slice(&row[3 * left..3 * (left + width)]);
                        }
                    }
                    writer.mp4.write(&cropped)?;
                }
                Ok(())
            },
        )?;
        ensure!(
            decoded == count && !cancelled(),
            "LTX clip did not complete"
        );
        writer.frames = writer
            .frames
            .checked_add(kept)
            .context("MP4 frame count overflow")?;
        Ok(())
    }
}

impl ClipWriter {
    fn new(ffmpeg: &Path, size: [u32; 2], fps: u32, rate: u32) -> Result<Self> {
        ensure!(
            size.iter().all(|&n| n > 0) && fps > 0,
            "invalid MP4 video format"
        );
        Ok(Self {
            mp4: Mp4::with_stereo(ffmpeg, size[0], size[1], fps, rate)?,
            size: size.map(|n| n as usize),
            fps,
            rate,
            frames: 0,
        })
    }

    fn queue_audio(&mut self, mut pcm: Vec<f32>, frames: usize, tail: bool) -> Result<()> {
        let samples = |f: usize| -> Result<usize> {
            let numerator = f as u128 * u128::from(self.rate);
            let fps = u128::from(self.fps);
            let (q, r) = (numerator / fps, numerator % fps);
            let round = r * 2 > fps || (r * 2 == fps && q % 2 == 1);
            Ok((q + u128::from(round)).try_into()?)
        };
        let end = self
            .frames
            .checked_add(frames)
            .context("MP4 frame count overflow")?;
        let target = (samples(end)? - samples(self.frames)?)
            .checked_mul(2)
            .context("MP4 PCM size overflow")?;
        if pcm.len() > target && tail {
            let start = pcm.len() - target;
            pcm.copy_within(start.., 0);
        }
        let padding = target.saturating_sub(pcm.len());
        pcm.resize(target, 0.);
        if tail {
            pcm.rotate_right(padding);
        }
        self.mp4.write_stereo(pcm)
    }

    pub fn finish(self) -> Result<Bytes> {
        self.mp4.finish()
    }
}
