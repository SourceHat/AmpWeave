use super::DenoiserPack;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::ops::Range;

const MAX_ROWS: usize = i32::MAX as usize / (DenoiserPack::HEADS * DenoiserPack::HEAD_WIDTH);
const FRAME_RESCALE: f64 = 5. / 3.;
const FRAMES_PER_TOKEN: [usize; 5] = [1, 4, 4, 4, 4];

#[derive(Clone, Copy, Deserialize)]
pub struct LatentVideo {
    pub frames: usize,
    pub height: usize,
    pub width: usize,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ReferenceLatents {
    Image {
        height: usize,
        width: usize,
    },
    Audio {
        frames: usize,
    },
    Video {
        visual: LatentVideo,
        audio_frames: usize,
    },
}

#[derive(Clone, Copy, Deserialize)]
pub struct Keyframe {
    pub pixel_frame: usize,
    pub visual_frames: usize,
    pub audio_frames: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stream {
    Text,
    VisualReference,
    AudioReference,
    Video,
    Audio,
}

#[derive(Serialize)]
pub struct Segment {
    pub rows: Range<usize>,
    pub stream: Stream,
}

pub struct DenoiseLayout {
    positions: Vec<[f32; 3]>,
    segments: Vec<Segment>,
}

pub struct TimePlan {
    pub times: Vec<f32>,
    pub rows: Vec<i32>,
}

#[derive(Clone, Copy, Deserialize)]
pub struct DenoiseTime {
    pub sigma: f32,
    pub video_shift: f32,
    pub audio_shift: f32,
    pub visual_reference: f32,
    pub audio_reference: f32,
}

impl DenoiseTime {
    pub fn pika_model_sigma(self) -> f32 {
        // The installed CUDA reference implements Tensor / scalar with a
        // rounded reciprocal. Keep the multiply into and out of model time.
        ((self.sigma * 1000.) * 0.001).max(1e-6)
    }
}

fn duration(frames: usize) -> f64 {
    let full = frames / FRAMES_PER_TOKEN.len();
    let last = frames % FRAMES_PER_TOKEN.len();
    (full as f64 * 17. + FRAMES_PER_TOKEN[..last].iter().sum::<usize>() as f64) * FRAME_RESCALE
}

#[derive(Clone, Copy)]
struct Spatial {
    h: usize,
    w: usize,
    h_ratio: f64,
    w_ratio: f64,
}

impl Spatial {
    fn new(video: LatentVideo) -> Result<Self> {
        let (h, w) = (video.height, video.width);
        ensure!(
            video.frames > 0 && h > 0 && w > 0 && h.is_multiple_of(2) && w.is_multiple_of(2),
            "MiniMax H3 requires an even padded latent shape"
        );
        let area = ((h as f64) * (w as f64)).sqrt();
        Ok(Self {
            h: h / 2,
            w: w / 2,
            h_ratio: h as f64 / area,
            w_ratio: w as f64 / area,
        })
    }

    fn axis(p: usize, n: usize, ratio: f64) -> f64 {
        (p as f64 * (ratio / n as f64) + (1. - ratio) / 2.) * 32.
    }

    fn horizontal(self) -> [f64; 2] {
        [
            Self::axis(0, self.w, self.w_ratio),
            Self::axis(self.w - 1, self.w, self.w_ratio),
        ]
    }
}

impl DenoiseLayout {
    pub fn new(
        text_rows: usize,
        video: LatentVideo,
        audio_frames: usize,
        keyframes: &[Keyframe],
        references: &[ReferenceLatents],
    ) -> Result<Self> {
        let target = Spatial::new(video)?;
        let mut layout = Self {
            positions: Vec::new(),
            segments: Vec::new(),
        };
        ensure!(text_rows > 0, "empty MiniMax H3 text conditioning");
        layout.segment(
            text_rows,
            Stream::Text,
            (0..text_rows).map(|i| [i as f32, 0., 0.]),
        )?;
        let offset = text_rows as f64;
        let mut cursor = offset;
        for source in references {
            cursor += match *source {
                ReferenceLatents::Image { .. } => 1.,
                ReferenceLatents::Audio { frames } => frames as f64,
                ReferenceLatents::Video {
                    visual,
                    audio_frames,
                } => duration(visual.frames).max(audio_frames as f64),
            };
        }
        for k in keyframes {
            ensure!(
                k.visual_frames != 0 || k.audio_frames != 0,
                "empty MiniMax H3 keyframe"
            );
            let time = cursor + FRAME_RESCALE * k.pixel_frame as f64;
            layout.visual(k.visual_frames, target, time, Stream::VisualReference)?;
            layout.audio(k.audio_frames, target, time, Stream::AudioReference)?;
        }
        cursor = offset;
        for source in references {
            match *source {
                ReferenceLatents::Image { height, width } => {
                    let shape = Spatial::new(LatentVideo {
                        frames: 1,
                        height,
                        width,
                    })?;
                    layout.visual(1, shape, cursor, Stream::VisualReference)?;
                    cursor += 1.;
                }
                ReferenceLatents::Audio { frames } => {
                    layout.audio(frames, target, cursor, Stream::AudioReference)?;
                    cursor += frames as f64;
                }
                ReferenceLatents::Video {
                    visual,
                    audio_frames,
                } => {
                    let shape = Spatial::new(visual)?;
                    layout.audio(audio_frames, shape, cursor, Stream::AudioReference)?;
                    layout.visual(visual.frames, shape, cursor, Stream::VisualReference)?;
                    cursor += duration(visual.frames).max(audio_frames as f64);
                }
            }
        }
        layout.audio(audio_frames, target, cursor, Stream::Audio)?;
        layout.visual(video.frames, target, cursor, Stream::Video)?;
        Ok(layout)
    }

    fn segment(
        &mut self,
        rows: usize,
        stream: Stream,
        coordinates: impl IntoIterator<Item = [f32; 3]>,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let start = self.positions.len();
        ensure!(
            rows <= MAX_ROWS - start,
            "MiniMax H3 sequence exceeds native attention range"
        );
        self.positions.extend(coordinates);
        debug_assert_eq!(self.positions.len(), start + rows);
        self.segments.push(Segment {
            rows: start..start + rows,
            stream,
        });
        Ok(())
    }

    fn visual(&mut self, frames: usize, grid: Spatial, t: f64, stream: Stream) -> Result<()> {
        if frames == 0 {
            return Ok(());
        }
        let rows = frames
            .checked_mul(grid.h)
            .and_then(|n| n.checked_mul(grid.w))
            .context("MiniMax H3 visual row count overflow")?;
        let pos = (0..frames).flat_map(|frame| {
            let t = (t + duration(frame)) as f32;
            (0..grid.h).flat_map(move |r| {
                let h = Spatial::axis(r, grid.h, grid.h_ratio) as f32;
                (0..grid.w).map(move |c| [t, h, Spatial::axis(c, grid.w, grid.w_ratio) as f32])
            })
        });
        self.segment(rows, stream, pos)
    }

    fn audio(&mut self, frames: usize, grid: Spatial, t: f64, stream: Stream) -> Result<()> {
        let rows = frames
            .checked_mul(2)
            .context("MiniMax H3 audio row count overflow")?;
        let pos = grid
            .horizontal()
            .into_iter()
            .flat_map(|w| (0..frames).map(move |f| [(t + f as f64) as f32, 0., w as f32]));
        self.segment(rows, stream, pos)
    }

    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }
    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    /// Masks, when present, contain one strength per target patch or stereo row.
    pub fn time_plan(
        &self,
        t: DenoiseTime,
        text_tags: Option<&[u8]>,
        video_mask: Option<&[f32]>,
        audio_mask: Option<&[f32]>,
    ) -> Result<TimePlan> {
        self.plan(t, text_tags, video_mask, audio_mask, None)
    }

    /// Build time labels from a sampler sigma, including the model's conversion
    /// from the reference scheduler's 1,000-based timestep.
    pub fn sampler_time_plan(
        &self,
        mut t: DenoiseTime,
        text_tags: Option<&[u8]>,
        video_mask: Option<&[f32]>,
        audio_mask: Option<&[f32]>,
    ) -> Result<(DenoiseTime, TimePlan)> {
        ensure!(
            (0. ..=1.).contains(&t.sigma),
            "invalid MiniMax H3 sampler sigma"
        );
        let label = if self.segments.iter().any(|s| s.stream == Stream::Audio) {
            t.sigma = t.pika_model_sigma();
            None
        } else {
            let sigma = f64::from(t.sigma * 1000.) / 1000.;
            t.sigma = sigma as f32;
            Some((1. - sigma) as f32)
        };
        Ok((t, self.plan(t, text_tags, video_mask, audio_mask, label)?))
    }

    fn plan(
        &self,
        t: DenoiseTime,
        text_tags: Option<&[u8]>,
        video_mask: Option<&[f32]>,
        audio_mask: Option<&[f32]>,
        video_label: Option<f32>,
    ) -> Result<TimePlan> {
        ensure!(
            (0. ..=1.).contains(&t.sigma)
                && (0. ..=1.).contains(&t.visual_reference)
                && (0. ..=1.).contains(&t.audio_reference)
                && t.video_shift.is_finite()
                && t.video_shift > 0.
                && t.audio_shift.is_finite()
                && t.audio_shift > 0.,
            "invalid MiniMax H3 sampler time"
        );
        let audio = self.segments.iter().any(|s| s.stream == Stream::Audio);
        let lookup = |k| {
            self.segments
                .iter()
                .find(|s| s.stream == k)
                .map_or(0, |s| s.rows.len())
        };
        ensure!(
            text_tags.is_none_or(
                |tags| tags.len() == lookup(Stream::Text) && tags.iter().all(|&x| x <= 2)
            ),
            "invalid MiniMax H3 text modality tags"
        );
        for (mask, stream) in [(video_mask, Stream::Video), (audio_mask, Stream::Audio)] {
            ensure!(
                mask.is_none_or(
                    |m| m.len() == lookup(stream) && m.iter().all(|v| (0. ..=1.).contains(v))
                ),
                "invalid MiniMax H3 row mask"
            );
        }
        let vs = if audio { t.sigma.max(1e-6) } else { t.sigma };
        let base = vs / (t.video_shift + vs * (1. - t.video_shift));
        let a = base * t.audio_shift / (1. + (t.audio_shift - 1.) * base);
        ensure!(
            (0. ..=1.).contains(&a),
            "invalid MiniMax H3 shifted audio sigma"
        );
        let (v, a) = (video_label.unwrap_or(1. - vs), 1. - a);
        let video_mask = video_mask.filter(|m| m.iter().any(|&x| x < 1. - 1e-3));
        let audio_mask = audio_mask.filter(|m| m.iter().any(|&x| x < 1. - 1e-3));
        let mut rows = Vec::with_capacity(self.positions.len());
        for segment in &self.segments {
            for i in 0..segment.rows.len() {
                let key = match segment.stream {
                    Stream::Text => (v, text_tags.map_or(1, |p| p[i])),
                    Stream::VisualReference => (v.max(t.visual_reference), 0),
                    Stream::AudioReference => (a.max(t.audio_reference), 2),
                    Stream::Video => (
                        video_mask.map_or(v, |m| (1. - m[i] * vs).min(v.max(0.999))),
                        0,
                    ),
                    Stream::Audio => (audio_mask.map_or(a, |m| 1. - m[i] * (1. - a)), 2),
                };
                rows.push(key);
            }
        }
        let mut times: Vec<_> = rows.iter().map(|p| p.0).collect();
        if audio {
            times.extend([v, a]);
        }
        times.sort_unstable_by(f32::total_cmp);
        times.dedup_by(|a, b| a.total_cmp(b).is_eq());
        ensure!(
            times.len() <= u16::MAX as usize,
            "too many MiniMax H3 modulation states"
        );
        let rows = rows
            .into_iter()
            .map(|(v, tag)| {
                (times.binary_search_by(|p| p.total_cmp(&v)).unwrap() * 3) as i32 + i32::from(tag)
            })
            .collect();
        Ok(TimePlan { times, rows })
    }
}

pub fn shift_sigma(sigma: f64, from: f64, to: f64) -> f64 {
    let base = sigma / (from + sigma * (1. - from));
    base * to / (1. + (to - 1.) * base)
}

pub struct PddStep {
    start: usize,
    stop: usize,
    heads: usize,
}

impl PddStep {
    pub fn new(grid: &[f64], schedule: &[f32], sigma: f32) -> Result<Self> {
        check_grid(grid)?;
        ensure!(
            schedule.len() >= 2
                && schedule.iter().all(|v| (0. ..=1.).contains(v))
                && schedule.windows(2).all(|v| v[0] > v[1])
                && (0. ..=1.).contains(&sigma),
            "invalid MiniMax H3 PDD sampler schedule"
        );
        let nearest = |time: f32| {
            grid.iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    (*a - f64::from(time))
                        .abs()
                        .total_cmp(&(*b - f64::from(time)).abs())
                })
                .unwrap()
                .0
        };
        let step = schedule
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (*a - sigma).abs().total_cmp(&(*b - sigma).abs()))
            .unwrap()
            .0;
        let heads = grid.len() - 1;
        let start = nearest(sigma).min(heads - 1);
        let stop = nearest(schedule[(step + 1).min(schedule.len() - 1)]).max(start + 1);
        Ok(Self { start, stop, heads })
    }

    /// The first head is absolute. All other heads are offsets.
    pub fn coefficients(&self, grid: &[f64]) -> Result<Vec<f32>> {
        check_grid(grid)?;
        ensure!(
            grid.len() == self.heads + 1,
            "incompatible MiniMax H3 PDD head banks"
        );
        let total: f64 = grid[self.start..=self.stop]
            .windows(2)
            .map(|x| x[0] - x[1])
            .sum();
        let mut weights = vec![0.; self.heads];
        weights[0] = 1.;
        for i in self.start.max(1)..self.stop {
            weights[i] = (grid[i] - grid[i + 1]) as f32 / total as f32;
        }
        Ok(weights)
    }
}

pub(super) fn check_grid(grid: &[f64]) -> Result<()> {
    ensure!(
        (2..=65).contains(&grid.len())
            && grid.iter().all(|v| (0. ..=1.).contains(v))
            && grid.windows(2).all(|v| v[0] > v[1]),
        "invalid MiniMax H3 PDD head grid"
    );
    Ok(())
}
