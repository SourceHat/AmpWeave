use super::{AudioGeometry, Checkpoint, Geometry, Stream};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize)]
pub struct RopeConfig {
    rope_type: String,
    frequencies_precision: String,
    positional_embedding_theta: f64,
    positional_embedding_max_pos: [f32; 3],
    audio_positional_embedding_max_pos: [f32; 1],
    audio_cross_attention_dim: usize,
    use_middle_indices_grid: bool,
}

impl RopeConfig {
    pub(super) fn audio_text_width(&self) -> usize {
        self.audio_cross_attention_dim
    }

    pub(super) fn split(&self) -> bool {
        self.rope_type == "split"
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Serialize)]
pub struct SplitLayout {
    pub rows: u32,
    pub half_width: u32,
    pub head_pairs: u32,
    pub axes: u32,
    pub bands: u32,
    pub pad: u32,
    pub extents: [u32; 3],
    pub strides: [u32; 3],
    pub offsets: [u32; 3],
}

/// Checkpoint BF16 rotation coefficients, factored by coordinate axis.
pub struct SplitRope {
    layout: SplitLayout,
    pairs: Vec<u32>,
}

impl SplitRope {
    pub fn layout(&self) -> SplitLayout {
        self.layout
    }

    /// Low word is cosine; high word is sine.
    pub fn pairs(&self) -> &[u32] {
        &self.pairs
    }

    pub fn pair(&self, row: u32, column: u32) -> Option<u32> {
        let l = self.layout;
        if row >= l.rows || column >= l.half_width {
            return None;
        }
        if column < l.pad {
            return Some(u32::from(bf16::ONE.to_bits()));
        }
        let index = column - l.pad;
        let axis = (index % l.axes) as usize;
        let coordinate = row / l.strides[axis] % l.extents[axis];
        let at = l.offsets[axis] + coordinate * l.bands + index / l.axes;
        self.pairs.get(at as usize).copied()
    }

    pub(super) fn build<const AXES: usize>(
        shape: [usize; 3],
        stream: Stream,
        theta: f64,
        limits: [f32; AXES],
        midpoint: bool,
        coordinates: impl Fn(usize, usize) -> [f32; 2],
    ) -> Result<Self> {
        ensure!(AXES == 1 || AXES == 3, "invalid LTX rotary axes");
        ensure!(
            stream.head_dim > 0
                && stream.head_dim.is_multiple_of(2)
                && stream.heads.checked_mul(stream.head_dim) == Some(stream.width)
                && shape.iter().all(|&n| n > 0)
                && theta.is_finite()
                && theta > 0.
                && limits.iter().all(|x| x.is_finite() && *x > 0.),
            "invalid LTX rotary embedding geometry"
        );
        let plane = shape[1]
            .checked_mul(shape[2])
            .context("LTX rotary plane overflow")?;
        let rows = shape[0]
            .checked_mul(plane)
            .context("LTX rotary grid overflow")?;
        let half = stream.width / 2;
        let bands = half / AXES;
        ensure!(bands > 0, "empty LTX rotary frequency grid");
        let mut layout = SplitLayout {
            rows: rows.try_into()?,
            half_width: half.try_into()?,
            head_pairs: (stream.head_dim / 2).try_into()?,
            axes: AXES.try_into()?,
            bands: bands.try_into()?,
            pad: (half % AXES).try_into()?,
            extents: [
                shape[0].try_into()?,
                shape[1].try_into()?,
                shape[2].try_into()?,
            ],
            strides: [plane.try_into()?, shape[2].try_into()?, 1],
            offsets: [0; 3],
        };
        let mut pairs = Vec::new();
        let frequencies: Vec<_> = (0..bands)
            .map(|i| {
                let power = if i == 0 {
                    0.
                } else if i + 1 == bands {
                    1.
                } else {
                    i as f64 * (1. / (bands - 1) as f64)
                };
                (theta.powf(power) * std::f64::consts::FRAC_PI_2) as f32
            })
            .collect();
        for (axis, &limit) in limits.iter().enumerate() {
            layout.offsets[axis] = pairs.len().try_into()?;
            let count = shape[axis]
                .checked_mul(bands)
                .context("LTX rotary table overflow")?;
            let _: u32 = pairs
                .len()
                .checked_add(count)
                .context("LTX rotary table overflow")?
                .try_into()?;
            pairs.try_reserve_exact(count)?;
            for coordinate in 0..shape[axis] {
                let [start, end] = coordinates(axis, coordinate);
                let position = if midpoint { (start + end) / 2. } else { start };
                let phase = (position / limit) * 2. - 1.;
                for &frequency in &frequencies {
                    let (sin, cos) = (frequency * phase).sin_cos();
                    pairs.push(
                        u32::from(bf16::from_f32(cos).to_bits())
                            | (u32::from(bf16::from_f32(sin).to_bits()) << 16),
                    );
                }
            }
        }
        Ok(Self { layout, pairs })
    }
}

pub struct AvRope {
    pub video: SplitRope,
    pub audio: SplitRope,
    pub video_cross: SplitRope,
    audio_cross: Option<SplitRope>,
}

impl AvRope {
    pub fn audio_cross(&self) -> &SplitRope {
        self.audio_cross.as_ref().unwrap_or(&self.audio)
    }
}

impl Checkpoint {
    pub fn rotary_tables(
        &self,
        video: Geometry,
        audio: AudioGeometry,
        fps: usize,
    ) -> Result<AvRope> {
        let c = &self.rotary;
        ensure!(
            c.rope_type == "split" && c.frequencies_precision == "float64",
            "the native LTX rotary path requires the checkpoint's split float64 recipe"
        );
        let [t, h, w] = video.latent;
        let a = audio.shape[1];
        ensure!(
            fps > 0 && t > 0 && h > 0 && w > 0 && a > 0,
            "empty LTX rotary positions"
        );
        let plane = h.checked_mul(w).context("LTX rotary plane overflow")?;
        ensure!(
            t.checked_mul(plane) == Some(video.video_tokens),
            "inconsistent LTX video grid"
        );
        let video_coords = |axis, index| {
            let row = index * [plane, w, 1][axis];
            video
                .token_bounds(row, fps, self.causal_video_positions)
                .expect("checked LTX geometry")[axis]
        };
        let audio_coords = |_, index| self.audio_layout.token_bounds(index)[0];
        let theta = c.positional_embedding_theta;
        let mid = c.use_middle_indices_grid;
        let cross_limit =
            [c.positional_embedding_max_pos[0].max(c.audio_positional_embedding_max_pos[0])];
        let n = c.audio_cross_attention_dim;
        ensure!(
            n.is_multiple_of(self.audio.heads),
            "invalid LTX cross attention width"
        );
        let cross = Stream {
            width: n,
            head_dim: n / self.audio.heads,
            ..self.audio
        };
        Ok(AvRope {
            video: SplitRope::build(
                [t, h, w],
                self.video,
                theta,
                c.positional_embedding_max_pos,
                mid,
                video_coords,
            )?,
            audio: SplitRope::build(
                [a, 1, 1],
                self.audio,
                theta,
                c.audio_positional_embedding_max_pos,
                mid,
                audio_coords,
            )?,
            video_cross: SplitRope::build(
                [t, h, w],
                cross,
                theta,
                cross_limit,
                true,
                video_coords,
            )?,
            audio_cross: if mid
                && n == self.audio.width
                && cross_limit == c.audio_positional_embedding_max_pos
            {
                None
            } else {
                Some(SplitRope::build(
                    [a, 1, 1],
                    cross,
                    theta,
                    cross_limit,
                    true,
                    audio_coords,
                )?)
            },
        })
    }
}
