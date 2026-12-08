use anyhow::{Context, Result, ensure};
use std::ops::Range;

const TOKENS_PER_VISION_SLOT: usize = 4;
const MAX_FRAME: usize = 8191;
const MAX_GRID: usize = 2048;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LatentShape {
    height: usize,
    width: usize,
}

impl LatentShape {
    pub fn new(height: usize, width: usize) -> Result<Self> {
        ensure!(
            [height, width]
                .into_iter()
                .all(|d| (2..=MAX_GRID).contains(&d) && d.is_multiple_of(2)),
            "Qwen Image latent sizes must fit the even spatial rotary grid"
        );
        Ok(Self { height, width })
    }

    pub fn from_pixels(height: usize, width: usize, vae_scale: usize) -> Result<Self> {
        let grid = vae_scale.checked_mul(2).context("VAE scale overflow")?;
        ensure!(grid > 0, "invalid VAE scale");
        Self::new(2 * (height / grid), 2 * (width / grid))
    }

    pub fn tokens(self) -> usize {
        self.height * self.width
    }

    pub fn dimensions(self) -> [usize; 2] {
        [self.height, self.width]
    }

    /// Transpose one sample from VAE CHW to denoiser token-major order.
    pub fn pack<T: Copy>(self, x: &[T], channels: usize) -> Result<Vec<T>> {
        self.transpose(x, channels, true)
    }

    pub fn unpack<T: Copy>(self, x: &[T], channels: usize) -> Result<Vec<T>> {
        self.transpose(x, channels, false)
    }

    fn transpose<T: Copy>(self, x: &[T], channels: usize, pack: bool) -> Result<Vec<T>> {
        let pixels = self.tokens();
        ensure!(
            channels > 0 && pixels.checked_mul(channels) == Some(x.len()),
            "invalid Qwen Image latent span"
        );
        let (rows, columns) = if pack {
            (channels, pixels)
        } else {
            (pixels, channels)
        };
        let mut out = Vec::new();
        out.try_reserve_exact(x.len())?;
        for column in 0..columns {
            for row in 0..rows {
                out.push(x[row * columns + column]);
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JointSource {
    Text { encoder_row: usize, valid_key: bool },
    Latent { packed_row: usize, image: usize },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct JointToken {
    pub source: JointSource,
    pub position: [i32; 3],
    /// Key range starts at zero; text padding is excluded separately.
    pub key_end: usize,
}

impl JointToken {
    pub fn valid_key(self) -> bool {
        match self.source {
            JointSource::Text { valid_key, .. } => valid_key,
            JointSource::Latent { .. } => true,
        }
    }
}

/// Linear-size metadata for one denoiser sequence. The target image is last,
/// so the step-independent text and reference states occupy one cache span.
pub struct JointLayout {
    tokens: Vec<JointToken>,
    target: Range<usize>,
    image_tokens: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AttentionSpan {
    /// Query rows and the end of their shared key prefix, in compact order.
    pub rows: Range<usize>,
    pub causal: bool,
}

/// Pad tokens never act as keys, so their hidden states need not be computed.
/// Preserve original source rows and rotary positions for the remaining tokens.
pub struct AttentionLayout {
    rows: Vec<usize>,
    spans: Vec<AttentionSpan>,
    prefix: usize,
}

impl AttentionLayout {
    pub fn rows(&self) -> &[usize] {
        &self.rows
    }

    pub fn spans(&self) -> &[AttentionSpan] {
        &self.spans
    }

    pub fn target(&self) -> Range<usize> {
        self.prefix..self.rows.len()
    }
}

impl JointLayout {
    pub fn new(
        vision_slots: &[bool],
        valid_keys: Option<&[bool]>,
        references: &[LatentShape],
        target: LatentShape,
    ) -> Result<Self> {
        ensure!(
            valid_keys.is_none_or(|mask| mask.len() == vision_slots.len()),
            "Qwen Image encoder masks differ in length"
        );
        let reference_tokens = references.iter().try_fold(0usize, |n, grid| {
            n.checked_add(grid.tokens())
                .context("too many reference tokens")
        })?;
        let slots = reference_tokens / TOKENS_PER_VISION_SLOT;
        ensure!(
            slots == vision_slots.iter().filter(|&&image| image).count(),
            "Qwen Image reference shapes do not match the vision slots"
        );
        let image_tokens = reference_tokens
            .checked_add(target.tokens())
            .context("too many image tokens")?;
        let total = (vision_slots.len() - slots)
            .checked_add(image_tokens)
            .context("Qwen Image sequence overflow")?;
        let mut tokens = Vec::new();
        tokens.try_reserve_exact(total)?;
        let mut cursor = 0;
        let mut frame = 0;
        let mut packed_row = 0;
        for (image, shape) in references.iter().copied().enumerate() {
            while cursor < vision_slots.len() && !vision_slots[cursor] {
                Self::text(&mut tokens, valid_keys, cursor, &mut frame)?;
                cursor += 1;
            }
            let end = cursor + shape.tokens() / TOKENS_PER_VISION_SLOT;
            ensure!(
                vision_slots
                    .get(cursor..end)
                    .is_some_and(|v| v.iter().all(|&s| s)),
                "Qwen Image reference slots must be contiguous"
            );
            Self::image(&mut tokens, shape, image, &mut packed_row, &mut frame)?;
            cursor = end;
        }
        while cursor < vision_slots.len() {
            ensure!(!vision_slots[cursor], "unexpected Qwen Image vision slot");
            Self::text(&mut tokens, valid_keys, cursor, &mut frame)?;
            cursor += 1;
        }
        let target_start = tokens.len();
        Self::image(
            &mut tokens,
            target,
            references.len(),
            &mut packed_row,
            &mut frame,
        )?;
        debug_assert_eq!(tokens.len(), total);
        Ok(Self {
            tokens,
            target: target_start..total,
            image_tokens,
        })
    }

    fn text(
        tokens: &mut Vec<JointToken>,
        valid_keys: Option<&[bool]>,
        encoder_row: usize,
        frame: &mut usize,
    ) -> Result<()> {
        ensure!(*frame <= MAX_FRAME, "Qwen Image rotary position overflow");
        tokens.push(JointToken {
            source: JointSource::Text {
                encoder_row,
                valid_key: valid_keys.is_none_or(|m| m[encoder_row]),
            },
            position: [*frame as i32; 3],
            key_end: tokens.len() + 1,
        });
        *frame += 1;
        Ok(())
    }

    fn image(
        tokens: &mut Vec<JointToken>,
        shape: LatentShape,
        image: usize,
        packed_row: &mut usize,
        frame: &mut usize,
    ) -> Result<()> {
        ensure!(*frame <= MAX_FRAME, "Qwen Image rotary position overflow");
        let [h, w] = shape.dimensions();
        let key_end = tokens.len() + shape.tokens();
        for row in 0..h {
            for col in 0..w {
                tokens.push(JointToken {
                    source: JointSource::Latent {
                        packed_row: *packed_row,
                        image,
                    },
                    position: [
                        *frame as i32,
                        row as i32 - (h / 2) as i32,
                        col as i32 - (w / 2) as i32,
                    ],
                    key_end,
                });
                *packed_row += 1;
            }
        }
        *frame += h.max(w);
        Ok(())
    }

    pub fn tokens(&self) -> &[JointToken] {
        &self.tokens
    }

    pub fn target(&self) -> Range<usize> {
        self.target.clone()
    }

    pub fn image_tokens(&self) -> usize {
        self.image_tokens
    }

    /// One causal span per text run and one unrestricted span per image.
    /// Each span attends to the keys through its own end.
    pub fn attention_layout(&self) -> AttentionLayout {
        let mut rows = Vec::new();
        let mut spans: Vec<AttentionSpan> = Vec::new();
        let mut group = None;
        for (index, token) in self.tokens.iter().enumerate() {
            if !token.valid_key() {
                continue;
            }
            let next = match token.source {
                JointSource::Text { .. } => None,
                JointSource::Latent { image, .. } => Some(image),
            };
            let start = rows.len();
            rows.push(index);
            if let Some(span) = spans.last_mut().filter(|_| next == group) {
                span.rows.end += 1;
            } else {
                group = next;
                spans.push(AttentionSpan {
                    rows: start..start + 1,
                    causal: group.is_none(),
                });
            }
        }
        let prefix = rows.partition_point(|&i| i < self.target.start);
        AttentionLayout {
            rows,
            spans,
            prefix,
        }
    }

    /// Interleaved cosine and sine values for each pair in a Q/K head.
    pub fn rotary(&self, axes: [usize; 3]) -> Result<Vec<[f32; 2]>> {
        ensure!(
            axes.into_iter()
                .all(|a| (2..=16384).contains(&a) && a.is_multiple_of(2)),
            "invalid Qwen Image rotary dimensions"
        );
        let pairs = axes.iter().sum::<usize>() / 2;
        let frequencies = axes.map(|d| {
            (0..d)
                .step_by(2)
                .map(|i| 10000_f32.powf(i as f32 / d as f32).recip())
                .collect::<Vec<_>>()
        });
        let mut out = Vec::new();
        out.try_reserve_exact(
            self.tokens
                .len()
                .checked_mul(pairs)
                .context("rotary size overflow")?,
        )?;
        for token in &self.tokens {
            for (index, inv) in token.position.iter().zip(&frequencies) {
                for &f in inv {
                    let (sin, cos) = (*index as f32 * f).sin_cos();
                    out.push([cos, sin]);
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_spans_preserve_joint_visibility_without_padded_rows() -> Result<()> {
        let grid = LatentShape::new(2, 2)?;
        let layout = JointLayout::new(
            &[false, true, true, false, false],
            Some(&[true, false, false, false, true]),
            &[grid, grid],
            grid,
        )?;
        let compact = layout.attention_layout();
        assert_eq!(compact.target().len(), grid.tokens());
        assert_eq!(compact.spans().len(), 5);
        for span in compact.spans() {
            for q in span.rows.clone() {
                let cap = if span.causal { q + 1 } else { span.rows.end };
                for (k, &original) in compact.rows().iter().enumerate() {
                    let query = layout.tokens()[compact.rows()[q]];
                    assert_eq!(k < cap, original < query.key_end);
                }
            }
        }
        assert!(
            JointLayout::new(&[true, false, true], None, &[LatentShape::new(2, 4)?], grid).is_err()
        );
        assert!(LatentShape::from_pixels(31, 1024, 16).is_err());
        Ok(())
    }
}
