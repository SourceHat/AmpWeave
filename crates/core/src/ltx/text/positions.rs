use super::{Gemma4Text, TextLayerKind, TextPrompt};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Deserialize, Serialize)]
pub struct TextRope {
    full_attention: FullRope,
    sliding_attention: SlidingRope,
}

#[derive(Deserialize, Serialize)]
struct FullRope {
    rope_theta: f32,
    partial_rotary_factor: f64,
    rope_type: FullType,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum FullType {
    Proportional,
}

#[derive(Deserialize, Serialize)]
struct SlidingRope {
    rope_theta: f32,
    rope_type: SlidingType,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum SlidingType {
    Default,
}

/// Compact input for a distinct Gemma4 attention geometry.
pub struct TextPositions {
    /// Each query attends to [start, end). When prefix is nonzero, the
    /// reference's finite mask averages this interval and [0, prefix).
    pub keys: Vec<[u32; 3]>,
    /// [row, rotated pair, cos/sin], omitting identity pairs.
    pub rotations: Vec<[f32; 2]>,
    pub pairs: usize,
}

impl Gemma4Text {
    pub fn positions(&self, prompt: &TextPrompt, kind: TextLayerKind) -> Result<TextPositions> {
        let rows = prompt.ids.len();
        let end = prompt
            .first_position
            .checked_add(rows)
            .context("Gemma4 position range")?;
        let visible = prompt.visible_keys;
        ensure!(
            visible > 0 && visible <= rows && end <= self.max_position_embeddings,
            "invalid Gemma4 prompt span"
        );
        let (width, window, theta, fraction) = match kind {
            TextLayerKind::SlidingAttention => (
                self.head_dim,
                self.sliding_window,
                self.rope_parameters.sliding_attention.rope_theta,
                1.0,
            ),
            TextLayerKind::FullAttention => (
                self.global_head_dim,
                rows,
                self.rope_parameters.full_attention.rope_theta,
                self.rope_parameters.full_attention.partial_rotary_factor,
            ),
        };
        ensure!(
            width > 0
                && width.is_multiple_of(2)
                && window > 0
                && theta.is_finite()
                && theta > 0.0
                && (0.0..=1.0).contains(&fraction),
            "invalid Gemma4 rotary geometry"
        );
        let pairs = ((width / 2) as f64 * fraction) as usize;
        let inv = (0..pairs)
            .map(|pair| 1.0 / theta.powf((2 * pair) as f32 / width as f32))
            .collect::<Vec<_>>();
        let keys = (1..=u32::try_from(rows)?)
            .map(|end| {
                let start = end.saturating_sub(window.min(rows) as u32);
                let last = end.min(visible as u32);
                if start < last {
                    [start, last, 0]
                } else {
                    [start, end, visible as u32]
                }
            })
            .collect();
        let rotations = (prompt.first_position..end)
            .flat_map(|position| {
                inv.iter().map(move |&frequency| {
                    let (sin, cos) = (position as f32 * frequency).sin_cos();
                    [cos, sin]
                })
            })
            .collect();
        Ok(TextPositions {
            keys,
            rotations,
            pairs,
        })
    }
}
