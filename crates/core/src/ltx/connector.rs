use super::{Checkpoint, SplitRope, Stream};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::ops::Range;

#[derive(Deserialize)]
#[serde(default)]
pub(super) struct ConnectorConfig {
    connector_num_attention_heads: usize,
    connector_attention_head_dim: usize,
    audio_connector_num_attention_heads: Option<usize>,
    audio_connector_attention_head_dim: Option<usize>,
    connector_num_layers: usize,
    connector_num_learnable_registers: usize,
    connector_positional_embedding_max_pos: [f32; 1],
    connector_apply_gated_attention: bool,
    caption_proj_before_connector: bool,
    caption_projection_first_linear: bool,
}

impl Default for ConnectorConfig {
    fn default() -> Self {
        Self {
            connector_num_attention_heads: 30,
            connector_attention_head_dim: 128,
            audio_connector_num_attention_heads: None,
            audio_connector_attention_head_dim: None,
            connector_num_layers: 2,
            connector_num_learnable_registers: 128,
            connector_positional_embedding_max_pos: [4096.],
            connector_apply_gated_attention: false,
            caption_proj_before_connector: false,
            caption_projection_first_linear: true,
        }
    }
}

#[derive(Clone, Copy, Serialize)]
pub struct TextConnectorLayout {
    pub heads: usize,
    pub head_dim: usize,
    pub width: usize,
    pub layers: usize,
    pub registers: usize,
    pub gated: bool,
    max_position: [f32; 1],
}

impl TextConnectorLayout {
    /// The checkpoint repeats learned registers and retains their output rows.
    pub fn rows(self, text_rows: usize) -> Result<usize> {
        ensure!(text_rows > 0, "empty LTX connector input");
        if self.registers == 0 {
            return Ok(text_rows);
        }
        text_rows
            .max(1024)
            .div_ceil(self.registers)
            .checked_mul(self.registers)
            .context("LTX connector row count overflow")
    }

    /// Destination row and source register span for each appended chunk.
    pub fn register_chunks(
        self,
        text_rows: usize,
    ) -> Result<impl Iterator<Item = (usize, Range<usize>)>> {
        let end = self.rows(text_rows)?;
        let mut row = text_rows;
        Ok(std::iter::from_fn(move || {
            if row >= end {
                return None;
            }
            let from = row % self.registers;
            let count = (self.registers - from).min(end - row);
            let chunk = (row, from..from + count);
            row += count;
            Some(chunk)
        }))
    }

    pub fn rotary(self, rows: usize) -> Result<SplitRope> {
        SplitRope::build(
            [rows, 1, 1],
            Stream {
                heads: self.heads,
                head_dim: self.head_dim,
                width: self.width,
                latent_features: self.width,
            },
            10_000.,
            self.max_position,
            false,
            |_, row| [row as f32; 2],
        )
    }
}

impl Checkpoint {
    /// Video then audio, for checkpoints that project captions in the text encoder.
    pub fn text_connectors(&self) -> Result<[TextConnectorLayout; 2]> {
        let c = &self.connector_config;
        ensure!(
            self.rotary.split()
                && c.caption_proj_before_connector
                && !c.caption_projection_first_linear,
            "unsupported LTX text connector caption or rotary layout"
        );
        let (heads, dim) = (
            c.connector_num_attention_heads,
            c.connector_attention_head_dim,
        );
        let make = |heads: usize, dim: usize, width: usize| -> Result<_> {
            ensure!(
                heads > 0
                    && dim.is_multiple_of(2)
                    && heads.checked_mul(dim) == Some(width)
                    && width > 0,
                "LTX connector width does not match its text projection"
            );
            Ok(TextConnectorLayout {
                heads,
                head_dim: dim,
                width,
                layers: c.connector_num_layers,
                registers: c.connector_num_learnable_registers,
                gated: c.connector_apply_gated_attention,
                max_position: c.connector_positional_embedding_max_pos,
            })
        };
        Ok([
            make(heads, dim, self.video_text_width)?,
            make(
                c.audio_connector_num_attention_heads.unwrap_or(heads),
                c.audio_connector_attention_head_dim.unwrap_or(dim),
                self.audio_text_width,
            )?,
        ])
    }
}
