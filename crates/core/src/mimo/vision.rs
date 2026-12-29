//! Header-only geometry for the original MiMo-ViT tensor pack.
use super::{Checkpoint, floating};
use crate::qwen_hybrid::vision::Processor;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, fs::File, path::Path};

#[derive(Clone, Deserialize, Serialize)]
pub struct Config {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default = "head_width")]
    pub qk_channels: usize,
    pub out_hidden_size: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub in_chans: usize,
    pub use_sink: bool,
    pub visual_token_window_size: usize,
    pub vit_window_attn_types: Vec<i8>,
    pub fullatt_block_indexes: Vec<usize>,
    #[serde(default = "epsilon")]
    pub rms_norm_eps: f32,
    hidden_act: String,
}

const fn head_width() -> usize {
    64
}
const fn epsilon() -> f32 {
    1e-6
}

impl Config {
    pub fn patch_values(&self) -> usize {
        self.in_chans * self.temporal_patch_size * self.patch_size.pow(2)
    }

    fn validate(&self, hidden: usize) -> Result<()> {
        let global = self
            .vit_window_attn_types
            .iter()
            .enumerate()
            .filter_map(|(i, &order)| (order == -1).then_some(i));
        ensure!(
            (1..=64).contains(&self.depth)
                && self.vit_window_attn_types.len() == self.depth
                && self
                    .vit_window_attn_types
                    .iter()
                    .all(|v| (-1..=1).contains(v))
                && global.eq(self.fullatt_block_indexes.iter().copied())
                && (128..=8192).contains(&self.hidden_size)
                && (128..=32768).contains(&self.intermediate_size)
                && (1..=64).contains(&self.num_heads)
                && self.num_key_value_heads != 0
                && self.num_heads.is_multiple_of(self.num_key_value_heads)
                && self.qk_channels == 64
                && self.out_hidden_size == hidden
                && (1..=32).contains(&self.patch_size)
                && self.temporal_patch_size == 2
                && self.spatial_merge_size == 2
                && self.in_chans == 3
                && (1..=4096).contains(&self.visual_token_window_size)
                && self.rms_norm_eps.is_finite()
                && self.rms_norm_eps > 0.
                && self.hidden_act == "silu",
            "unsupported MiMo vision geometry"
        );
        Ok(())
    }

    pub fn merged_width(&self) -> usize {
        self.hidden_size * self.spatial_merge_size.pow(2)
    }

    pub fn query_width(&self) -> usize {
        self.num_heads * self.qk_channels
    }

    pub fn kv_width(&self) -> usize {
        self.num_key_value_heads * self.qk_channels
    }
}

#[derive(Deserialize)]
struct Metadata {
    vision_config: Config,
    vision_start_token_id: u32,
    image_token_id: u32,
    vision_end_token_id: u32,
}

#[derive(Serialize)]
pub struct Layout {
    #[serde(skip)]
    pub host_encoder: bool,
    pub config: Config,
    pub processor: Processor,
    pub image_ids: [u32; 3],
    pub weight_bytes: u64,
    pub tensor_count: usize,
}

/// Patch coordinates and gather orders at spatial-merge granularity.
pub struct Grid {
    pub row_positions: Vec<[i32; 2]>,
    pub to_columns: Vec<i32>,
    pub to_rows: Vec<i32>,
}

impl Grid {
    pub fn new(rows: usize, cols: usize, merge: usize) -> Result<Self> {
        let count = rows.checked_mul(cols).filter(|n| (1..=65_536).contains(n));
        ensure!(
            (1..=4).contains(&merge)
                && rows.is_multiple_of(merge)
                && cols.is_multiple_of(merge)
                && count.is_some(),
            "invalid MiMo patch grid"
        );
        let count = count.expect("validated patch count");
        let (h, w) = (rows / merge, cols / merge);
        let unit = merge * merge;
        let mut row_positions = Vec::with_capacity(count);
        let mut to_columns = vec![0; count];
        let mut to_rows = vec![0; count];
        for y in 0..h {
            for x in 0..w {
                let row = (y * w + x) * unit;
                let col = (x * h + y) * unit;
                for dy in 0..merge {
                    for dx in 0..merge {
                        let i = dy * merge + dx;
                        row_positions.push([(y * merge + dy) as i32, (x * merge + dx) as i32]);
                        to_columns[col + i] = (row + i) as i32;
                        to_rows[row + i] = (col + i) as i32;
                    }
                }
            }
        }
        Ok(Self {
            row_positions,
            to_columns,
            to_rows,
        })
    }
}

impl Layout {
    pub fn inspect(dir: &Path, checkpoint: &Checkpoint) -> Result<Self> {
        Self::inspect_weights(
            dir,
            &checkpoint.weights,
            checkpoint.layout.hidden_size,
            checkpoint.layout.vocab_size,
        )
    }

    /// Validate the tower independently from the text trunk.
    pub fn inspect_weights(
        dir: &Path,
        w: &crate::model::WeightArchive,
        hidden: usize,
        vocab: usize,
    ) -> Result<Self> {
        let meta: Metadata = serde_json::from_reader(File::open(dir.join("config.json"))?)?;
        let cfg = meta.vision_config;
        cfg.validate(hidden)?;
        let image_ids = [
            meta.vision_start_token_id,
            meta.image_token_id,
            meta.vision_end_token_id,
        ];
        ensure!(
            image_ids.iter().all(|&id| (id as usize) < vocab)
                && image_ids.into_iter().collect::<BTreeSet<_>>().len() == image_ids.len(),
            "invalid MiMo image token IDs"
        );
        let processor = Processor::read_legacy(
            &dir.join("preprocessor_config.json"),
            [
                cfg.patch_size,
                cfg.temporal_patch_size,
                cfg.spatial_merge_size,
            ],
        )?;
        let h = cfg.hidden_size;
        let inner = cfg.intermediate_size;
        let merged = cfg.merged_width();
        let q = cfg.query_width();
        let qkv = q + 2 * cfg.kv_width();
        floating(
            w,
            "visual.patch_embed.proj.weight",
            &[
                h,
                cfg.in_chans,
                cfg.temporal_patch_size,
                cfg.patch_size,
                cfg.patch_size,
            ],
        )?;
        for (i, &axis) in cfg.vit_window_attn_types.iter().enumerate() {
            let base = format!("visual.blocks.{i}");
            for norm in ["norm1", "norm2"] {
                floating(w, &format!("{base}.{norm}.weight"), &[h])?;
            }
            for (name, input, output) in [
                ("attn.qkv", h, qkv),
                ("attn.proj", q, h),
                ("mlp.gate_proj", h, inner),
                ("mlp.up_proj", h, inner),
                ("mlp.down_proj", inner, h),
            ] {
                floating(w, &format!("{base}.{name}.weight"), &[output, input])?;
                floating(w, &format!("{base}.{name}.bias"), &[output])?;
            }
            if axis >= 0 && cfg.use_sink {
                floating(w, &format!("{base}.attn.sinks"), &[cfg.num_heads])?;
            }
        }
        floating(w, "visual.merger.ln_q.weight", &[h])?;
        floating(w, "visual.merger.mlp.0.weight", &[merged, merged])?;
        floating(
            w,
            "visual.merger.mlp.2.weight",
            &[cfg.out_hidden_size, merged],
        )?;
        let mut tensor_count = 0;
        let weight_bytes = w
            .tensors
            .range("visual.".to_owned()..)
            .take_while(|(name, _)| name.starts_with("visual."))
            .map(|(_, t)| {
                tensor_count += 1;
                t.byte_len()
            })
            .sum();
        Ok(Self {
            host_encoder: false,
            config: cfg,
            processor,
            image_ids,
            weight_bytes,
            tensor_count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectangular_image_reorders_whole_merge_groups_and_keeps_their_positions() -> Result<()> {
        let grid = Grid::new(4, 6, 2)?;
        let markers = (0..24).map(|i| i / 4).collect::<Vec<_>>();
        let col = grid
            .to_columns
            .iter()
            .map(|&i| markers[i as usize])
            .collect::<Vec<_>>();
        assert_eq!(
            col.chunks_exact(4).map(|x| x[0]).collect::<Vec<_>>(),
            [0, 3, 1, 4, 2, 5]
        );
        assert_eq!(
            grid.to_rows
                .iter()
                .map(|&i| col[i as usize])
                .collect::<Vec<_>>(),
            markers
        );
        let start = [0, 4, 8, 12, 16, 20];
        assert_eq!(
            start.map(|i| grid.row_positions[grid.to_columns[i] as usize]),
            [[0, 0], [2, 0], [0, 2], [2, 2], [0, 4], [2, 4]]
        );
        Ok(())
    }
}
