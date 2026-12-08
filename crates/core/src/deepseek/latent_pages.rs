use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{fs::File, path::Path};

/// DeepSeek V4.1 page payload: seven FP8 groups followed by 64 BF16
/// rotary columns, with a separate byte scale plane at the end of the page.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Fp8MlaPages {
    pages: usize,
    rows: usize,
    stride: usize,
}

impl Fp8MlaPages {
    pub const HEAD: usize = 512;
    pub const ROTARY: usize = 64;
    pub const VALUES: usize = 576;
    pub const SCALES: usize = 8;

    pub fn new(pages: usize, rows_per_page: usize) -> Result<Self> {
        ensure!(
            pages > 0
                && rows_per_page > 0
                && pages
                    .checked_mul(rows_per_page)
                    .is_some_and(|n| n <= i32::MAX as usize),
            "invalid DeepSeek MLA page geometry"
        );
        let bytes = rows_per_page
            .checked_mul(Self::VALUES + Self::SCALES)
            .context("MLA page overflow")?;
        let stride = bytes
            .div_ceil(Self::VALUES)
            .checked_mul(Self::VALUES)
            .context("MLA alignment overflow")?;
        ensure!(
            stride.checked_mul(pages).is_some(),
            "MLA pool size overflow"
        );
        Ok(Self {
            pages,
            rows: rows_per_page,
            stride,
        })
    }

    pub fn rows_per_page(self) -> usize {
        self.rows
    }
    pub fn page_bytes(self) -> usize {
        self.stride
    }
    pub fn bytes(self) -> usize {
        self.pages * self.stride
    }
    pub fn slots(self) -> usize {
        self.pages * self.rows
    }

    pub fn offsets(self, slot: usize) -> Option<(usize, usize)> {
        if slot >= self.slots() {
            return None;
        }
        let page = self.stride * (slot / self.rows);
        let local = slot % self.rows;
        Some((
            page + local * Self::VALUES,
            page + self.rows * Self::VALUES + local * Self::SCALES,
        ))
    }
}

#[derive(Deserialize)]
struct Model {
    model_type: String,
    text_config: Config,
}

#[derive(Deserialize)]
struct Config {
    qk_rope_head_dim: usize,
    max_position_embeddings: usize,
    rope_theta: f32,
    compress_rope_theta: f32,
    rope_scaling: Yarn,
}

#[derive(Deserialize)]
struct Yarn {
    rope_type: String,
    factor: f32,
    beta_fast: f64,
    beta_slow: f64,
    original_max_position_embeddings: usize,
}

#[derive(Debug, Serialize)]
pub struct Rotary {
    context: usize,
    ordinary: [f32; 32],
    compressed: [f32; 32],
}

impl Rotary {
    pub fn open(root: &Path) -> Result<Self> {
        let m: Model = serde_json::from_reader(File::open(root.join("config.json"))?)?;
        let c = m.text_config;
        let y = c.rope_scaling;
        let dim = c.qk_rope_head_dim;
        ensure!(
            m.model_type == "deepseek_v41"
                && dim == Fp8MlaPages::ROTARY
                && (1..=u32::MAX as usize).contains(&c.max_position_embeddings)
                && [c.rope_theta, c.compress_rope_theta]
                    .iter()
                    .all(|x| *x > 1. && x.is_finite())
                && y.rope_type == "yarn"
                && y.factor.is_finite()
                && y.factor >= 1.
                && y.beta_slow > 0.
                && y.beta_fast >= y.beta_slow
                && y.beta_fast.is_finite()
                && y.original_max_position_embeddings > 0
                && y.original_max_position_embeddings as f64 * y.factor as f64
                    >= c.max_position_embeddings as f64,
            "unsupported DeepSeek V4.1 rotary parameters"
        );
        let dim = dim as f32;
        let plain = |i, theta: f32| theta.powf((2 * i) as f32 / dim).recip();
        let base = c.compress_rope_theta;
        let cutoff = |turns: f64| {
            dim as f64
                * (y.original_max_position_embeddings as f64 / (turns * std::f64::consts::TAU)).ln()
                / (2. * f64::from(base).ln())
        };
        let lo = cutoff(y.beta_fast).floor().max(0.) as f32;
        let hi = cutoff(y.beta_slow).ceil().min(f64::from(dim) - 1.) as f32;
        let width = if hi == lo { 0.001 } else { hi - lo };
        ensure!(width > 0., "invalid DeepSeek YaRN interval");
        let ordinary = std::array::from_fn(|i| plain(i, c.rope_theta));
        let compressed = std::array::from_fn(|i| {
            let position_frequency = base.powf((2 * i) as f32 / dim);
            let native = position_frequency.recip();
            let scaled = (y.factor * position_frequency).recip();
            let extrapolate = 1. - ((i as f32 - lo) / width).clamp(0., 1.);
            scaled * (1. - extrapolate) + native * extrapolate
        });
        Ok(Self {
            context: c.max_position_embeddings,
            ordinary,
            compressed,
        })
    }

    pub fn context(&self) -> usize {
        self.context
    }

    pub fn inv_freq(&self, compressed: bool) -> &[f32; 32] {
        if compressed {
            &self.compressed
        } else {
            &self.ordinary
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scales_live_after_all_values_in_each_aligned_page() -> Result<()> {
        let pages = Fp8MlaPages::new(3, 128)?;
        assert_eq!(pages.page_bytes(), 74880);
        assert_eq!(pages.offsets(0), Some((0, 73728)));
        assert_eq!(pages.offsets(127), Some((73152, 74744)));
        assert_eq!(pages.offsets(128), Some((74880, 148608)));
        assert_eq!(pages.offsets(384), None);
        assert!(Fp8MlaPages::new(usize::MAX, 128).is_err());
        Ok(())
    }
}
