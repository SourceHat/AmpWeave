//! Wan 2.2 A14B diffusion experts and sampling geometry.
use crate::model::{Dtype, WeightArchive};
use anyhow::{Context, Result, ensure};
use half::{bf16, f16};
use serde::Serialize;
use std::path::Path;

mod umt5;
mod vae;
pub use umt5::{PromptRows, Umt5Xxl, relative_bucket};
pub use vae::VaeCheckpoint;

const HIDDEN: usize = 5120;
const HEADS: usize = 40;
const LAYERS: usize = 40;
const FFN: usize = 13_824;
const TEXT: usize = 4096;
const TIME: usize = 256;
const OUTPUT: usize = 16;
const PATCH: [usize; 3] = [1, 2, 2];
const TRAIN_STEPS: usize = 1000;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Task {
    TextToVideo,
    ImageToVideo,
}

/// The activation and tensor core precision used by a Wan expert.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Compute {
    Fp16,
    Bf16,
}

impl Compute {
    pub fn is_bf16(self) -> bool {
        self == Self::Bf16
    }
}

impl Task {
    pub fn input_channels(self) -> usize {
        match self {
            Self::TextToVideo => OUTPUT,
            // Noisy latent, four mask phases and the reference latent.
            Self::ImageToVideo => OUTPUT + 4 + OUTPUT,
        }
    }
}

#[derive(Serialize)]
pub struct ExpertLayout {
    pub task: Task,
    pub layers: usize,
    pub heads: usize,
    pub head_width: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub text_width: usize,
    pub time_width: usize,
    pub patch: [usize; 3],
    pub input_channels: usize,
    pub output_channels: usize,
    pub tensor_count: usize,
    pub weight_bytes: u64,
    pub projection_dtype: Dtype,
    pub patch_dtype: Dtype,
    pub compute: Compute,
}

pub struct Expert {
    pub layout: ExpertLayout,
    pub weights: WeightArchive,
}

impl Expert {
    /// Open an original or unscaled E4M3 expert without mapping its payload.
    pub fn open(path: &Path, task: Task) -> Result<Self> {
        let mut weights = open_shard(path)?;
        const PREFIX: &str = "model.diffusion_model.";
        if weights.tensors.keys().any(|k| k.starts_with(PREFIX)) {
            for (key, tensor) in std::mem::take(&mut weights.tensors) {
                let key = key.strip_prefix(PREFIX).unwrap_or(&key).to_owned();
                ensure!(
                    weights.tensors.insert(key, tensor).is_none(),
                    "duplicate Wan tensor name"
                );
            }
        }
        let input_channels = task.input_channels();
        let projection_dtype = weights.tensor("blocks.0.self_attn.q.weight")?.dtype;
        let compute = match projection_dtype {
            Dtype::F16 | Dtype::F8E4M3 => Compute::Fp16,
            _ => anyhow::bail!("unsupported Wan expert projection dtype"),
        };
        let patch_dtype = weights.tensor("patch_embedding.weight")?.dtype;
        ensure!(
            matches!(patch_dtype, Dtype::F16 | Dtype::Bf16 | Dtype::F32),
            "unsupported Wan patch dtype"
        );
        let check = |name: &str, shape: &[usize]| weights.require(name, projection_dtype, shape);
        let linear = |name: &str, output, input| -> Result<()> {
            check(&format!("{name}.weight"), &[output, input])?;
            check(&format!("{name}.bias"), &[output])
        };
        weights.require(
            "patch_embedding.weight",
            patch_dtype,
            &[HIDDEN, input_channels, PATCH[0], PATCH[1], PATCH[2]],
        )?;
        weights.require("patch_embedding.bias", patch_dtype, &[HIDDEN])?;
        linear("text_embedding.0", HIDDEN, TEXT)?;
        linear("text_embedding.2", HIDDEN, HIDDEN)?;
        linear("time_embedding.0", HIDDEN, TIME)?;
        linear("time_embedding.2", HIDDEN, HIDDEN)?;
        linear("time_projection.1", 6 * HIDDEN, HIDDEN)?;
        linear(
            "head.head",
            OUTPUT * PATCH.iter().product::<usize>(),
            HIDDEN,
        )?;
        check("head.modulation", &[1, 2, HIDDEN])?;
        for i in 0..LAYERS {
            let root = format!("blocks.{i}");
            check(&format!("{root}.modulation"), &[1, 6, HIDDEN])?;
            check(&format!("{root}.norm3.weight"), &[HIDDEN])?;
            check(&format!("{root}.norm3.bias"), &[HIDDEN])?;
            for attention in ["self_attn", "cross_attn"] {
                for axis in ["q", "k", "v", "o"] {
                    linear(&format!("{root}.{attention}.{axis}"), HIDDEN, HIDDEN)?;
                }
                for axis in ["q", "k"] {
                    check(&format!("{root}.{attention}.norm_{axis}.weight"), &[HIDDEN])?;
                }
            }
            linear(&format!("{root}.ffn.0"), FFN, HIDDEN)?;
            linear(&format!("{root}.ffn.2"), HIDDEN, FFN)?;
        }
        let tensor_count = weights.tensors.len();
        ensure!(
            tensor_count == 15 + LAYERS * 27,
            "unexpected Wan expert tensors"
        );
        let weight_bytes = weights.tensors.values().map(|w| w.byte_len()).sum();
        Ok(Self {
            layout: ExpertLayout {
                task,
                layers: LAYERS,
                heads: HEADS,
                head_width: HIDDEN / HEADS,
                hidden: HIDDEN,
                intermediate: FFN,
                text_width: TEXT,
                time_width: TIME,
                patch: PATCH,
                input_channels,
                output_channels: OUTPUT,
                tensor_count,
                weight_bytes,
                projection_dtype,
                patch_dtype,
                compute,
            },
            weights,
        })
    }

    /// Patch, bias and normalization values may have different storage types.
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let data = self.weights.read(name)?;
        let dtype = self.weights.tensor(name)?.dtype;
        Ok(match dtype {
            Dtype::F32 => data
                .chunks_exact(4)
                .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                .collect(),
            Dtype::F16 | Dtype::Bf16 => data
                .chunks_exact(2)
                .map(|x| {
                    let bits = u16::from_le_bytes([x[0], x[1]]);
                    if dtype == Dtype::F16 {
                        f16::from_bits(bits).to_f32()
                    } else {
                        bf16::from_bits(bits).to_f32()
                    }
                })
                .collect(),
            Dtype::F8E4M3 => data.into_iter().map(crate::ampweave::e4m3).collect(),
            _ => anyhow::bail!("unsupported Wan tensor type: {name}"),
        })
    }
}

fn open_shard(path: &Path) -> Result<WeightArchive> {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .context("invalid Wan artifact filename")?;
    let dir = path
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    WeightArchive::open_shard(dir, name).with_context(|| format!("open Wan archive {name}"))
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Geometry {
    /// Dimensions in time, height, width order, excluding channels.
    pub latent: [usize; 3],
    pub grid: [usize; 3],
    pub rows: usize,
}

impl Geometry {
    pub fn new(width: usize, height: usize, frames: usize) -> Result<Self> {
        ensure!(
            width > 0
                && width.is_multiple_of(16)
                && height > 0
                && height.is_multiple_of(16)
                && frames % 4 == 1,
            "Wan expects positive dimensions divisible by 16 and 4n+1 frames"
        );
        let latent = [frames / 4 + 1, height / 8, width / 8];
        let grid = [latent[0], latent[1] / PATCH[1], latent[2] / PATCH[2]];
        let rows = grid[0]
            .checked_mul(grid[1])
            .and_then(|n| n.checked_mul(grid[2]))
            .context("Wan patch grid overflow")?;
        Ok(Self { latent, grid, rows })
    }
}

#[derive(Serialize)]
pub struct Schedule {
    pub sigmas: Vec<f32>,
    /// The first step using the low-noise expert. The latent is carried across it.
    pub low_noise_start: usize,
}

impl Schedule {
    pub fn simple(steps: usize, shift: f32, split_sigma: f64) -> Result<Self> {
        ensure!(
            (2..=TRAIN_STEPS).contains(&steps)
                && shift.is_finite()
                && shift > 0.
                && (0.0..1.0).contains(&split_sigma)
                && split_sigma > 0.,
            "invalid Wan flow schedule"
        );
        let stride = TRAIN_STEPS as f64 / steps as f64;
        let n = TRAIN_STEPS as f32;
        let mut sigmas = (0..steps)
            .map(|i| {
                let tick = TRAIN_STEPS - (i as f64 * stride) as usize;
                let t = ((tick as f32 / n) * n) / n;
                shift * t / (1. + (shift - 1.) * t)
            })
            .collect::<Vec<_>>();
        let low_noise_start = sigmas.partition_point(|&x| f64::from(x) >= split_sigma);
        ensure!(
            sigmas[0] == 1.
                && sigmas[steps - 1] > 0.
                && sigmas.windows(2).all(|pair| pair[0] > pair[1]),
            "Wan flow schedule must descend from one"
        );
        ensure!(
            low_noise_start > 0 && low_noise_start < steps,
            "Wan expert switch falls outside the schedule"
        );
        sigmas.push(0.);
        Ok(Self {
            sigmas,
            low_noise_start,
        })
    }

    /// Each expert gets its Euler intervals; the two slices share the handoff sigma.
    pub fn stages(&self) -> Result<[&[f32]; 2]> {
        let n = self.sigmas.len();
        let cut = self.low_noise_start;
        ensure!(
            n >= 3
                && cut > 0
                && cut < n - 1
                && self.sigmas[0] == 1.
                && self.sigmas[n - 1] == 0.
                && self.sigmas.windows(2).all(|pair| pair[0] > pair[1]),
            "invalid Wan expert sampling schedule"
        );
        Ok([&self.sigmas[..=cut], &self.sigmas[cut..]])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn five_second_canvas_uses_wan_vae_and_patch_geometry() {
        let video = Geometry::new(1280, 720, 81).unwrap();
        assert_eq!(video.latent, [21, 90, 160]);
        assert_eq!(video.grid, [21, 45, 80]);
        assert_eq!(video.rows, 75_600);
        assert!(Geometry::new(1280, 720, 80).is_err());
        assert!(Geometry::new(1272, 720, 81).is_err());
    }

    #[test]
    fn schedule_hands_the_same_latent_to_the_low_noise_expert() {
        for (shift, split, boundary, bits) in [
            (12., 0.875, 26, [0x3f60c7ce, 0x3f5db0d3]),
            (5., 0.9, 15, [0x3f671c72, 0x3f649249]),
        ] {
            let s = Schedule::simple(40, shift, split).unwrap();
            assert_eq!(s.sigmas.len(), 41);
            assert_eq!(s.sigmas[0], 1.);
            assert_eq!(s.sigmas[40], 0.);
            assert_eq!(s.low_noise_start, boundary);
            assert_eq!(s.sigmas[boundary - 1].to_bits(), bits[0]);
            assert_eq!(s.sigmas[boundary].to_bits(), bits[1]);
            assert!(f64::from(s.sigmas[boundary - 1]) >= split);
            assert!(f64::from(s.sigmas[boundary]) < split);
            assert!(s.sigmas.windows(2).all(|pair| pair[0] > pair[1]));
            let [high, low] = s.stages().unwrap();
            assert_eq!(high.len() - 1, boundary);
            assert_eq!(low.len() - 1, 40 - boundary);
            assert_eq!(high.last(), low.first());
        }
    }

    #[test]
    fn remix_experts_switch_after_ten_euler_steps() {
        for (shift, split) in [(5., 0.56), (8., 0.67)] {
            let schedule = Schedule::simple(12, shift, split).unwrap();
            let [high, low] = schedule.stages().unwrap();
            assert_eq!((high.len(), low.len()), (11, 3));
            assert_eq!(high.last(), low.first());
        }
    }
}
