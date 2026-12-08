//! Layout of the neighborhood-attention video decoder used by LTX Remix.
use crate::model::{Dtype, WeightArchive};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub struct DecodeGrid {
    pub axes: [usize; 3],
    pub channels: usize,
}

impl DecodeGrid {
    pub fn rows(self) -> Result<usize> {
        product(self.axes).context("invalid LTX video decoder grid")
    }

    pub fn words(self) -> Result<usize> {
        self.rows()?
            .checked_mul(self.channels)
            .context("LTX video decoder span overflow")
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct VideoStage {
    pub width: usize,
    pub blocks: usize,
    pub kernel: [usize; 3],
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct VideoUpsample {
    pub stride: [usize; 3],
    pub input: usize,
    pub output: usize,
}

impl VideoUpsample {
    pub fn projected(self) -> usize {
        self.output * self.stride.iter().product::<usize>()
    }

    pub fn grid(self, input: DecodeGrid, origin: bool) -> Result<DecodeGrid> {
        ensure!(
            input.channels == self.input,
            "wrong LTX upsample input width"
        );
        let mut axes = [0; 3];
        for (i, extent) in axes.iter_mut().enumerate() {
            *extent = input.axes[i]
                .checked_mul(self.stride[i])
                .context("LTX pixel shuffle extent")?;
        }
        if origin && self.stride[0] == 2 {
            axes[0] = axes[0].checked_sub(1).context("empty LTX upsample")?;
        }
        Ok(DecodeGrid {
            axes,
            channels: self.output,
        })
    }
}

#[derive(Serialize)]
pub struct VideoDecoderLayout {
    pub latent_channels: usize,
    pub pixel_channels: usize,
    pub patch: usize,
    pub head_dim: usize,
    pub stages: Vec<(VideoStage, VideoUpsample)>,
    pub diffusion: VideoStage,
    pub timestep_width: usize,
    pub timestep_scale: f32,
    pub trailing_frames: usize,
}

#[derive(Deserialize)]
struct Config {
    vae: Vae,
}

#[derive(Deserialize)]
struct Vae {
    #[serde(rename = "_class_name")]
    class: String,
    model_output_type: String,
    decoder: Decoder,
}

#[derive(Deserialize)]
struct Decoder {
    #[serde(rename = "_class_name")]
    class: String,
    in_channels: usize,
    out_channels: usize,
    patch_size: usize,
    head_dim: usize,
    stage_channels: Vec<usize>,
    stage_depths: Vec<usize>,
    stage_kernels: Vec<[usize; 3]>,
    upsamples: Vec<([usize; 3], usize)>,
    stage5_kernel: [usize; 3],
    default_num_inference_steps: usize,
    timestep_scale_multiplier: f32,
}

fn product(axes: [usize; 3]) -> Option<usize> {
    axes.into_iter()
        .try_fold(1usize, |n, d| n.checked_mul(d))
        .filter(|&n| n != 0)
}

impl VideoDecoderLayout {
    pub fn open(archive: &WeightArchive) -> Result<Self> {
        let file = archive
            .files
            .iter()
            .next()
            .context("empty LTX video VAE archive")?;
        let metadata = archive.shard_metadata(file)?;
        let Config { vae } = serde_json::from_str(
            metadata
                .get("config")
                .context("missing LTX video VAE config")?,
        )?;
        let d = vae.decoder;
        ensure!(
            vae.class == "CausalDiffusionVAE"
                && d.class == "NADiffusionDecoder"
                && vae.model_output_type == "x0"
                && d.default_num_inference_steps == 1,
            "expected the LTX single-step neighborhood video decoder"
        );
        let n = d.stage_channels.len();
        ensure!(
            n > 1
                && d.stage_depths.len() == n
                && d.stage_kernels.len() == n
                && d.upsamples.len() + 1 == n
                && d.head_dim % 8 == 0
                && d.head_dim > 0
                && d.in_channels > 0
                && d.out_channels > 0
                && d.patch_size > 0
                && d.timestep_scale_multiplier.is_finite(),
            "invalid LTX decoder configuration"
        );
        let stage = |i, kernel| -> Result<VideoStage> {
            let width: usize = d.stage_channels[i];
            let blocks = d.stage_depths[i];
            ensure!(
                width > 0
                    && width.is_multiple_of(d.head_dim)
                    && blocks > 0
                    && product(kernel).is_some(),
                "invalid LTX decoder stage geometry"
            );
            Ok(VideoStage {
                width,
                blocks,
                kernel,
            })
        };
        let mut stages = Vec::new();
        for (i, &(stride, reduction)) in d.upsamples.iter().enumerate() {
            let s = stage(i, d.stage_kernels[i])?;
            ensure!(
                stride.into_iter().all(|r| matches!(r, 1 | 2))
                    && reduction > 0
                    && s.width.is_multiple_of(reduction)
                    && s.width / reduction == d.stage_channels[i + 1],
                "invalid LTX upsample geometry"
            );
            stages.push((
                s,
                VideoUpsample {
                    input: s.width,
                    output: s.width / reduction,
                    stride,
                },
            ));
        }
        let diffusion = stage(n - 1, d.stage5_kernel)?;
        let t = archive.tensor("decoder.t_embedder.mlp.0.weight")?;
        let &[timestep_width, 256] = t.shape.as_slice() else {
            anyhow::bail!("unsupported LTX decoder timestep embedding");
        };
        let layout = Self {
            latent_channels: d.in_channels,
            pixel_channels: d.out_channels,
            patch: d.patch_size,
            head_dim: d.head_dim,
            diffusion,
            timestep_width,
            timestep_scale: d.timestep_scale_multiplier,
            trailing_frames: (stages[0].0.kernel[0] / 2) * 2,
            stages,
        };
        layout.check_weights(archive)?;
        Ok(layout)
    }

    pub fn latent_grid(&self, axes: [usize; 3], tail: bool) -> Result<DecodeGrid> {
        let mut axes = axes;
        product(axes).context("invalid LTX latent volume")?;
        if tail {
            axes[0] = axes[0]
                .checked_add(self.trailing_frames)
                .context("LTX trailing padding overflow")?;
        }
        Ok(DecodeGrid {
            axes,
            channels: self.latent_channels,
        })
    }

    pub fn context_grid(&self, latent: [usize; 3], origin: bool) -> Result<DecodeGrid> {
        let mut grid = self.latent_grid(latent, false)?;
        grid.channels = self.stages[0].0.width;
        for (_, up) in &self.stages {
            grid = up.grid(grid, origin)?;
        }
        Ok(grid)
    }

    pub fn pixel_grid(&self, latent: [usize; 3], origin: bool) -> Result<DecodeGrid> {
        self.pixels_from_context(self.context_grid(latent, origin)?)
    }

    pub fn pixels_from_context(&self, mut grid: DecodeGrid) -> Result<DecodeGrid> {
        ensure!(
            grid.channels == self.diffusion.width,
            "wrong LTX pixel context width"
        );
        grid.channels = self.pixel_channels;
        for d in &mut grid.axes[1..] {
            *d = d
                .checked_mul(self.patch)
                .context("LTX pixel grid overflow")?;
        }
        Ok(grid)
    }

    pub fn pixel_patch_width(&self) -> Result<usize> {
        product([self.pixel_channels, self.patch, self.patch]).context("LTX pixel patch size")
    }

    fn check_weights(&self, weights: &WeightArchive) -> Result<()> {
        let word = |key: &str, dims: &[usize]| weights.require(key, Dtype::Bf16, dims);
        let linear = |key: &str, input, out, bias| -> Result<()> {
            word(&format!("{key}.weight"), &[out, input])?;
            if bias {
                word(&format!("{key}.bias"), &[out])?;
            }
            Ok(())
        };
        let block = |root: &str, width: usize| -> Result<()> {
            linear(&format!("{root}.attn.qkv"), width, width * 3, true)?;
            linear(&format!("{root}.attn.proj"), width, width, true)?;
            for name in ["attn.q_norm", "attn.k_norm"] {
                word(&format!("{root}.{name}.weight"), &[self.head_dim])?;
            }
            for name in ["norm1", "norm2"] {
                word(&format!("{root}.{name}.weight"), &[width])?;
            }
            for name in ["up", "gate"] {
                linear(&format!("{root}.mlp.w_{name}"), width, width * 4, false)?;
            }
            linear(&format!("{root}.mlp.w_down"), width * 4, width, false)
        };
        for name in ["mean-of-means", "std-of-means"] {
            word(
                &format!("per_channel_statistics.{name}"),
                &[self.latent_channels],
            )?;
        }
        linear(
            "decoder.conv_in",
            self.latent_channels,
            self.stages[0].0.width,
            true,
        )?;
        for (i, &(stage, up)) in self.stages.iter().enumerate() {
            for b in 0..stage.blocks {
                block(&format!("decoder.det_stages.{i}.{b}"), stage.width)?;
            }
            linear(
                &format!("decoder.upsamples.{i}.proj"),
                up.input,
                up.projected(),
                true,
            )?;
        }
        let d = self.diffusion.width;
        for b in 0..self.diffusion.blocks {
            let root = format!("decoder.diff_blocks.{b}");
            block(&root, d)?;
            linear(&format!("{root}.context_proj"), d, d, true)?;
            word(&format!("{root}.scale_shift_table"), &[7, d])?;
        }
        let patch = self.pixel_patch_width()?;
        linear("decoder.conv_in_x_t", patch, d, true)?;
        linear("decoder.t_embedder.mlp.0", 256, self.timestep_width, true)?;
        linear(
            "decoder.t_embedder.mlp.2",
            self.timestep_width,
            self.timestep_width,
            true,
        )?;
        linear(
            "decoder.shared_adaln.proj",
            self.timestep_width,
            7 * d,
            true,
        )?;
        word("decoder.norm_out.weight", &[d])?;
        linear("decoder.conv_out", d, patch, true)
    }
}

pub struct VideoRotary {
    pub pairs: [usize; 3],
    pub offsets: [usize; 3],
    pub coeff: Vec<[f32; 2]>,
}

impl VideoRotary {
    pub fn new(axes: [usize; 3], head_dim: usize) -> Result<Self> {
        ensure!(
            head_dim >= 8 && head_dim.is_multiple_of(8) && product(axes).is_some(),
            "invalid LTX video rotary grid"
        );
        let mut temporal = head_dim / 4 / 2 * 2;
        if !((head_dim - temporal) / 2).is_multiple_of(2) {
            temporal -= 2;
        }
        let dims = [
            temporal,
            (head_dim - temporal) / 2,
            (head_dim - temporal) / 2,
        ];
        let pairs = dims.map(|n| n / 2);
        let mut offsets = [0; 3];
        let mut coeff = Vec::new();
        for i in 0..3 {
            offsets[i] = coeff.len();
            let freq: Vec<_> = (0..pairs[i])
                .map(|j| (1. / 10000f64.powf((2 * j) as f64 / dims[i] as f64)) as f32)
                .collect();
            for pos in 0..axes[i] {
                for &f in &freq {
                    let (s, c) = (f * pos as f32).sin_cos();
                    coeff.push([c, s]);
                }
            }
        }
        Ok(Self {
            pairs,
            offsets,
            coeff,
        })
    }
}
