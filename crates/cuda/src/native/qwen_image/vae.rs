use super::{Const, Gpu, Ptr, status};
use crate::native::glm5::linear::floats;
use ampweave_core::{model::WeightArchive, qwen_image::Checkpoint};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use half::bf16;
use std::ptr;

type Bf = CudaSlice<u16>;

unsafe extern "C" {
    fn ampweave_qwen_image_vae_norm(
        stream: Ptr,
        input: Const,
        gamma: Const,
        out: Ptr,
        rows: i32,
        channels: i32,
        silu: i32,
    ) -> i32;
    fn ampweave_qwen_image_vae_convolve(
        stream: Ptr,
        blas: Ptr,
        x: Const,
        weights: Const,
        bias: Const,
        out: Ptr,
        col: Ptr,
        acc: Ptr,
        h: i32,
        w: i32,
        in_c: i32,
        out_c: i32,
        kernel: i32,
        sample: i32,
        tile: i32,
    ) -> i32;
    fn ampweave_qwen_image_vae_attention(
        stream: Ptr,
        blas: Ptr,
        qkv: Const,
        out: Ptr,
        scores: Ptr,
        probs: Ptr,
        rows: i32,
        c: i32,
        tile: i32,
    ) -> i32;
    fn ampweave_qwen_image_vae_add(stream: Ptr, out: Ptr, residual: Const, n: usize) -> i32;
    fn ampweave_qwen_image_vae_add_up(
        stream: Ptr,
        out: Ptr,
        low: Const,
        out_c: i32,
        in_c: i32,
        w: i32,
        temporal: i32,
        n: usize,
    ) -> i32;
    fn ampweave_qwen_image_vae_add_down(
        stream: Ptr,
        out: Ptr,
        high: Const,
        out_c: i32,
        in_c: i32,
        w: i32,
        spatial: i32,
        temporal: i32,
        n: usize,
    ) -> i32;
    fn ampweave_qwen_image_vae_mode(
        stream: Ptr,
        moments: Const,
        mean: Const,
        std: Const,
        out: Ptr,
        c: i32,
        n: usize,
    ) -> i32;
    fn ampweave_qwen_image_vae_denormalize(
        stream: Ptr,
        latent: Ptr,
        mean: Const,
        std: Const,
        c: i32,
        n: usize,
    ) -> i32;
    fn ampweave_qwen_image_vae_clamp(stream: Ptr, out: Ptr, n: usize) -> i32;
}

#[derive(Clone, Copy)]
struct Surface {
    h: usize,
    w: usize,
}

impl Surface {
    fn rows(self) -> usize {
        self.h * self.w
    }

    fn upscale(self, factor: usize) -> Result<Self> {
        let h = self
            .h
            .checked_mul(factor)
            .context("VAE image height overflow")?;
        let w = self
            .w
            .checked_mul(factor)
            .context("VAE image width overflow")?;
        ensure!(
            h > 0 && w > 0 && h.checked_mul(w).is_some_and(|r| r <= i32::MAX as usize),
            "invalid Qwen Image spatial extent"
        );
        Ok(Self { h, w })
    }

    fn downscale(self, factor: usize) -> Result<Self> {
        ensure!(
            self.h.is_multiple_of(factor) && self.w.is_multiple_of(factor),
            "Qwen Image VAE inputs must be aligned to the spatial scale"
        );
        Self {
            h: self.h / factor,
            w: self.w / factor,
        }
        .upscale(1)
    }
}

#[derive(Clone, Copy)]
#[repr(i32)]
enum Sampling {
    Same = 0,
    Up = 1,
    Down = 2,
}

struct Conv {
    input: usize,
    output: usize,
    side: usize,
    weight: Bf,
    bias: Bf,
}

fn words(values: impl Iterator<Item = f32>) -> Vec<u16> {
    values.map(|x| bf16::from_f32(x).to_bits()).collect()
}

impl Conv {
    fn load(
        gpu: &Gpu,
        a: &WeightArchive,
        name: &str,
        i: usize,
        o: usize,
        k: usize,
    ) -> Result<Self> {
        let original = floats(a, &format!("{name}.weight"), &[o, i, k, k])?;
        // OIHW checkpoint to output, spatial tap, input channel.
        let weight = if k == 1 {
            words(original.into_iter())
        } else {
            let area = k * k;
            let mut packed = vec![0; original.len()];
            for (src, dst) in original
                .chunks_exact(i * area)
                .zip(packed.chunks_exact_mut(i * area))
            {
                for c in 0..i {
                    for tap in 0..area {
                        dst[tap * i + c] = bf16::from_f32(src[c * area + tap]).to_bits();
                    }
                }
            }
            packed
        };
        let bias = words(floats(a, &format!("{name}.bias"), &[o])?.into_iter());
        Ok(Self {
            input: i,
            output: o,
            side: k,
            weight: gpu.upload(&weight)?,
            bias: gpu.upload(&bias)?,
        })
    }

    fn forward(&self, gpu: &Gpu, x: &Bf, s: Surface, sampling: Sampling) -> Result<Bf> {
        let dst = match sampling {
            Sampling::Same => s,
            Sampling::Up => s.upscale(2)?,
            Sampling::Down => s.downscale(2)?,
        }
        .rows();
        let k = self.side * self.side * self.input;
        let tile = dst.min(1024);
        ensure!(
            x.len() == s.rows() * self.input,
            "invalid Qwen Image VAE convolution input"
        );
        let mut out = unsafe { gpu.overwritten(dst * self.output)? };
        let mut col: Option<Bf> = if self.side == 1 {
            None
        } else {
            Some(unsafe { gpu.overwritten(tile * k)? })
        };
        let mut accumulation: CudaSlice<f32> = unsafe { gpu.overwritten(tile * self.output)? };
        status(
            unsafe {
                ampweave_qwen_image_vae_convolve(
                    gpu.raw(),
                    gpu.blas,
                    gpu.read(x),
                    gpu.read(&self.weight),
                    gpu.read(&self.bias),
                    gpu.write(&mut out),
                    col.as_mut().map_or(ptr::null_mut(), |b| gpu.write(b)),
                    gpu.write(&mut accumulation),
                    s.h.try_into()?,
                    s.w.try_into()?,
                    self.input.try_into()?,
                    self.output.try_into()?,
                    self.side.try_into()?,
                    sampling as i32,
                    tile.try_into()?,
                )
            },
            "Qwen Image VAE convolution",
        )?;
        Ok(out)
    }
}

fn load_norm(
    gpu: &Gpu,
    a: &WeightArchive,
    name: &str,
    channels: usize,
    attention: bool,
) -> Result<Bf> {
    let shape = [channels, 1, 1, 1];
    let rank = if attention { 3 } else { 4 };
    gpu.upload(&words(
        floats(a, &format!("{name}.gamma"), &shape[..rank])?.into_iter(),
    ))
}

fn norm(gpu: &Gpu, x: &Bf, g: &Bf, silu: bool) -> Result<Bf> {
    ensure!(
        !g.is_empty() && !x.is_empty() && x.len().is_multiple_of(g.len()),
        "invalid Qwen Image VAE normalization input"
    );
    let mut out = unsafe { gpu.overwritten(x.len())? };
    status(
        unsafe {
            ampweave_qwen_image_vae_norm(
                gpu.raw(),
                gpu.read(x),
                gpu.read(g),
                gpu.write(&mut out),
                (x.len() / g.len()).try_into()?,
                g.len().try_into()?,
                silu.into(),
            )
        },
        "Qwen Image VAE normalization",
    )?;
    Ok(out)
}

fn add(gpu: &Gpu, out: &mut Bf, residual: &Bf) -> Result<()> {
    let len = out.len();
    ensure!(len == residual.len(), "invalid Qwen Image VAE residual");
    status(
        unsafe { ampweave_qwen_image_vae_add(gpu.raw(), gpu.write(out), gpu.read(residual), len) },
        "Qwen Image VAE residual",
    )
}

struct Residual {
    g1: Bf,
    g2: Bf,
    first: Conv,
    second: Conv,
    shortcut: Option<Conv>,
}

impl Residual {
    fn load(g: &Gpu, a: &WeightArchive, name: &str, i: usize, o: usize) -> Result<Self> {
        Ok(Self {
            g1: load_norm(g, a, &format!("{name}.norm1"), i, false)?,
            g2: load_norm(g, a, &format!("{name}.norm2"), o, false)?,
            first: Conv::load(g, a, &format!("{name}.conv1"), i, o, 3)?,
            second: Conv::load(g, a, &format!("{name}.conv2"), o, o, 3)?,
            shortcut: (i != o)
                .then(|| Conv::load(g, a, &format!("{name}.conv_shortcut"), i, o, 1))
                .transpose()?,
        })
    }

    fn forward(&self, g: &Gpu, x: &Bf, s: Surface) -> Result<Bf> {
        let a = self
            .first
            .forward(g, &norm(g, x, &self.g1, true)?, s, Sampling::Same)?;
        let mut y = self
            .second
            .forward(g, &norm(g, &a, &self.g2, true)?, s, Sampling::Same)?;
        drop(a);
        if let Some(conv) = &self.shortcut {
            add(g, &mut y, &conv.forward(g, x, s, Sampling::Same)?)?;
        } else {
            add(g, &mut y, x)?;
        }
        Ok(y)
    }
}

struct Attention {
    norm: Bf,
    qkv: Conv,
    out: Conv,
}

impl Attention {
    fn load(g: &Gpu, a: &WeightArchive, name: &str, channels: usize) -> Result<Self> {
        Ok(Self {
            norm: load_norm(g, a, &format!("{name}.norm"), channels, true)?,
            qkv: Conv::load(g, a, &format!("{name}.to_qkv"), channels, 3 * channels, 1)?,
            out: Conv::load(g, a, &format!("{name}.proj"), channels, channels, 1)?,
        })
    }

    fn forward(&self, g: &Gpu, x: &Bf, s: Surface) -> Result<Bf> {
        let qkv = self
            .qkv
            .forward(g, &norm(g, x, &self.norm, false)?, s, Sampling::Same)?;
        let rows = s.rows();
        let mut y: Bf = unsafe { g.overwritten(x.len())? };
        if !super::reference_flash::vae(g, &qkv, &mut y, rows, self.out.input)? {
            let tile = rows.min(128);
            let mut scores: CudaSlice<f32> = unsafe { g.overwritten(rows * tile)? };
            let mut probs: Bf = unsafe { g.overwritten(rows * tile)? };
            status(
                unsafe {
                    ampweave_qwen_image_vae_attention(
                        g.raw(),
                        g.blas,
                        g.read(&qkv),
                        g.write(&mut y),
                        g.write(&mut scores),
                        g.write(&mut probs),
                        rows.try_into()?,
                        self.out.input.try_into()?,
                        tile.try_into()?,
                    )
                },
                "Qwen Image VAE spatial attention",
            )?;
        }
        drop(qkv);
        let mut y = self.out.forward(g, &y, s, Sampling::Same)?;
        add(g, &mut y, x)?;
        Ok(y)
    }
}

struct Mid {
    before: Residual,
    attention: Attention,
    after: Residual,
}

impl Mid {
    fn load(g: &Gpu, a: &WeightArchive, name: &str, width: usize) -> Result<Self> {
        Ok(Self {
            before: Residual::load(g, a, &format!("{name}.resnets.0"), width, width)?,
            attention: Attention::load(g, a, &format!("{name}.attentions.0"), width)?,
            after: Residual::load(g, a, &format!("{name}.resnets.1"), width, width)?,
        })
    }

    fn forward(&self, g: &Gpu, x: Bf, s: Surface) -> Result<Bf> {
        let x = self.before.forward(g, &x, s)?;
        let x = self.attention.forward(g, &x, s)?;
        self.after.forward(g, &x, s)
    }
}

struct Stage {
    blocks: Vec<Residual>,
    up: Option<Conv>,
    temporal: usize,
}

/// The Qwen Image 2.1 residual VAE decoder for one image at a time.
pub struct VaeDecoder {
    post: Conv,
    entry: Conv,
    mid: Mid,
    stages: Vec<Stage>,
    norm: Bf,
    output: Conv,
    scale: usize,
}

impl VaeDecoder {
    pub fn load(g: &Gpu, checkpoint: &Checkpoint) -> Result<Self> {
        let config = checkpoint.vae_config.decoder_layout()?;
        let a = &checkpoint.vae;
        let wide = config.stage_channels[0];
        let mut input = wide;
        let mut stages = Vec::new();
        for (index, &out) in config.stage_channels.iter().enumerate() {
            let prefix = format!("decoder.up_blocks.{index}");
            let up = config
                .temporal_upsample
                .get(index)
                .map(|&t| {
                    let temporal = if t { 2 } else { 1 };
                    ensure!(
                        (out * temporal * 4).is_multiple_of(input),
                        "invalid VAE upsample shortcut"
                    );
                    Ok::<_, anyhow::Error>((
                        temporal,
                        Conv::load(g, a, &format!("{prefix}.upsampler.resample.1"), out, out, 3)?,
                    ))
                })
                .transpose()?;
            let blocks = (0..config.res_blocks)
                .map(|b| {
                    Residual::load(
                        g,
                        a,
                        &format!("{prefix}.resnets.{b}"),
                        if b == 0 { input } else { out },
                        out,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let (temporal, up) = up.map_or((1, None), |(t, up)| (t, Some(up)));
            stages.push(Stage {
                blocks,
                up,
                temporal,
            });
            input = out;
        }
        Ok(Self {
            post: Conv::load(g, a, "post_quant_conv", config.latent, config.latent, 1)?,
            entry: Conv::load(g, a, "decoder.conv_in", config.latent, wide, 3)?,
            mid: Mid::load(g, a, "decoder.mid_block", wide)?,
            stages,
            norm: load_norm(g, a, "decoder.norm_out", input, false)?,
            output: Conv::load(g, a, "decoder.conv_out", input, config.output, 3)?,
            scale: config.spatial_scale,
        })
    }

    pub fn output_shape(&self, height: usize, width: usize) -> Result<[usize; 3]> {
        let s = Surface {
            h: height,
            w: width,
        }
        .upscale(self.scale)?;
        Ok([s.h, s.w, self.output.output])
    }

    /// Input is denormalized BF16 in height, width, channel order. Output has
    /// the same axis order, upsampled to image resolution and clamped to [-1, 1].
    pub fn decode(&self, g: &Gpu, latent: &Bf, height: usize, width: usize) -> Result<Bf> {
        self.output_shape(height, width)?;
        let mut s = Surface {
            h: height,
            w: width,
        };
        let mut x = self.entry.forward(
            g,
            &self.post.forward(g, latent, s, Sampling::Same)?,
            s,
            Sampling::Same,
        )?;
        x = self.mid.forward(g, x, s)?;
        for stage in &self.stages {
            let low = x;
            let mut y = stage.blocks[0].forward(g, &low, s)?;
            for block in &stage.blocks[1..] {
                y = block.forward(g, &y, s)?;
            }
            if let Some(up) = &stage.up {
                y = up.forward(g, &y, s, Sampling::Up)?;
                let n = y.len();
                status(
                    unsafe {
                        ampweave_qwen_image_vae_add_up(
                            g.raw(),
                            g.write(&mut y),
                            g.read(&low),
                            up.output.try_into()?,
                            (low.len() / s.rows()).try_into()?,
                            s.w.try_into()?,
                            stage.temporal.try_into()?,
                            n,
                        )
                    },
                    "Qwen Image VAE upsample shortcut",
                )?;
                s = s.upscale(2)?;
            }
            x = y;
        }
        let mut out = self
            .output
            .forward(g, &norm(g, &x, &self.norm, true)?, s, Sampling::Same)?;
        let n = out.len();
        status(
            unsafe { ampweave_qwen_image_vae_clamp(g.raw(), g.write(&mut out), n) },
            "Qwen Image VAE output clamp",
        )?;
        Ok(out)
    }
}

struct DownStage {
    blocks: Vec<Residual>,
    down: Option<Conv>,
    temporal: usize,
}

/// Encodes one reference image as the normalized posterior mean used by the denoiser.
pub struct VaeEncoder {
    entry: Conv,
    stages: Vec<DownStage>,
    mid: Mid,
    norm: Bf,
    output: Conv,
    quant: Conv,
    mean: Bf,
    std: Bf,
    scale: usize,
}

impl VaeEncoder {
    pub(super) fn denormalize(&self, g: &Gpu, latent: &mut Bf) -> Result<()> {
        let n = latent.len();
        ensure!(
            n > 0 && n.is_multiple_of(self.mean.len()),
            "invalid Qwen Image latent span"
        );
        status(
            unsafe {
                ampweave_qwen_image_vae_denormalize(
                    g.raw(),
                    g.write(latent),
                    g.read(&self.mean),
                    g.read(&self.std),
                    self.mean.len().try_into()?,
                    n,
                )
            },
            "Qwen Image latent denormalization",
        )
    }

    pub fn load(g: &Gpu, checkpoint: &Checkpoint) -> Result<Self> {
        let config = checkpoint.vae_config.encoder_layout()?;
        let a = &checkpoint.vae;
        let mut input = config.stem;
        let mut stages = Vec::new();
        for (index, &output) in config.stage_channels.iter().enumerate() {
            let prefix = format!("encoder.down_blocks.{index}");
            let (down, temporal) = match config.temporal_downsample.get(index) {
                Some(&t) => (
                    Some(Conv::load(
                        g,
                        a,
                        &format!("{prefix}.downsampler.resample.1"),
                        output,
                        output,
                        3,
                    )?),
                    if t { 2 } else { 1 },
                ),
                None => (None, 1),
            };
            let spatial = if down.is_some() { 2 } else { 1 };
            ensure!(
                (input * spatial * spatial * temporal).is_multiple_of(output),
                "invalid VAE downsample shortcut"
            );
            let blocks = (0..config.res_blocks)
                .map(|b| {
                    Residual::load(
                        g,
                        a,
                        &format!("{prefix}.resnets.{b}"),
                        if b == 0 { input } else { output },
                        output,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            stages.push(DownStage {
                blocks,
                down,
                temporal,
            });
            input = output;
        }
        let moments = config.latent * 2;
        let mean = words(checkpoint.vae_config.latents_mean.iter().copied());
        let std = words(checkpoint.vae_config.latents_std.iter().copied());
        ensure!(
            std.iter().all(|&x| bf16::from_bits(x).to_f32() > 0.0),
            "Qwen Image VAE latent scale underflows in BF16"
        );
        Ok(Self {
            entry: Conv::load(g, a, "encoder.conv_in", config.input, config.stem, 3)?,
            stages,
            mid: Mid::load(g, a, "encoder.mid_block", input)?,
            norm: load_norm(g, a, "encoder.norm_out", input, false)?,
            output: Conv::load(g, a, "encoder.conv_out", input, moments, 3)?,
            quant: Conv::load(g, a, "quant_conv", moments, moments, 1)?,
            mean: g.upload(&mean)?,
            std: g.upload(&std)?,
            scale: config.spatial_scale,
        })
    }

    pub fn output_shape(&self, height: usize, width: usize) -> Result<[usize; 3]> {
        let s = Surface {
            h: height,
            w: width,
        }
        .upscale(1)?
        .downscale(self.scale)?;
        Ok([s.h, s.w, self.mean.len()])
    }

    /// Input is BF16 pixels in height, width, channel order, in [-1, 1].
    /// Output is BF16 latents in the denoiser's flattened spatial row order.
    pub fn encode(&self, g: &Gpu, pixels: &Bf, height: usize, width: usize) -> Result<Bf> {
        self.output_shape(height, width)?;
        let mut s = Surface {
            h: height,
            w: width,
        };
        let mut x = self.entry.forward(g, pixels, s, Sampling::Same)?;
        for stage in &self.stages {
            let high = x;
            let mut y = stage.blocks[0].forward(g, &high, s)?;
            for block in &stage.blocks[1..] {
                y = block.forward(g, &y, s)?;
            }
            let (dst, spatial) = if let Some(down) = &stage.down {
                y = down.forward(g, &y, s, Sampling::Down)?;
                (s.downscale(2)?, 2)
            } else {
                (s, 1)
            };
            let n = y.len();
            status(
                unsafe {
                    ampweave_qwen_image_vae_add_down(
                        g.raw(),
                        g.write(&mut y),
                        g.read(&high),
                        (n / dst.rows()).try_into()?,
                        (high.len() / s.rows()).try_into()?,
                        s.w.try_into()?,
                        spatial,
                        stage.temporal.try_into()?,
                        n,
                    )
                },
                "Qwen Image VAE downsample shortcut",
            )?;
            x = y;
            s = dst;
        }
        let x = self.mid.forward(g, x, s)?;
        let x = self
            .output
            .forward(g, &norm(g, &x, &self.norm, true)?, s, Sampling::Same)?;
        let moments = self.quant.forward(g, &x, s, Sampling::Same)?;
        let n = s.rows() * self.mean.len();
        let mut latent = unsafe { g.overwritten(n)? };
        status(
            unsafe {
                ampweave_qwen_image_vae_mode(
                    g.raw(),
                    g.read(&moments),
                    g.read(&self.mean),
                    g.read(&self.std),
                    g.write(&mut latent),
                    self.mean.len().try_into()?,
                    n,
                )
            },
            "Qwen Image VAE normalized posterior mean",
        )?;
        Ok(latent)
    }
}
