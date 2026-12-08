//! The visual VAE encoder's single-frame path for image edits and Pika keyframes.
use super::vae::{IMAGE_MEAN, IMAGE_STD, Linear, read};
use crate::native::{Const, Gpu, Ptr, status};
use ampweave_core::{
    minimax_h3::visual_tiles,
    model::{Dtype, WeightArchive},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use half::f16;
use std::ptr;

type Half = CudaSlice<u16>;
const CHANNELS: usize = 24;
const MOMENTS: usize = 2 * CHANNELS;
const SCALE: usize = 16;
const ROWS: usize = 1024;

#[repr(C)]
struct Stitch {
    tile: [i32; 2],
    kept: [i32; 2],
    dst: [i32; 3],
    overlap: [i32; 2],
}

unsafe extern "C" {
    fn ampweave_h3_encode_tile(
        s: Ptr,
        image: Const,
        out: Ptr,
        w: i32,
        y: i32,
        x: i32,
        h: i32,
        tile_w: i32,
    ) -> i32;
    fn ampweave_h3_encode_norm(
        s: Ptr,
        x: Const,
        gamma: Const,
        beta: Const,
        out: Ptr,
        rows: i32,
        width: i32,
    ) -> i32;
    fn ampweave_h3_encode_columns(
        s: Ptr,
        x: Const,
        o: Ptr,
        h: i32,
        w: i32,
        c: i32,
        stride: i32,
        first: i32,
        rows: i32,
    ) -> i32;
    fn ampweave_h3_encode_residual(s: Ptr, x: Ptr, residual: Const, n: usize) -> i32;
    fn ampweave_h3_encode_bias(s: Ptr, x: Ptr, bias: Const, n: usize, channels: i32) -> i32;
    fn ampweave_h3_encode_stitch(
        s: Ptr,
        x: Const,
        top: Const,
        left: Const,
        o: Ptr,
        stitch: &Stitch,
    ) -> i32;
    fn ampweave_h3_encode_posterior(
        s: Ptr,
        moments: Const,
        mean: Const,
        std: Const,
        noise: Const,
        o: Ptr,
        area: usize,
    ) -> i32;
}

struct Scratch {
    columns: Half,
    blas: CudaSlice<u8>,
}

struct Conv {
    weight: Linear,
    bias: Half,
    input: usize,
    output: usize,
    side: usize,
    stride: usize,
}

impl Conv {
    fn load(
        g: &Gpu,
        a: &WeightArchive,
        name: &str,
        (input, output): (usize, usize),
        side: usize,
        stride: usize,
    ) -> Result<Self> {
        let weight = format!("{name}.weight");
        let bias = read(g, a, &format!("{name}.bias"), &[output])?;
        let t = a.tensor(&weight)?;
        ensure!(
            t.dtype == Dtype::F16 && t.shape == [output, input, side, side, side],
            "invalid H3 visual encoder convolution {weight}"
        );
        let raw = a.read_u16(&weight)?;
        let packed = if side == 1 {
            raw
        } else {
            // Zero causal padding leaves only the final temporal tap on a still.
            let mut packed = vec![0; output * 9 * input];
            for (src, dst) in raw
                .chunks_exact(input * 27)
                .zip(packed.chunks_exact_mut(input * 9))
            {
                for c in 0..input {
                    for k in 0..9 {
                        dst[k * input + c] = src[c * 27 + 18 + k];
                    }
                }
            }
            packed
        };
        // The reference materializes the FP16 convolution before adding bias.
        let weight =
            Linear::from_packed(g, side * side * input, output, &packed, g.zeros(output)?)?;
        Ok(Self {
            weight,
            bias,
            input,
            output,
            side,
            stride,
        })
    }

    fn run(&self, g: &Gpu, x: &Half, shape: [usize; 2], s: &mut Scratch) -> Result<Half> {
        let [h, w] = shape;
        let rows = h / self.stride * (w / self.stride);
        ensure!(
            x.len() == h * w * self.input,
            "H3 visual encoder convolution span"
        );
        let mut out: Half = unsafe { g.overwritten(rows * self.output)? };
        if self.side == 1 {
            self.weight.forward(g, x, &mut out, &mut s.blas)?;
        } else {
            for first in (0..rows).step_by(ROWS) {
                let count = (rows - first).min(ROWS);
                let mut col = s.columns.slice_mut(..count * 9 * self.input);
                status(
                    unsafe {
                        ampweave_h3_encode_columns(
                            g.raw(),
                            g.read(x),
                            g.write(&mut col),
                            h as i32,
                            w as i32,
                            self.input as i32,
                            self.stride as i32,
                            first as i32,
                            count as i32,
                        )
                    },
                    "H3 visual encoder reflected convolution",
                )?;
                self.weight.forward(
                    g,
                    &col,
                    &mut out.slice_mut(first * self.output..(first + count) * self.output),
                    &mut s.blas,
                )?;
            }
        }
        let n = out.len();
        status(
            unsafe {
                ampweave_h3_encode_bias(
                    g.raw(),
                    g.write(&mut out),
                    g.read(&self.bias),
                    n,
                    self.output as i32,
                )
            },
            "H3 visual encoder bias",
        )?;
        Ok(out)
    }
}

struct Norm {
    scale: Half,
    bias: Half,
}

impl Norm {
    fn load(g: &Gpu, a: &WeightArchive, name: &str, channels: usize) -> Result<Self> {
        Ok(Self {
            scale: read(g, a, &format!("{name}.weight"), &[channels])?,
            bias: read(g, a, &format!("{name}.bias"), &[channels])?,
        })
    }

    fn run(&self, g: &Gpu, x: &Half) -> Result<Half> {
        let channels = self.scale.len();
        let mut out: Half = unsafe { g.overwritten(x.len())? };
        status(
            unsafe {
                ampweave_h3_encode_norm(
                    g.raw(),
                    g.read(x),
                    g.read(&self.scale),
                    g.read(&self.bias),
                    g.write(&mut out),
                    (x.len() / channels) as i32,
                    channels as i32,
                )
            },
            "H3 visual encoder group normalization and SiLU",
        )?;
        Ok(out)
    }
}

struct Residual {
    paths: [(Norm, Conv); 2],
    shortcut: Option<Conv>,
}

impl Residual {
    fn load(g: &Gpu, a: &WeightArchive, name: &str, i: usize, o: usize) -> Result<Self> {
        let path = |number, source| -> Result<(Norm, Conv)> {
            Ok((
                Norm::load(g, a, &format!("{name}.norm{number}"), source)?,
                Conv::load(g, a, &format!("{name}.conv{number}"), (source, o), 3, 1)?,
            ))
        };
        Ok(Self {
            paths: [path(1, i)?, path(2, o)?],
            shortcut: (i != o)
                .then(|| Conv::load(g, a, &format!("{name}.nin_shortcut"), (i, o), 1, 1))
                .transpose()?,
        })
    }

    fn run(&self, g: &Gpu, x: &Half, shape: [usize; 2], s: &mut Scratch) -> Result<Half> {
        let [(n1, c1), (n2, c2)] = &self.paths;
        let y = c1.run(g, &n1.run(g, x)?, shape, s)?;
        let mut y = c2.run(g, &n2.run(g, &y)?, shape, s)?;
        let shortcut = self
            .shortcut
            .as_ref()
            .map(|c| c.run(g, x, shape, s))
            .transpose()?;
        let skip = shortcut.as_ref().unwrap_or(x);
        let len = y.len();
        status(
            unsafe { ampweave_h3_encode_residual(g.raw(), g.write(&mut y), g.read(skip), len) },
            "H3 visual encoder residual",
        )?;
        Ok(y)
    }
}

struct Level {
    blocks: [Residual; 2],
    down: Option<Conv>,
}

pub struct VisualEncoderVae {
    input: Conv,
    levels: Vec<Level>,
    norm: Norm,
    output: Conv,
    moments: Conv,
    mean: CudaSlice<f32>,
    std: CudaSlice<f32>,
    image: bool,
}

impl VisualEncoderVae {
    pub(super) fn is_image(&self) -> bool {
        self.image
    }

    pub fn load(g: &Gpu, a: &WeightArchive) -> Result<Self> {
        let dim = &a.tensor("decoder.x_embedder.weight")?.shape;
        ensure!(
            dim == &[1024, CHANNELS] || dim == &[2048, CHANNELS],
            "unsupported H3 visual encoder layout"
        );
        let image = dim[0] == 1024;
        let stats = |name, fallback: [f32; CHANNELS]| {
            if image && !a.tensors.contains_key(name) {
                g.upload(&fallback)
            } else {
                let t = a.tensor(name)?;
                ensure!(
                    t.shape == [CHANNELS] && t.dtype == Dtype::F16,
                    "invalid H3 encoder stats"
                );
                g.upload(
                    &a.read_u16(name)?
                        .into_iter()
                        .map(|x| f16::from_bits(x).to_f32())
                        .collect::<Vec<_>>(),
                )
            }
        };
        let channels = [128, 256, 256, 512, 512, 1024];
        let mut levels = Vec::with_capacity(channels.len());
        for (i, &width) in channels.iter().enumerate() {
            let name = format!("encoder.down.{i}");
            let input = channels[i.saturating_sub(1)];
            levels.push(Level {
                blocks: [
                    Residual::load(g, a, &format!("{name}.block.0"), input, width)?,
                    Residual::load(g, a, &format!("{name}.block.1"), width, width)?,
                ],
                down: (i < 4)
                    .then(|| {
                        Conv::load(
                            g,
                            a,
                            &format!("{name}.downsample.conv"),
                            (width, width),
                            3,
                            2,
                        )
                    })
                    .transpose()?,
            });
        }
        Ok(Self {
            input: Conv::load(g, a, "encoder.conv_in", (3, 128), 3, 1)?,
            levels,
            norm: Norm::load(g, a, "encoder.norm_out", 1024)?,
            output: Conv::load(g, a, "encoder.conv_out", (1024, MOMENTS), 3, 1)?,
            moments: Conv::load(g, a, "quant_conv", (MOMENTS, MOMENTS), 1, 1)?,
            mean: stats("latents_mean", IMAGE_MEAN)?,
            std: stats("latents_std", IMAGE_STD)?,
            image,
        })
    }

    fn tile(
        &self,
        g: &Gpu,
        pixels: Half,
        mut shape: [usize; 2],
        s: &mut Scratch,
        cancelled: &impl Fn() -> bool,
    ) -> Result<Half> {
        let mut x = self.input.run(g, &pixels, shape, s)?;
        for level in &self.levels {
            ensure!(!cancelled(), "H3 visual encode cancelled");
            for block in &level.blocks {
                x = block.run(g, &x, shape, s)?;
            }
            if let Some(down) = &level.down {
                x = down.run(g, &x, shape, s)?;
                shape = shape.map(|n| n / 2);
            }
        }
        let y = self.output.run(g, &self.norm.run(g, &x)?, shape, s)?;
        self.moments.run(g, &y, shape, s)
    }

    /// RGB pixels are interleaved in [0, 1]. The image checkpoint samples
    /// its posterior with caller-supplied channel-first noise; video takes its mean.
    pub fn encode_reference(
        &self,
        g: &Gpu,
        pixels: &CudaSlice<f32>,
        [height, width]: [usize; 2],
        noise: Option<&CudaSlice<f32>>,
        cancelled: impl Fn() -> bool,
    ) -> Result<CudaSlice<f32>> {
        ensure!(
            height >= 2 * SCALE
                && width >= 2 * SCALE
                && height.is_multiple_of(SCALE)
                && width.is_multiple_of(SCALE)
                && height.checked_mul(width).and_then(|n| n.checked_mul(3)) == Some(pixels.len())
                && pixels.len() <= i32::MAX as usize,
            "invalid H3 reference image geometry"
        );
        let [h, w] = [height / SCALE, width / SCALE];
        let area = h.checked_mul(w).context("H3 encoder area overflow")?;
        ensure!(
            self.image == noise.is_some() && noise.is_none_or(|n| n.len() == area * CHANNELS),
            "H3 reference posterior noise does not match the checkpoint"
        );
        let ty = visual_tiles(h)?;
        let tx = visual_tiles(w)?;
        let mut raw: Half = unsafe { g.overwritten(area * MOMENTS)? };
        let mut s = Scratch {
            columns: unsafe { g.overwritten(ROWS * 9 * 1024)? },
            blas: unsafe { g.overwritten(4 << 20)? },
        };
        let mut previous: Vec<Half> = Vec::new();
        for (iy, y) in ty.iter().enumerate() {
            let mut across = Vec::with_capacity(tx.len());
            for (ix, x) in tx.iter().enumerate() {
                ensure!(!cancelled(), "H3 visual encode cancelled");
                let shape = [y.length * SCALE, x.length * SCALE];
                let mut input: Half = unsafe { g.overwritten(shape[0] * shape[1] * 3)? };
                status(
                    unsafe {
                        ampweave_h3_encode_tile(
                            g.raw(),
                            g.read(pixels),
                            g.write(&mut input),
                            width as i32,
                            (y.start * SCALE) as i32,
                            (x.start * SCALE) as i32,
                            shape[0] as i32,
                            shape[1] as i32,
                        )
                    },
                    "H3 VAE reference image input",
                )?;
                let tile = self.tile(g, input, shape, &mut s, &cancelled)?;
                let kept = [
                    y.length - ty.get(iy + 1).map_or(0, |n| n.overlap),
                    x.length - tx.get(ix + 1).map_or(0, |n| n.overlap),
                ];
                let stitch = Stitch {
                    tile: [y.length as i32, x.length as i32],
                    kept: kept.map(|n| n as i32),
                    dst: [w as i32, y.start as i32, x.start as i32],
                    overlap: [y.overlap as i32, x.overlap as i32],
                };
                status(
                    unsafe {
                        ampweave_h3_encode_stitch(
                            g.raw(),
                            g.read(&tile),
                            previous.get(ix).map_or(ptr::null(), |t| g.read(t)),
                            across.last().map_or(ptr::null(), |t| g.read(t)),
                            g.write(&mut raw),
                            &stitch,
                        )
                    },
                    "H3 VAE reference overlap",
                )?;
                across.push(tile);
            }
            previous = across;
        }
        let mut out = unsafe { g.overwritten(area * CHANNELS)? };
        status(
            unsafe {
                ampweave_h3_encode_posterior(
                    g.raw(),
                    g.read(&raw),
                    g.read(&self.mean),
                    g.read(&self.std),
                    noise.map_or(ptr::null(), |n| g.read(n)),
                    g.write(&mut out),
                    area,
                )
            },
            "H3 VAE reference posterior",
        )?;
        Ok(out)
    }
}
