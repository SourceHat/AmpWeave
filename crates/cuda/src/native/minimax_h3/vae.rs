use super::Gpu;
use crate::native::{Const, Ptr, status};
use ampweave_core::{
    minimax_h3::{LatentVideo, VisualClip, visual_clips, visual_tiles},
    model::{Dtype, WeightArchive},
};
use anyhow::{Context, Result, bail, ensure};
use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use half::f16;
use std::{ops::Range, ptr};

type Half = CudaSlice<u16>;
const CHANNELS: usize = 24;
const TILE: usize = 16;
const HEAD: usize = 64;
const REGISTERS: usize = 4;
const SUFFIX: usize = REGISTERS + 1;

#[repr(C)]
struct Spatial {
    source: [i32; 3],
    start: [i32; 3],
    size: [i32; 3],
}

unsafe extern "C" {
    fn ampweave_h3_vae_linear(
        stream: Ptr,
        handle: Ptr,
        x: Const,
        w: Const,
        bias: Const,
        y: Ptr,
        scratch: Ptr,
        scratch_size: usize,
        rows: i32,
        width: i32,
        columns: i32,
    ) -> i32;
    fn ampweave_h3_vae_extract(
        stream: Ptr,
        x: Const,
        mean: Const,
        std: Const,
        y: Ptr,
        spatial: &Spatial,
    ) -> i32;
    fn ampweave_h3_vae_rope(stream: Ptr, o: Ptr, t: i32, h: i32, w: i32, axes: i32) -> i32;
    fn ampweave_h3_vae_norm(
        stream: Ptr,
        x: Const,
        weight: Const,
        bias: Const,
        out: Ptr,
        rows: i32,
        width: i32,
    ) -> i32;
    fn ampweave_h3_vae_qkv(
        stream: Ptr,
        x: Const,
        rope: Const,
        q: Ptr,
        k: Ptr,
        v: Ptr,
        rows: i32,
        heads: i32,
        axes: i32,
    ) -> i32;
    fn ampweave_vision_attention_64(
        stream: Ptr,
        q: Const,
        k: Const,
        v: Const,
        out: Ptr,
        rows: i32,
        heads: i32,
        scale: f32,
    ) -> i32;
    fn ampweave_h3_vae_mlp_input(stream: Ptr, x: Const, o: Ptr, rows: i32, width: i32) -> i32;
    fn ampweave_h3_vae_residual(
        stream: Ptr,
        x: Ptr,
        dx: Const,
        scale: Const,
        rows: i32,
        width: i32,
    ) -> i32;
    fn ampweave_h3_vae_strip(
        stream: Ptr,
        canvas: Const,
        top: Ptr,
        h: i32,
        w: i32,
        y: i32,
        overlap: i32,
        frames: i32,
    ) -> i32;
    fn ampweave_h3_vae_render(
        stream: Ptr,
        patches: Const,
        top: Const,
        canvas: Ptr,
        spatial: &Spatial,
        patch_t: i32,
        first: i32,
        frames: i32,
        upper: i32,
        left: i32,
    ) -> i32;
    fn ampweave_h3_vae_pixels(
        stream: Ptr,
        raw: Const,
        previous: Const,
        o: Ptr,
        frame_samples: usize,
        frames: i32,
        overlap: i32,
    ) -> i32;
}

pub(super) fn read(g: &Gpu, weights: &WeightArchive, name: &str, shape: &[usize]) -> Result<Half> {
    let t = weights.tensor(name)?;
    ensure!(
        t.shape == shape && t.dtype == Dtype::F16,
        "invalid H3 VAE weight {name}"
    );
    g.upload(&weights.read_u16(name)?)
}

pub(super) struct Linear {
    cols: usize,
    input: usize,
    weight: Half,
    bias: Half,
}

impl Linear {
    pub(super) fn from_packed(
        g: &Gpu,
        input: usize,
        cols: usize,
        weight: &[u16],
        bias: Half,
    ) -> Result<Self> {
        ensure!(
            weight.len() == input * cols && bias.len() == cols,
            "invalid H3 projection pack"
        );
        Ok(Self {
            input,
            cols,
            weight: g.upload(weight)?,
            bias,
        })
    }

    pub(super) fn load(
        g: &Gpu,
        a: &WeightArchive,
        name: &str,
        input: usize,
        cols: usize,
        tail: &[usize],
    ) -> Result<Self> {
        let mut shape = vec![cols, input];
        shape.extend_from_slice(tail);
        Ok(Self {
            cols,
            input,
            weight: read(g, a, &format!("{name}.weight"), &shape)?,
            bias: read(g, a, &format!("{name}.bias"), &[cols])?,
        })
    }

    pub(super) fn forward(
        &self,
        g: &Gpu,
        x: &impl DevicePtr<u16>,
        out: &mut impl DevicePtrMut<u16>,
        scratch: &mut CudaSlice<u8>,
    ) -> Result<()> {
        let rows = x.len() / self.input;
        ensure!(
            rows > 0 && x.len() == rows * self.input && out.len() >= rows * self.cols,
            "invalid H3 VAE projection span"
        );
        status(
            unsafe {
                ampweave_h3_vae_linear(
                    g.raw(),
                    g.default_blas()?,
                    g.read_view(x),
                    g.read(&self.weight),
                    g.read(&self.bias),
                    g.write(out),
                    g.write(scratch),
                    scratch.len(),
                    rows.try_into()?,
                    self.input.try_into()?,
                    self.cols.try_into()?,
                )
            },
            "H3 VAE FP16 projection",
        )
    }
}

struct Block {
    norm: [Half; 2],
    residual: [Half; 2],
    qkv: Linear,
    out: Linear,
    gate_up: Linear,
    down: Linear,
}

impl Block {
    fn load(g: &Gpu, a: &WeightArchive, layer: usize, w: usize) -> Result<Self> {
        let base = format!("decoder.transformer_blocks.{layer}");
        Ok(Self {
            norm: [
                read(g, a, &format!("{base}.norm1.weight"), &[w])?,
                read(g, a, &format!("{base}.norm2.weight"), &[w])?,
            ],
            residual: [
                read(g, a, &format!("{base}.scale1"), &[w])?,
                read(g, a, &format!("{base}.scale2"), &[w])?,
            ],
            qkv: Linear::load(g, a, &format!("{base}.attn.to_qkv"), w, 3 * w, &[])?,
            out: Linear::load(g, a, &format!("{base}.attn.to_out"), w, w, &[])?,
            gate_up: Linear::load(g, a, &format!("{base}.ff.w1"), w, 8 * w, &[])?,
            down: Linear::load(g, a, &format!("{base}.ff.w2"), 4 * w, w, &[])?,
        })
    }
}

fn normalize(
    g: &Gpu,
    x: &impl DevicePtr<u16>,
    scale: &Half,
    bias: Option<&Half>,
    out: &mut impl DevicePtrMut<u16>,
) -> Result<()> {
    let cols = scale.len();
    status(
        unsafe {
            ampweave_h3_vae_norm(
                g.raw(),
                g.read_view(x),
                g.read(scale),
                bias.map_or(ptr::null(), |b| g.read(b)),
                g.write(out),
                (x.len() / cols).try_into()?,
                cols.try_into()?,
            )
        },
        "H3 VAE token normalization",
    )
}

fn residual(g: &Gpu, x: &mut Half, branch: &Half, scale: &Half) -> Result<()> {
    status(
        unsafe {
            ampweave_h3_vae_residual(
                g.raw(),
                g.write(x),
                g.read(branch),
                g.read(scale),
                (x.len() / scale.len()).try_into()?,
                scale.len().try_into()?,
            )
        },
        "H3 VAE scaled residual",
    )
}

struct Scratch {
    extracted: Half,
    post_quant: Half,
    state: Half,
    norm: Half,
    branch: Half,
    wide: Half,
    gate: Half,
    q: Half,
    k: Half,
    v: Half,
    rope: Half,
    patches: Half,
    blas: CudaSlice<u8>,
}

pub struct VisualVae {
    width: usize,
    patch_t: usize,
    post_quant: Linear,
    embedding: Linear,
    registers: Half,
    norm: Half,
    bias: Half,
    output: Linear,
    mean: Half,
    std: Half,
    blocks: Vec<Block>,
}

/// Interleaved RGB pixels in frame, row, column, channel order.
pub struct VisualFrameChunk {
    pub start: usize,
    pub frames: usize,
    pub height: usize,
    pub width: usize,
    pub pixels: Vec<f32>,
}

// The original 2D release omits these normalization tensors.
pub(super) const IMAGE_MEAN: [f32; CHANNELS] = [
    0.85809034,
    -0.96065915,
    1.066164,
    -0.50903255,
    -0.2727582,
    -1.3675414,
    -0.2553255,
    -0.26907554,
    -0.5376841,
    -0.04640973,
    0.66573703,
    0.19690128,
    -0.5460608,
    -0.4035342,
    -0.23683025,
    0.25928453,
    -0.30133945,
    0.21134199,
    -1.1206849,
    0.35819334,
    -0.042251438,
    0.260483,
    0.22864093,
    0.7056032,
];
pub(super) const IMAGE_STD: [f32; CHANNELS] = [
    1.2223774, 1.2767264, 1.6831775, 1.7549455, 1.5636216, 2.1941435, 0.9653138, 1.0569886,
    0.8419489, 0.7729953, 1.8955938, 0.94684184, 0.79968095, 0.449889, 0.71973997, 0.6936293,
    2.961095, 2.76942, 3.0496185, 2.1088054, 3.2762263, 3.1627357, 2.2816813, 2.6127844,
];

impl VisualVae {
    pub fn load(g: &Gpu, weights: &WeightArchive) -> Result<Self> {
        let projection = &weights.tensor("decoder.x_embedder.weight")?.shape;
        let (width, patch_t, depth, tail): (_, _, _, &[usize]) = match projection.as_slice() {
            [1024, CHANNELS] => (1024, 1, 24, &[1, 1]),
            [2048, CHANNELS] => (2048, 4, 36, &[1, 1, 1]),
            _ => bail!("unsupported H3 visual VAE decoder layout"),
        };
        ensure!(
            !weights
                .tensors
                .contains_key(&format!("decoder.transformer_blocks.{depth}.scale1")),
            "unexpected H3 visual VAE decoder depth"
        );
        let stat = |name: &str, values: [f32; CHANNELS]| -> Result<Half> {
            if patch_t == 1 && !weights.tensors.contains_key(name) {
                g.upload(&values.map(|x| f16::from_f32(x).to_bits()))
            } else {
                read(g, weights, name, &[CHANNELS])
            }
        };
        let mut registers = weights.read_u16("decoder.register_tokens")?;
        let t = weights.tensor("decoder.register_tokens")?;
        ensure!(
            t.dtype == Dtype::F16 && t.shape == [1, REGISTERS, width],
            "invalid H3 VAE register tokens"
        );
        registers.resize(SUFFIX * width, 0);
        Ok(Self {
            width,
            patch_t,
            post_quant: Linear::load(g, weights, "post_quant_conv", CHANNELS, CHANNELS, tail)?,
            embedding: Linear::load(g, weights, "decoder.x_embedder", CHANNELS, width, &[])?,
            registers: g.upload(&registers)?,
            norm: read(g, weights, "decoder.norm_out.weight", &[width])?,
            bias: read(g, weights, "decoder.norm_out.bias", &[width])?,
            output: Linear::load(
                g,
                weights,
                "decoder.proj_out",
                width,
                3 * patch_t * TILE * TILE,
                &[],
            )?,
            mean: stat("latents_mean", IMAGE_MEAN)?,
            std: stat("latents_std", IMAGE_STD)?,
            blocks: (0..depth)
                .map(|i| Block::load(g, weights, i, width))
                .collect::<Result<_>>()?,
        })
    }

    fn rope_axes(&self) -> i32 {
        if self.patch_t == 1 { 2 } else { 3 }
    }

    fn scratch(&self, g: &Gpu, [t, h, w]: [usize; 3]) -> Result<Scratch> {
        let n = t * h * w;
        let rows = n + SUFFIX;
        let words = rows * self.width;
        let axes = self.rope_axes();
        unsafe {
            let mut rope = g.overwritten(rows * axes as usize * 16)?;
            status(
                ampweave_h3_vae_rope(
                    g.raw(),
                    g.write(&mut rope),
                    t as i32,
                    h as i32,
                    w as i32,
                    axes,
                ),
                "H3 VAE tile rotary table",
            )?;
            Ok(Scratch {
                extracted: g.overwritten(n * CHANNELS)?,
                post_quant: g.overwritten(n * CHANNELS)?,
                state: g.overwritten(words)?,
                norm: g.overwritten(words)?,
                branch: g.overwritten(words)?,
                wide: g.overwritten(8 * words)?,
                gate: g.overwritten(4 * words)?,
                q: g.overwritten(words)?,
                k: g.overwritten(words)?,
                v: g.overwritten(words)?,
                rope,
                patches: g.overwritten(n * self.output.cols)?,
                blas: g.overwritten(4 << 20)?,
            })
        }
    }

    fn tile(
        &self,
        g: &Gpu,
        latent: &CudaSlice<f32>,
        shape: &Spatial,
        s: &mut Scratch,
        cancelled: &impl Fn() -> bool,
    ) -> Result<()> {
        let width = self.width;
        let rows = s.state.len() / width;
        let image_rows = rows - SUFFIX;
        let heads = width / HEAD;
        status(
            unsafe {
                ampweave_h3_vae_extract(
                    g.raw(),
                    g.read(latent),
                    g.read(&self.mean),
                    g.read(&self.std),
                    g.write(&mut s.extracted),
                    shape,
                )
            },
            "H3 VAE input tile",
        )?;
        self.post_quant
            .forward(g, &s.extracted, &mut s.post_quant, &mut s.blas)?;
        self.embedding
            .forward(g, &s.post_quant, &mut s.state, &mut s.blas)?;
        g.stream.memcpy_dtod(
            &self.registers,
            &mut s.state.slice_mut(image_rows * width..),
        )?;
        for b in &self.blocks {
            ensure!(!cancelled(), "H3 VAE decode cancelled");
            normalize(g, &s.state, &b.norm[0], None, &mut s.norm)?;
            b.qkv.forward(g, &s.norm, &mut s.wide, &mut s.blas)?;
            status(
                unsafe {
                    ampweave_h3_vae_qkv(
                        g.raw(),
                        g.read(&s.wide),
                        g.read(&s.rope),
                        g.write(&mut s.q),
                        g.write(&mut s.k),
                        g.write(&mut s.v),
                        rows as i32,
                        heads as i32,
                        self.rope_axes(),
                    )
                },
                "H3 VAE head normalization and rotary",
            )?;
            status(
                unsafe {
                    ampweave_vision_attention_64(
                        g.raw(),
                        g.read(&s.q),
                        g.read(&s.k),
                        g.read(&s.v),
                        g.write(&mut s.norm),
                        rows as i32,
                        heads as i32,
                        0.125,
                    )
                },
                "H3 VAE tile attention",
            )?;
            b.out.forward(g, &s.norm, &mut s.branch, &mut s.blas)?;
            residual(g, &mut s.state, &s.branch, &b.residual[0])?;
            normalize(g, &s.state, &b.norm[1], None, &mut s.norm)?;
            b.gate_up.forward(g, &s.norm, &mut s.wide, &mut s.blas)?;
            status(
                unsafe {
                    ampweave_h3_vae_mlp_input(
                        g.raw(),
                        g.read(&s.wide),
                        g.write(&mut s.gate),
                        rows as i32,
                        (4 * width) as i32,
                    )
                },
                "H3 VAE SwiGLU",
            )?;
            b.down.forward(g, &s.gate, &mut s.branch, &mut s.blas)?;
            residual(g, &mut s.state, &s.branch, &b.residual[1])?;
        }
        let image = ..image_rows * width;
        normalize(
            g,
            &s.state.slice(image.clone()),
            &self.norm,
            Some(&self.bias),
            &mut s.norm.slice_mut(image.clone()),
        )?;
        self.output
            .forward(g, &s.norm.slice(image), &mut s.patches, &mut s.blas)
    }

    /// Decode channel-first 24-channel latents, keeping at most one output
    /// clip and the preceding transition tail on the device.
    pub fn decode(
        &self,
        g: &Gpu,
        latent: &CudaSlice<f32>,
        shape: LatentVideo,
        cancelled: impl Fn() -> bool,
        mut emit: impl FnMut(VisualFrameChunk) -> Result<()>,
    ) -> Result<()> {
        let [t, h, w] = [shape.frames, shape.height, shape.width];
        let input = t
            .checked_mul(h)
            .and_then(|n| n.checked_mul(w))
            .and_then(|n| n.checked_mul(CHANNELS));
        let samples = h
            .checked_mul(w)
            .and_then(|n| n.checked_mul(TILE * TILE * 3))
            .filter(|n| *n > 0 && *n <= i32::MAX as usize / 28)
            .context("invalid H3 VAE pixel extent")?;
        ensure!(
            t > 0 && t <= i32::MAX as usize && input == Some(latent.len()),
            "invalid H3 VAE latent extent"
        );
        let tiles_y = visual_tiles(h)?;
        let tiles_x = visual_tiles(w)?;
        let plan = if self.patch_t == 1 {
            ensure!(t == 1, "the H3 image VAE decodes only still images");
            vec![VisualClip {
                latent_start: 0,
                latent_frames: 1,
                frames: 0..1,
                tail: None,
                blend: 0,
            }]
        } else {
            visual_clips(t)?
        };
        let mut scratch = self.scratch(
            g,
            [plan[0].latent_frames, tiles_y[0].length, tiles_x[0].length],
        )?;
        let mut previous: Option<Half> = None;
        let mut emitted = 0;
        for (i, clip) in plan.iter().enumerate() {
            let first = clip.frames.start;
            let end = clip.tail.as_ref().map_or(clip.frames.end, |tail| tail.end);
            let frames = end - first;
            let mut canvas: Half = unsafe { g.overwritten(samples * frames)? };
            for y in &tiles_y {
                let top = if y.overlap > 0 {
                    let mut top: Half =
                        unsafe { g.overwritten(frames * y.overlap * TILE * w * TILE * 3)? };
                    status(
                        unsafe {
                            ampweave_h3_vae_strip(
                                g.raw(),
                                g.read(&canvas),
                                g.write(&mut top),
                                (h * TILE) as i32,
                                (w * TILE) as i32,
                                (y.start * TILE) as i32,
                                (y.overlap * TILE) as i32,
                                frames as i32,
                            )
                        },
                        "H3 VAE preserve preceding tile row",
                    )?;
                    Some(top)
                } else {
                    None
                };
                for x in &tiles_x {
                    let spatial = Spatial {
                        source: [t as i32, h as i32, w as i32],
                        start: [clip.latent_start as i32, y.start as i32, x.start as i32],
                        size: [clip.latent_frames as i32, y.length as i32, x.length as i32],
                    };
                    self.tile(g, latent, &spatial, &mut scratch, &cancelled)?;
                    status(
                        unsafe {
                            ampweave_h3_vae_render(
                                g.raw(),
                                g.read(&scratch.patches),
                                top.as_ref().map_or(ptr::null(), |s| g.read(s)),
                                g.write(&mut canvas),
                                &spatial,
                                self.patch_t as i32,
                                first as i32,
                                frames as i32,
                                (y.overlap * TILE) as i32,
                                (x.overlap * TILE) as i32,
                            )
                        },
                        "H3 VAE blend decoded image tiles",
                    )?;
                }
            }
            let mut deliver = |range: Range<usize>, previous: Option<&Half>, blend| -> Result<()> {
                ensure!(!cancelled(), "H3 VAE decode cancelled");
                let frames = range.len();
                let raw =
                    canvas.slice((range.start - first) * samples..(range.end - first) * samples);
                let mut pixels = unsafe { g.overwritten(samples * frames)? };
                status(
                    unsafe {
                        ampweave_h3_vae_pixels(
                            g.raw(),
                            g.read_view(&raw),
                            previous.map_or(ptr::null(), |p| g.read(p)),
                            g.write(&mut pixels),
                            samples,
                            frames as i32,
                            blend,
                        )
                    },
                    "H3 VAE normalized RGB output",
                )?;
                emit(VisualFrameChunk {
                    start: emitted,
                    frames,
                    height: h * TILE,
                    width: w * TILE,
                    pixels: g.download(&pixels)?,
                })?;
                emitted += frames;
                Ok(())
            };
            deliver(clip.frames.clone(), previous.as_ref(), clip.blend as i32)?;
            previous = if let Some(tail) = &clip.tail {
                if i + 1 == plan.len() {
                    deliver(tail.clone(), None, 0)?;
                    None
                } else {
                    let tail =
                        canvas.slice((tail.start - first) * samples..(tail.end - first) * samples);
                    let mut copy = unsafe { g.overwritten(tail.len())? };
                    g.stream.memcpy_dtod(&tail, &mut copy)?;
                    Some(copy)
                }
            } else {
                None
            };
        }
        Ok(())
    }
}
