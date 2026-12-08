//! Deterministic context stages for the LTX neighborhood video decoder.
use super::{
    Const, Gpu, Linear, Ptr,
    attention::{add, rms},
    status,
};
use crate::native::inkling::loader::Stager;
use ampweave_core::{
    ltx::{DecodeGrid, VideoDecoderLayout, VideoRotary, VideoStage, VideoUpsample},
    model::WeightArchive,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};

mod pixels;
mod playback;
pub use pixels::VideoVaePixels;
pub use playback::{RgbFrames, VideoPlayback, pixel_noise};

#[repr(C)]
#[derive(Clone, Copy)]
struct Grid(i32, i32, i32);

impl Grid {
    fn from_axes(d: [usize; 3]) -> Result<Self> {
        Ok(Self(d[0].try_into()?, d[1].try_into()?, d[2].try_into()?))
    }

    fn from_volume(d: DecodeGrid) -> Result<Self> {
        let _: i32 = d.rows()?.try_into()?;
        Self::from_axes(d.axes)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AxisRope {
    pairs: [i32; 3],
    offsets: [i32; 3],
}

unsafe extern "C" {
    fn ampweave_ltx_vae_latent(
        s: Ptr,
        x: Const,
        mean: Const,
        deviation: Const,
        out: Ptr,
        source: Grid,
        target: Grid,
        channels: i32,
    ) -> i32;
    fn ampweave_ltx_vae_qkv(
        s: Ptr,
        x: Const,
        q_weight: Const,
        k_weight: Const,
        freq: Const,
        out: Ptr,
        grid: Grid,
        rotary: AxisRope,
        heads: i32,
        first: i32,
        rows: i32,
    ) -> i32;
    fn ampweave_ltx_vae_attention(
        s: Ptr,
        qkv: Const,
        out: Ptr,
        grid: Grid,
        window: Grid,
        heads: i32,
    ) -> i32;
    fn ampweave_ltx_vae_swiglu(s: Ptr, gate: Ptr, up: Const, count: usize) -> i32;
    fn ampweave_ltx_vae_shuffle(
        s: Ptr,
        proj: Const,
        out: Ptr,
        source: Grid,
        target: Grid,
        stride: Grid,
        channels: i32,
        first: i32,
        rows: i32,
        omit: i32,
    ) -> i32;
}

pub struct VideoContext {
    pub grid: DecodeGrid,
    /// BF16 in [time, height, width, channel] order.
    pub words: CudaSlice<u16>,
}

impl VideoContext {
    fn allocate(g: &Gpu, grid: DecodeGrid) -> Result<Self> {
        Ok(Self {
            grid,
            words: unsafe { g.overwritten(grid.words()?)? },
        })
    }
}

struct DeviceRope {
    table: CudaSlice<f32>,
    layout: AxisRope,
}

impl DeviceRope {
    fn new(g: &Gpu, grid: DecodeGrid) -> Result<Self> {
        let plan = VideoRotary::new(grid.axes, 64)?;
        let [a, b, c] = plan.offsets;
        Ok(Self {
            table: g.upload(plan.coeff.as_flattened())?,
            layout: AxisRope {
                pairs: plan.pairs.map(|p| p as i32),
                offsets: [a.try_into()?, b.try_into()?, c.try_into()?],
            },
        })
    }
}

type Norm = CudaSlice<u16>;
type BlockTrace = Vec<(&'static str, Vec<u16>)>;

fn capture(
    g: &Gpu,
    trace: &mut Option<&mut BlockTrace>,
    name: &'static str,
    data: &impl DevicePtr<u16>,
) -> Result<()> {
    if let Some(log) = trace.as_deref_mut() {
        let words = g.download_view(data)?;
        if let Some((_, values)) = log.iter_mut().find(|(key, _)| *key == name) {
            values.extend(words);
        } else {
            log.push((name, words));
        }
    }
    Ok(())
}

struct Work {
    tile: usize,
    norm: Norm,
    expanded: Norm,
    up: Norm,
    accum: CudaSlice<f32>,
    blas: CudaSlice<u8>,
    projection: Option<Norm>,
}

impl Work {
    fn new(g: &Gpu, layout: &VideoDecoderLayout) -> Result<Self> {
        let width = layout
            .stages
            .iter()
            .map(|p| p.0.width)
            .max()
            .context("empty LTX context decoder")?;
        let projection = layout
            .stages
            .iter()
            .map(|p| p.1.projected())
            .max()
            .unwrap_or(width);
        Self::for_width(g, width, projection)
    }

    fn for_width(g: &Gpu, width: usize, projection: usize) -> Result<Self> {
        let tile = 512;
        Ok(unsafe {
            Self {
                tile,
                norm: g.overwritten(tile * width)?,
                expanded: g.overwritten(tile * (4 * width).max(projection))?,
                up: g.overwritten(tile * width * 4)?,
                accum: g.overwritten(tile * (3 * width).max(projection))?,
                blas: g.overwritten(1 << 20)?,
                projection: None,
            }
        })
    }

    fn add_projection(
        &mut self,
        g: &Gpu,
        layer: &Linear,
        input: &Norm,
        state: &mut VideoContext,
        row_budget: usize,
        mut trace: Option<&mut BlockTrace>,
    ) -> Result<()> {
        // The BF16 bias epilogue depends on the GEMM shape. Use the reference
        // frame boundaries for this projection and reuse one panel of scratch.
        let frames = state.grid.axes[0];
        let frame = state.grid.rows()? / frames;
        let slab = (row_budget / frame).clamp(1, frames) * frame * state.grid.channels;
        let scratch = if self.norm.len() >= slab {
            &mut self.norm
        } else {
            if self.projection.as_ref().is_none_or(|x| x.len() < slab) {
                drop(self.projection.take());
                self.projection = Some(unsafe { g.overwritten(slab)? });
            }
            self.projection.as_mut().unwrap()
        };
        for first in (0..input.len()).step_by(slab) {
            let end = (first + slab).min(input.len());
            let src = input.slice(first..end);
            let mut dst = state.words.slice_mut(first..end);
            let mut projected = scratch.slice_mut(..end - first);
            layer.forward_bf16(g, &src, &mut projected, &mut self.blas, true)?;
            capture(g, &mut trace, "projection", &projected)?;
            add(g, &mut dst, &projected)?;
            capture(g, &mut trace, "attention_residual", &dst)?;
        }
        Ok(())
    }
}

fn linear(
    weights: &WeightArchive,
    stage: &mut Stager<'_>,
    name: &str,
    input: usize,
    out: usize,
    bias: bool,
) -> Result<Linear> {
    Linear::load_with(weights, name, input, out, bias, |key, bytes| {
        stage.upload(&mut weights.open_tensor(key)?, bytes, |_| Ok(()))
    })
}

struct Block {
    qkv: Linear,
    projection: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
    norm1: Norm,
    norm2: Norm,
    q_norm: Norm,
    k_norm: Norm,
}

#[derive(Clone, Copy)]
struct Attention<'a> {
    window: Grid,
    rotary: &'a DeviceRope,
    modulation: Option<&'a CudaSlice<u16>>,
}

impl Block {
    fn load(
        g: &Gpu,
        weights: &WeightArchive,
        name: &str,
        width: usize,
        stage: &mut Stager<'_>,
    ) -> Result<Self> {
        let norm = |key| g.upload(&weights.read_u16(&format!("{name}.{key}.weight"))?);
        let mut apply =
            |key, k, n, bias| linear(weights, stage, &format!("{name}.{key}"), k, n, bias);
        Ok(Self {
            qkv: apply("attn.qkv", width, width * 3, true)?,
            projection: apply("attn.proj", width, width, true)?,
            gate: apply("mlp.w_gate", width, width * 4, false)?,
            up: apply("mlp.w_up", width, width * 4, false)?,
            down: apply("mlp.w_down", width * 4, width, false)?,
            norm1: norm("norm1")?,
            norm2: norm("norm2")?,
            q_norm: norm("attn.q_norm")?,
            k_norm: norm("attn.k_norm")?,
        })
    }

    fn normalize(
        &self,
        g: &Gpu,
        input: &impl DevicePtr<u16>,
        out: &mut impl DevicePtrMut<u16>,
        modulation: Option<&CudaSlice<u16>>,
        mlp: bool,
    ) -> Result<()> {
        let width = self.qkv.width;
        let weight = if mlp { &self.norm2 } else { &self.norm1 };
        rms(
            g,
            g.read_view(input),
            g.write(out),
            input.len(),
            width,
            g.read(weight),
            1e-6,
            true,
        )?;
        if let Some(values) = modulation {
            pixels::modulate(g, out, width, values, if mlp { [4, 3] } else { [1, 0] })?;
        }
        Ok(())
    }

    fn forward(
        &self,
        g: &Gpu,
        x: &mut VideoContext,
        w: &mut Work,
        Attention {
            window,
            rotary,
            modulation,
        }: Attention<'_>,
        mut trace: Option<&mut BlockTrace>,
    ) -> Result<()> {
        let grid = Grid::from_volume(x.grid)?;
        let rows = x.grid.rows()?;
        let width = x.grid.channels;
        let heads = (width / 64).try_into()?;
        let mut qkv = unsafe {
            g.overwritten::<u16>(x.words.len().checked_mul(3).context("LTX video QKV size")?)?
        };
        for first in (0..rows).step_by(w.tile) {
            let count = w.tile.min(rows - first);
            let n = count * width;
            let source = x.words.slice(first * width..first * width + n);
            let mut norm = w.norm.slice_mut(..n);
            self.normalize(g, &source, &mut norm, modulation, false)?;
            capture(g, &mut trace, "norm1", &norm)?;
            let mut projected = w.expanded.slice_mut(..n * 3);
            self.qkv
                .forward_f32_bias(g, &norm, &mut projected, &mut w.accum)?;
            capture(g, &mut trace, "qkv", &projected)?;
            status(
                unsafe {
                    ampweave_ltx_vae_qkv(
                        g.raw(),
                        g.read_view(&projected),
                        g.read(&self.q_norm),
                        g.read(&self.k_norm),
                        g.read(&rotary.table),
                        g.write(&mut qkv),
                        grid,
                        rotary.layout,
                        heads,
                        first.try_into()?,
                        count.try_into()?,
                    )
                },
                "LTX video Q/K rotary normalization",
            )?;
        }
        capture(g, &mut trace, "qkv_rope", &qkv)?;
        let mut attended = unsafe { g.overwritten::<u16>(x.words.len())? };
        status(
            unsafe {
                ampweave_ltx_vae_attention(
                    g.raw(),
                    g.read(&qkv),
                    g.write(&mut attended),
                    grid,
                    window,
                    heads,
                )
            },
            "LTX video neighborhood attention",
        )?;
        capture(g, &mut trace, "attended", &attended)?;
        drop(qkv);
        w.add_projection(
            g,
            &self.projection,
            &attended,
            x,
            (1 << 25) / width,
            trace.as_deref_mut(),
        )?;
        drop(attended);
        for first in (0..rows).step_by(w.tile) {
            let count = w.tile.min(rows - first);
            let n = count * width;
            let mut state = x.words.slice_mut(first * width..first * width + n);
            let mut norm = w.norm.slice_mut(..n);
            self.normalize(g, &state, &mut norm, modulation, true)?;
            capture(g, &mut trace, "norm2", &norm)?;
            let mut gate = w.expanded.slice_mut(..n * 4);
            let mut up = w.up.slice_mut(..n * 4);
            self.gate.forward_into(g, &norm, &mut gate, &mut w.blas)?;
            self.up.forward_into(g, &norm, &mut up, &mut w.blas)?;
            capture(g, &mut trace, "gate", &gate)?;
            capture(g, &mut trace, "up", &up)?;
            status(
                unsafe {
                    ampweave_ltx_vae_swiglu(g.raw(), g.write(&mut gate), g.read_view(&up), n * 4)
                },
                "LTX video SwiGLU",
            )?;
            capture(g, &mut trace, "gated", &gate)?;
            self.down.forward_into(g, &gate, &mut norm, &mut w.blas)?;
            capture(g, &mut trace, "down", &norm)?;
            add(g, &mut state, &norm)?;
            capture(g, &mut trace, "output", &state)?;
        }
        Ok(())
    }
}

struct Stage {
    kernel: [usize; 3],
    blocks: Vec<Block>,
    up: VideoUpsample,
    projection: Linear,
}

impl Stage {
    fn load(
        g: &Gpu,
        weights: &WeightArchive,
        i: usize,
        spec: VideoStage,
        up: VideoUpsample,
        stager: &mut Stager<'_>,
    ) -> Result<Self> {
        let mut blocks = Vec::with_capacity(spec.blocks);
        for j in 0..spec.blocks {
            blocks.push(Block::load(
                g,
                weights,
                &format!("decoder.det_stages.{i}.{j}"),
                spec.width,
                stager,
            )?);
        }
        let projection = linear(
            weights,
            stager,
            &format!("decoder.upsamples.{i}.proj"),
            up.input,
            up.projected(),
            true,
        )?;
        Ok(Self {
            kernel: spec.kernel,
            blocks,
            up,
            projection,
        })
    }

    fn forward(
        &self,
        g: &Gpu,
        mut x: VideoContext,
        work: &mut Work,
        origin: bool,
        retain: Option<usize>,
    ) -> Result<VideoContext> {
        let src = x.grid;
        let source = Grid::from_volume(src)?;
        let rotary = DeviceRope::new(g, src)?;
        let kernel = std::array::from_fn(|d| self.kernel[d].min(src.axes[d]));
        let window = Grid::from_axes(kernel)?;
        let attention = Attention {
            window,
            rotary: &rotary,
            modulation: None,
        };
        for block in &self.blocks {
            block.forward(g, &mut x, work, attention, None)?;
        }
        let mut dst = self.up.grid(src, origin)?;
        if let Some(frames) = retain {
            ensure!(frames <= dst.axes[0], "invalid LTX retained frame span");
            dst.axes[0] = frames;
        }
        let target = Grid::from_volume(dst)?;
        let stride = Grid::from_axes(self.up.stride)?;
        let offset = i32::from(origin && self.up.stride[0] == 2);
        let mut output = VideoContext::allocate(g, dst)?;
        let rows = src.rows()?;
        for first in (0..rows).step_by(work.tile) {
            let count = work.tile.min(rows - first);
            let input = x
                .words
                .slice(first * src.channels..(first + count) * src.channels);
            let mut proj = work.expanded.slice_mut(..count * self.up.projected());
            self.projection
                .forward_f32_bias(g, &input, &mut proj, &mut work.accum)?;
            status(
                unsafe {
                    ampweave_ltx_vae_shuffle(
                        g.raw(),
                        g.read_view(&proj),
                        g.write(&mut output.words),
                        source,
                        target,
                        stride,
                        self.up.output.try_into()?,
                        first.try_into()?,
                        count.try_into()?,
                        offset,
                    )
                },
                "LTX causal video pixel shuffle",
            )?;
        }
        Ok(output)
    }
}

#[doc(hidden)]
pub fn probe_video_context_block(
    g: &Gpu,
    weights: &WeightArchive,
    stage: usize,
    axes: [usize; 3],
    input: &[u16],
) -> Result<BlockTrace> {
    let layout = VideoDecoderLayout::open(weights)?;
    let (spec, _) = layout
        .stages
        .get(stage)
        .context("missing LTX decoder stage")?;
    ensure!(
        layout.head_dim == 64,
        "the LTX neighborhood CUDA path uses 64-wide heads"
    );
    let grid = DecodeGrid {
        axes,
        channels: spec.width,
    };
    let mut work = Work::new(g, &layout)?;
    ensure!(
        grid.rows()? <= work.tile && input.len() == grid.words()?,
        "invalid LTX block probe fixture"
    );
    let block = Block::load(
        g,
        weights,
        &format!("decoder.det_stages.{stage}.0"),
        spec.width,
        &mut Stager::new(g)?,
    )?;
    let mut x = VideoContext {
        grid,
        words: g.upload(input)?,
    };
    let rope = DeviceRope::new(g, grid)?;
    let kernel = std::array::from_fn(|d| spec.kernel[d].min(axes[d]));
    let mut trace = Vec::new();
    block.forward(
        g,
        &mut x,
        &mut work,
        Attention {
            window: Grid::from_axes(kernel)?,
            rotary: &rope,
            modulation: None,
        },
        Some(&mut trace),
    )?;
    Ok(trace)
}

pub struct VideoVaeContext {
    pub layout: VideoDecoderLayout,
    stages: Vec<Stage>,
    input: Linear,
    mean: Norm,
    stddev: Norm,
}

impl VideoVaeContext {
    pub fn load(g: &Gpu, weights: &WeightArchive) -> Result<Self> {
        let layout = VideoDecoderLayout::open(weights)?;
        ensure!(
            layout.head_dim == 64,
            "the LTX neighborhood CUDA path uses 64-wide heads"
        );
        let mut stager = Stager::new(g)?;
        let input = linear(
            weights,
            &mut stager,
            "decoder.conv_in",
            layout.latent_channels,
            layout.stages[0].0.width,
            true,
        )?;
        let stages = layout
            .stages
            .iter()
            .enumerate()
            .map(|(i, &(s, up))| Stage::load(g, weights, i, s, up, &mut stager))
            .collect::<Result<_>>()?;
        let mean = g.upload(&weights.read_u16("per_channel_statistics.mean-of-means")?)?;
        let stddev = g.upload(&weights.read_u16("per_channel_statistics.std-of-means")?)?;
        Ok(Self {
            layout,
            stages,
            input,
            mean,
            stddev,
        })
    }

    /// Expand channel-first normalized latents into the decoder's context volume.
    pub fn forward(
        &self,
        g: &Gpu,
        latent: &CudaSlice<f32>,
        axes: [usize; 3],
        origin: bool,
        tail: bool,
    ) -> Result<VideoContext> {
        self.forward_observed(g, latent, axes, origin, tail, |_, _| Ok(()))
    }

    #[doc(hidden)]
    pub fn forward_observed(
        &self,
        g: &Gpu,
        latent: &CudaSlice<f32>,
        axes: [usize; 3],
        origin: bool,
        tail: bool,
        mut observe: impl FnMut(usize, &VideoContext) -> Result<()>,
    ) -> Result<VideoContext> {
        let src = self.layout.latent_grid(axes, false)?;
        ensure!(
            latent.len() == src.words()?,
            "invalid LTX video latent geometry"
        );
        let padded = self.layout.latent_grid(axes, tail)?;
        let mut input = VideoContext::allocate(g, padded)?;
        status(
            unsafe {
                ampweave_ltx_vae_latent(
                    g.raw(),
                    g.read(latent),
                    g.read(&self.mean),
                    g.read(&self.stddev),
                    g.write(&mut input.words),
                    Grid::from_volume(src)?,
                    Grid::from_volume(padded)?,
                    src.channels.try_into()?,
                )
            },
            "LTX video latent denormalization",
        )?;
        let mut work = Work::new(g, &self.layout)?;
        let mut x = VideoContext {
            grid: DecodeGrid {
                channels: self.input.columns,
                ..padded
            },
            // The checkpoint's channel-last view projects to BF16 before adding bias.
            words: self.input.forward_rounded_bias(g, &input.words)?,
        };
        drop(input);
        let expected = self.layout.context_grid(axes, origin)?;
        observe(0, &x)?;
        for (i, stage) in self.stages.iter().enumerate() {
            let keep = (i + 1 == self.stages.len()).then_some(expected.axes[0]);
            x = stage.forward(g, x, &mut work, origin, keep)?;
            observe(i + 1, &x)?;
        }
        ensure!(x.grid == expected, "wrong LTX video context geometry");
        Ok(x)
    }
}
