//! Single-step pixel decoder for the LTX neighborhood video VAE.
use super::{
    Attention, Block, BlockTrace, Const, DeviceRope, Gpu, Grid, Linear, Norm, Ptr, Stager,
    VideoContext, Work, capture, linear, rms, status,
};
use crate::native::ltx_modulation::{
    AffineMode, Layout, ampweave_ltx_adaptive_norm, ampweave_ltx_merge_modulation,
};
use ampweave_core::{
    ltx::{VideoDecoderLayout, sinusoidal_time},
    model::WeightArchive,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::DevicePtrMut;
use std::ptr;

unsafe extern "C" {
    fn ampweave_ltx_vae_patch_pixels(
        s: Ptr,
        input: Const,
        output: Ptr,
        grid: Grid,
        patch: i32,
        channels: i32,
        first: i32,
        rows: i32,
        inverse: bool,
    ) -> i32;
    fn ampweave_qwen_image_activation(s: Ptr, x: Ptr, count: i32, gelu: i32) -> i32;
}

pub(super) fn modulate(
    g: &Gpu,
    state: &mut impl DevicePtrMut<u16>,
    width: usize,
    values: &Norm,
    [shift, scale]: [u32; 2],
) -> Result<()> {
    let rows = (state.len() / width).try_into()?;
    let layout = Layout {
        width: width.try_into()?,
        parts: 7,
        slots: 1,
        first: 0,
        stride: 1,
    };
    let data = g.write(state);
    status(
        unsafe {
            ampweave_ltx_adaptive_norm(
                g.raw(),
                data.cast_const(),
                g.read(values),
                ptr::null(),
                data,
                layout,
                rows,
                shift,
                scale,
                AffineMode::NoNorm as u32,
            )
        },
        "LTX video pixel modulation",
    )
}

fn silu(g: &Gpu, values: &mut Norm) -> Result<()> {
    status(
        unsafe {
            ampweave_qwen_image_activation(g.raw(), g.write(values), values.len().try_into()?, 0)
        },
        "LTX video timestep SiLU",
    )
}

fn shared_modulation(
    g: &Gpu,
    weights: &WeightArchive,
    stager: &mut Stager<'_>,
    layout: &VideoDecoderLayout,
) -> Result<Norm> {
    let mut scratch = unsafe { g.overwritten(1 << 20)? };
    let time = g.upload(&sinusoidal_time(&[layout.timestep_scale])?)?;
    let width = layout.timestep_width;
    let mut hidden = unsafe { g.overwritten(width)? };
    let mut embed = unsafe { g.overwritten(width)? };
    let mut shared = unsafe { g.overwritten(7 * layout.diffusion.width)? };
    linear(
        weights,
        stager,
        "decoder.t_embedder.mlp.0",
        256,
        width,
        true,
    )?
    .forward_bf16(g, &time, &mut hidden, &mut scratch, true)?;
    silu(g, &mut hidden)?;
    linear(
        weights,
        stager,
        "decoder.t_embedder.mlp.2",
        width,
        width,
        true,
    )?
    .forward_bf16(g, &hidden, &mut embed, &mut scratch, true)?;
    silu(g, &mut embed)?;
    linear(
        weights,
        stager,
        "decoder.shared_adaln.proj",
        width,
        shared.len(),
        true,
    )?
    .forward_bf16(g, &embed, &mut shared, &mut scratch, true)?;
    Ok(shared)
}

struct PixelBlock {
    body: Block,
    context: Linear,
    modulation: Norm,
}

impl PixelBlock {
    fn load(
        g: &Gpu,
        weights: &WeightArchive,
        stager: &mut Stager<'_>,
        shared: &Norm,
        index: usize,
        width: usize,
    ) -> Result<Self> {
        let name = format!("decoder.diff_blocks.{index}");
        let table = g.upload(&weights.read_u16(&format!("{name}.scale_shift_table"))?)?;
        let mut modulation = unsafe { g.overwritten(shared.len())? };
        status(
            unsafe {
                ampweave_ltx_merge_modulation(
                    g.raw(),
                    g.read(&table),
                    g.read(shared),
                    g.write(&mut modulation),
                    shared.len(),
                    shared.len(),
                )
            },
            "LTX video fixed timestep and layer modulation",
        )?;
        Ok(Self {
            body: Block::load(g, weights, &name, width, stager)?,
            context: linear(
                weights,
                stager,
                &format!("{name}.context_proj"),
                width,
                width,
                true,
            )?,
            modulation,
        })
    }

    fn condition(
        &self,
        g: &Gpu,
        context: &VideoContext,
        x: &mut VideoContext,
        w: &mut Work,
    ) -> Result<()> {
        w.add_projection(g, &self.context, &context.words, x, 65_536, None)
    }
}

pub struct VideoVaePixels {
    layout: VideoDecoderLayout,
    ingress: Linear,
    blocks: Vec<PixelBlock>,
    norm: Norm,
    egress: Linear,
}

impl VideoVaePixels {
    pub fn load(g: &Gpu, weights: &WeightArchive) -> Result<Self> {
        let layout = VideoDecoderLayout::open(weights)?;
        ensure!(
            layout.head_dim == 64,
            "the LTX neighborhood CUDA path uses 64-wide heads"
        );
        let width = layout.diffusion.width;
        let patch = layout.pixel_patch_width()?;
        let mut stager = Stager::new(g)?;
        // This checkpoint always uses t=1 and directly predicts clean pixels.
        let shared = shared_modulation(g, weights, &mut stager, &layout)?;
        let blocks = (0..layout.diffusion.blocks)
            .map(|i| PixelBlock::load(g, weights, &mut stager, &shared, i, width))
            .collect::<Result<_>>()?;
        let ingress = linear(
            weights,
            &mut stager,
            "decoder.conv_in_x_t",
            patch,
            width,
            true,
        )?;
        let norm = g.upload(&weights.read_u16("decoder.norm_out.weight")?)?;
        let egress = linear(weights, &mut stager, "decoder.conv_out", width, patch, true)?;
        Ok(Self {
            layout,
            ingress,
            blocks,
            norm,
            egress,
        })
    }

    /// Denoise explicit BF16 noise in [channel,time,height,width] order.
    /// Returns clean BF16 pixels in [time,height,width,channel] order.
    pub fn forward(&self, g: &Gpu, context: &VideoContext, noise: &Norm) -> Result<VideoContext> {
        self.forward_observed(g, context, noise, |_, _| Ok(()))
    }

    #[doc(hidden)]
    pub fn probe_block(
        &self,
        g: &Gpu,
        context: &VideoContext,
        mut x: VideoContext,
        index: usize,
    ) -> Result<BlockTrace> {
        self.layout.pixels_from_context(context.grid)?;
        ensure!(
            x.grid == context.grid
                && x.words.len() == x.grid.words()?
                && context.words.len() == x.words.len(),
            "invalid LTX pixel block operands"
        );
        let block = self.blocks.get(index).context("LTX pixel block index")?;
        let mut work = Work::for_width(g, x.grid.channels, self.layout.pixel_patch_width()?)?;
        let rotary = DeviceRope::new(g, x.grid)?;
        let kernel = std::array::from_fn(|i| self.layout.diffusion.kernel[i].min(x.grid.axes[i]));
        let mut log = Vec::new();
        capture(g, &mut Some(&mut log), "modulation", &block.modulation)?;
        block.condition(g, context, &mut x, &mut work)?;
        capture(g, &mut Some(&mut log), "conditioned", &x.words)?;
        block.body.forward(
            g,
            &mut x,
            &mut work,
            Attention {
                window: Grid::from_axes(kernel)?,
                rotary: &rotary,
                modulation: Some(&block.modulation),
            },
            Some(&mut log),
        )?;
        Ok(log)
    }

    #[doc(hidden)]
    pub fn forward_observed(
        &self,
        g: &Gpu,
        context: &VideoContext,
        noise: &Norm,
        mut observe: impl FnMut(usize, &VideoContext) -> Result<()>,
    ) -> Result<VideoContext> {
        let pixels = self.layout.pixels_from_context(context.grid)?;
        ensure!(
            context.words.len() == context.grid.words()? && noise.len() == pixels.words()?,
            "invalid LTX video pixel input geometry"
        );
        let grid = Grid::from_volume(context.grid)?;
        let rows = context.grid.rows()?;
        let width = context.grid.channels;
        let packed = self.layout.pixel_patch_width()?;
        let patch = self.layout.patch.try_into()?;
        let channels = pixels.channels.try_into()?;
        let mut w = Work::for_width(g, width, packed)?;
        let mut x = VideoContext::allocate(g, context.grid)?;
        for first in (0..rows).step_by(w.tile) {
            let count = w.tile.min(rows - first);
            let mut words = w.expanded.slice_mut(..count * packed);
            status(
                unsafe {
                    ampweave_ltx_vae_patch_pixels(
                        g.raw(),
                        g.read(noise),
                        g.write(&mut words),
                        grid,
                        patch,
                        channels,
                        first.try_into()?,
                        count.try_into()?,
                        false,
                    )
                },
                "LTX channel-first noise patching",
            )?;
            let mut input = x.words.slice_mut(first * width..(first + count) * width);
            // The reference permutes its packed channel-first view before the projection.
            self.ingress.forward_rounded_into(g, &words, &mut input)?;
        }
        observe(0, &x)?;

        let rotary = DeviceRope::new(g, x.grid)?;
        let kernel = std::array::from_fn(|i| self.layout.diffusion.kernel[i].min(x.grid.axes[i]));
        let window = Grid::from_axes(kernel)?;
        for (i, block) in self.blocks.iter().enumerate() {
            block.condition(g, context, &mut x, &mut w)?;
            let attention = Attention {
                window,
                rotary: &rotary,
                modulation: Some(&block.modulation),
            };
            block.body.forward(g, &mut x, &mut w, attention, None)?;
            observe(i + 1, &x)?;
        }

        let mut result = VideoContext::allocate(g, pixels)?;
        for first in (0..rows).step_by(w.tile) {
            let count = w.tile.min(rows - first);
            let source = x.words.slice(first * width..(first + count) * width);
            let mut norm = w.norm.slice_mut(..count * width);
            rms(
                g,
                g.read_view(&source),
                g.write(&mut norm),
                count * width,
                width,
                g.read(&self.norm),
                1e-6,
                true,
            )?;
            let mut output = w.expanded.slice_mut(..count * packed);
            self.egress
                .forward_bf16(g, &norm, &mut output, &mut w.blas, true)?;
            status(
                unsafe {
                    ampweave_ltx_vae_patch_pixels(
                        g.raw(),
                        g.read_view(&output),
                        g.write(&mut result.words),
                        grid,
                        patch,
                        channels,
                        first.try_into()?,
                        count.try_into()?,
                        true,
                    )
                },
                "LTX channel-last pixel unpacking",
            )?;
        }
        Ok(result)
    }
}
