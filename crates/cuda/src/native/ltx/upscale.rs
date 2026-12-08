//! GPU latent upscaling between the two LTX sampling passes.
mod dnn;

use super::{Const, Gpu, Ptr, status};
use crate::native::inkling::loader::Stager;
use ampweave_core::{
    ltx::{DecodeGrid, LatentUpscalerLayout},
    model::{Dtype, WeightArchive},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use dnn::{Cudnn, Plan};
use half::bf16;
use std::{mem::swap, ptr};

unsafe extern "C" {
    fn ampweave_ltx_upscale_ingress(
        s: Ptr,
        input: Const,
        mean: Const,
        deviation: Const,
        out: Ptr,
        rows: usize,
        words: usize,
    ) -> i32;
    fn ampweave_ltx_upscale_egress(
        s: Ptr,
        input: Const,
        mean: Const,
        deviation: Const,
        out: Ptr,
        rows: usize,
        words: usize,
    ) -> i32;
    fn ampweave_ltx_upscale_add_bias(s: Ptr, x: Ptr, bias: Const, rows: usize, words: usize)
    -> i32;
    fn ampweave_ltx_upscale_batch_frames(
        s: Ptr,
        x: Const,
        out: Ptr,
        plane: usize,
        t: i32,
        width: i32,
        words: usize,
    ) -> i32;
    fn ampweave_ltx_upscale_shuffle(
        s: Ptr,
        x: Const,
        bias: Const,
        out: Ptr,
        t: usize,
        h: usize,
        w: usize,
        width: usize,
        words: usize,
    ) -> i32;
    fn ampweave_ltx_upscale_norm(
        s: Ptr,
        x: Ptr,
        scale: Const,
        bias: Const,
        skip: Const,
        parts: Ptr,
        moments: Ptr,
        rows: usize,
        width: i32,
    ) -> i32;
}

fn span(rows: usize, width: usize) -> Result<usize> {
    rows.checked_mul(width)
        .context("LTX upscaler span overflow")
}

fn upload(
    weights: &WeightArchive,
    stager: &mut Stager<'_>,
    name: &str,
    words: usize,
) -> Result<CudaSlice<u16>> {
    stager.upload(&mut weights.open_tensor(name)?, span(words, 2)?, |_| Ok(()))
}

struct Conv {
    weight: CudaSlice<u16>,
    bias: CudaSlice<u16>,
    input: usize,
    output: usize,
    spatial: bool,
}

impl Conv {
    fn load(
        weights: &WeightArchive,
        stager: &mut Stager<'_>,
        name: &str,
        input: usize,
        output: usize,
        spatial: bool,
    ) -> Result<Self> {
        let n = span(span(input, output)?, if spatial { 9 } else { 27 })?;
        Ok(Self {
            weight: upload(weights, stager, &format!("{name}.weight"), n)?,
            bias: upload(weights, stager, &format!("{name}.bias"), output)?,
            input,
            output,
            spatial,
        })
    }

    fn plan<'a>(&self, dnn: &'a Cudnn, axes: [usize; 3], free: usize) -> Result<Plan<'a>> {
        let [t, h, w] = axes;
        let (t, h, w) = (t.try_into()?, h.try_into()?, w.try_into()?);
        let (input, output) = (self.input.try_into()?, self.output.try_into()?);
        if self.spatial {
            dnn.plan(
                &[t, input, h, w],
                &[output, input, 3, 3],
                &[t, output, h, w],
                free,
            )
        } else {
            dnn.plan(
                &[1, input, t, h, w],
                &[output, input, 3, 3, 3],
                &[1, output, t, h, w],
                free,
            )
        }
    }

    fn run(
        &self,
        g: &Gpu,
        plan: &Plan<'_>,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<u16>,
        work: &mut CudaSlice<u8>,
    ) -> Result<()> {
        let workspace = if plan.workspace > 0 {
            g.write(work)
        } else {
            ptr::null_mut()
        };
        plan.run(g.read(x), g.read(&self.weight), g.write(out), workspace)
    }

    fn forward(
        &self,
        g: &Gpu,
        plan: &Plan<'_>,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<u16>,
        work: &mut CudaSlice<u8>,
        rows: usize,
    ) -> Result<()> {
        self.run(g, plan, x, out, work)?;
        status(
            unsafe {
                ampweave_ltx_upscale_add_bias(
                    g.raw(),
                    g.write(out),
                    g.read(&self.bias),
                    rows,
                    span(rows, self.output)?,
                )
            },
            "LTX upscaler convolution bias",
        )
    }
}

struct Norm {
    scale: CudaSlice<u16>,
    bias: CudaSlice<u16>,
}

struct GroupStats {
    parts: CudaSlice<f32>,
    moments: CudaSlice<f32>,
}

impl GroupStats {
    fn new(g: &Gpu) -> Result<Self> {
        let groups = LatentUpscalerLayout::GROUPS;
        Ok(Self {
            parts: unsafe { g.overwritten(groups * 16 * 3)? },
            moments: unsafe { g.overwritten(groups * 2)? },
        })
    }
}

impl Norm {
    fn load(
        weights: &WeightArchive,
        stager: &mut Stager<'_>,
        name: &str,
        width: usize,
    ) -> Result<Self> {
        Ok(Self {
            scale: upload(weights, stager, &format!("{name}.weight"), width)?,
            bias: upload(weights, stager, &format!("{name}.bias"), width)?,
        })
    }

    fn activate(
        &self,
        g: &Gpu,
        scratch: &mut GroupStats,
        grid: DecodeGrid,
        x: &mut CudaSlice<u16>,
        skip: Option<&CudaSlice<u16>>,
    ) -> Result<()> {
        status(
            unsafe {
                ampweave_ltx_upscale_norm(
                    g.raw(),
                    g.write(x),
                    g.read(&self.scale),
                    g.read(&self.bias),
                    skip.map_or(ptr::null(), |s| g.read(s)),
                    g.write(&mut scratch.parts),
                    g.write(&mut scratch.moments),
                    grid.rows()?,
                    grid.channels.try_into()?,
                )
            },
            "LTX upscaler group norm and activation",
        )
    }
}

pub struct LatentUpscaler {
    layout: LatentUpscalerLayout,
    dnn: Cudnn,
    input: Conv,
    input_norm: Norm,
    stages: [Vec<[(Conv, Norm); 2]>; 2],
    shuffle: Conv,
    output: Conv,
    mean: CudaSlice<u16>,
    deviation: CudaSlice<u16>,
}

impl LatentUpscaler {
    pub fn load(g: &Gpu, weights: &WeightArchive, video_vae: &WeightArchive) -> Result<Self> {
        let layout = LatentUpscalerLayout::open(weights)?;
        let dnn = Cudnn::open(g)?;
        let (hidden, channels) = (layout.hidden, layout.latent_channels);
        let statistics = |key: &str, valid: fn(f32) -> bool| -> Result<_> {
            let key = format!("per_channel_statistics.{key}");
            video_vae.require(&key, Dtype::Bf16, &[channels])?;
            let stats = video_vae.read_u16(&key)?;
            ensure!(
                stats.iter().all(|&v| valid(bf16::from_bits(v).to_f32())),
                "invalid LTX video channel statistics"
            );
            g.upload(&stats)
        };
        let mean = statistics("mean-of-means", f32::is_finite)?;
        let deviation = statistics("std-of-means", |v| v.is_finite() && v > 0.)?;
        let mut stager = Stager::new(g)?;
        let input = Conv::load(
            weights,
            &mut stager,
            "initial_conv",
            channels,
            hidden,
            false,
        )?;
        let input_norm = Norm::load(weights, &mut stager, "initial_norm", hidden)?;
        let mut stage = |name: &str| -> Result<_> {
            (0..layout.blocks)
                .map(|block| {
                    let root = format!("{name}.{block}");
                    let mut load = |branch: usize| -> Result<_> {
                        Ok((
                            Conv::load(
                                weights,
                                &mut stager,
                                &format!("{root}.conv{branch}"),
                                hidden,
                                hidden,
                                false,
                            )?,
                            Norm::load(
                                weights,
                                &mut stager,
                                &format!("{root}.norm{branch}"),
                                hidden,
                            )?,
                        ))
                    };
                    Ok([load(1)?, load(2)?])
                })
                .collect::<Result<Vec<_>>>()
        };
        let stages = [stage("res_blocks")?, stage("post_upsample_res_blocks")?];
        let shuffle = Conv::load(
            weights,
            &mut stager,
            "upsampler.0",
            hidden,
            span(hidden, 4)?,
            true,
        )?;
        let output = Conv::load(weights, &mut stager, "final_conv", hidden, channels, false)?;
        g.synchronize()?;
        Ok(Self {
            layout,
            dnn,
            input,
            input_norm,
            stages,
            shuffle,
            output,
            mean,
            deviation,
        })
    }

    pub fn layout(&self) -> &LatentUpscalerLayout {
        &self.layout
    }

    /// Expand channel-first, normalized FP32 latents without changing the time axis.
    pub fn forward(
        &self,
        g: &Gpu,
        input: &CudaSlice<f32>,
        axes: [usize; 3],
    ) -> Result<CudaSlice<f32>> {
        self.forward_observed(g, input, axes, |_, _, _| Ok(()))
    }

    /// Observe channel-first BF16 spans at the major boundaries.
    #[doc(hidden)]
    pub fn forward_observed(
        &self,
        g: &Gpu,
        input: &CudaSlice<f32>,
        axes: [usize; 3],
        mut observe: impl FnMut(&'static str, DecodeGrid, &CudaSlice<u16>) -> Result<()>,
    ) -> Result<CudaSlice<f32>> {
        self.dnn.bind(g)?;
        let channels = self.layout.latent_channels;
        let src = DecodeGrid { axes, channels };
        let dst = self.layout.output(axes)?;
        ensure!(
            input.len() == src.words()?,
            "invalid LTX upscaler input span"
        );
        let low = DecodeGrid {
            axes,
            channels: self.layout.hidden,
        };
        let high = DecodeGrid {
            axes: dst.axes,
            ..low
        };
        let size = high.words()?.max(dst.words()?);
        let mut state = unsafe { g.overwritten(size)? };
        let mut next = unsafe { g.overwritten(size)? };
        let mut branch = unsafe { g.overwritten(high.words()?)? };
        let mut bf = unsafe { g.overwritten(src.words()?)? };
        let mut normalized = unsafe { g.overwritten(dst.words()?)? };
        let mut stats = GroupStats::new(g)?;

        let (free, _) = g.memory()?;
        let in_plan = self.input.plan(&self.dnn, low.axes, free)?;
        let pre = self.stages[0][0][0].0.plan(&self.dnn, low.axes, free)?;
        let scale = self.shuffle.plan(&self.dnn, low.axes, free)?;
        let post = self.stages[1][0][0].0.plan(&self.dnn, high.axes, free)?;
        let out_plan = self.output.plan(&self.dnn, high.axes, free)?;
        let bytes = [&in_plan, &pre, &scale, &post, &out_plan]
            .into_iter()
            .map(|p| p.workspace)
            .max()
            .unwrap_or(0);
        let mut work = unsafe { g.overwritten(bytes.max(1)) }
            .with_context(|| format!("allocate {bytes} bytes of LTX cuDNN workspace"))?;

        status(
            unsafe {
                ampweave_ltx_upscale_ingress(
                    g.raw(),
                    g.read(input),
                    g.read(&self.mean),
                    g.read(&self.deviation),
                    g.write(&mut bf),
                    src.rows()?,
                    src.words()?,
                )
            },
            "LTX upscaler denormalization",
        )?;
        observe("input", src, &bf)?;
        self.input
            .forward(g, &in_plan, &bf, &mut state, &mut work, low.rows()?)?;
        drop(bf);
        self.input_norm
            .activate(g, &mut stats, low, &mut state, None)?;
        observe("initial", low, &state)?;

        for (i, (grid, plan)) in [(low, &pre), (high, &post)].into_iter().enumerate() {
            if i == 1 {
                let [t, h, w] = low.axes;
                status(
                    unsafe {
                        ampweave_ltx_upscale_batch_frames(
                            g.raw(),
                            g.read(&state),
                            g.write(&mut branch),
                            span(h, w)?,
                            t.try_into()?,
                            low.channels.try_into()?,
                            low.words()?,
                        )
                    },
                    "batch LTX upscaler frames",
                )?;
                self.shuffle.run(g, &scale, &branch, &mut next, &mut work)?;
                status(
                    unsafe {
                        ampweave_ltx_upscale_shuffle(
                            g.raw(),
                            g.read(&next),
                            g.read(&self.shuffle.bias),
                            g.write(&mut state),
                            t,
                            h,
                            w,
                            self.shuffle.output,
                            high.words()?,
                        )
                    },
                    "shuffle LTX upscaler pixels",
                )?;
                observe("shuffle", high, &state)?;
            }
            let rows = grid.rows()?;
            for [(first, norm1), (second, norm2)] in &self.stages[i] {
                first.forward(g, plan, &state, &mut branch, &mut work, rows)?;
                norm1.activate(g, &mut stats, grid, &mut branch, None)?;
                second.forward(g, plan, &branch, &mut next, &mut work, rows)?;
                norm2.activate(g, &mut stats, grid, &mut next, Some(&state))?;
                swap(&mut state, &mut next);
            }
            observe(if i == 0 { "pre" } else { "post" }, grid, &state)?;
        }

        self.output
            .forward(g, &out_plan, &state, &mut next, &mut work, dst.rows()?)?;
        observe("output", dst, &next)?;
        status(
            unsafe {
                ampweave_ltx_upscale_egress(
                    g.raw(),
                    g.read(&next),
                    g.read(&self.mean),
                    g.read(&self.deviation),
                    g.write(&mut normalized),
                    dst.rows()?,
                    dst.words()?,
                )
            },
            "LTX upscaler normalization",
        )?;
        Ok(normalized)
    }
}
