use super::{
    Const, Gpu, Plane, Ptr, Stager, ampweave_qwen3vl_precise_attention_f32, convrot, load,
    reference_flash, status, update,
};
use ampweave_core::{model::WeightArchive, qwen3vl::VisionLayout};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;
use std::path::Path;

const PADDED_HEAD: usize = 128;

unsafe extern "C" {
    fn ampweave_qwen3vl_vision_norm(
        stream: Ptr,
        x: Const,
        w: Const,
        b: Const,
        y: Ptr,
        rows: i32,
        width: i32,
        fp32: bool,
    ) -> i32;
    fn ampweave_qwen3vl_vision_epilogue(
        stream: Ptr,
        x: Const,
        b: Const,
        y: Ptr,
        rows: i32,
        width: i32,
        mode: i32,
    ) -> i32;
    fn ampweave_qwen3vl_vision_project_f32(
        stream: Ptr,
        blas: Ptr,
        x: Const,
        w: Const,
        bias: Const,
        high: Ptr,
        low: Ptr,
        output: Ptr,
        rows: i32,
        input_width: i32,
        output_width: i32,
        tile_rows: i32,
        mode: i32,
    ) -> i32;
    fn ampweave_qwen3vl_vision_position(
        stream: Ptr,
        x: Ptr,
        table: Const,
        ids: Const,
        weights: Const,
        rows: i32,
        width: i32,
        fp32: bool,
    ) -> i32;
    fn ampweave_qwen3vl_vision_angles(
        stream: Ptr,
        coords: Const,
        inv: Const,
        out: Ptr,
        rows: i32,
        dim: i32,
    ) -> i32;
    fn ampweave_qwen3vl_vision_qkv(
        stream: Ptr,
        x: Const,
        angles: Const,
        q: Ptr,
        k: Ptr,
        v: Ptr,
        rows: i32,
        heads: i32,
        dim: i32,
        fp32: bool,
    ) -> i32;
    fn ampweave_qwen3vl_vision_attention(
        stream: Ptr,
        q: Const,
        k: Const,
        v: Const,
        out: Ptr,
        rows: i32,
        heads: i32,
        dim: i32,
    ) -> i32;
    fn ampweave_vl_trim(stream: Ptr, x: Const, out: Ptr, count: i32, dim: i32) -> i32;
    fn ampweave_qwen3vl_vision_trim_f32(
        stream: Ptr,
        x: Const,
        out: Ptr,
        count: i32,
        dim: i32,
    ) -> i32;
}

#[derive(Clone, Copy)]
#[repr(i32)]
enum Epilogue {
    Linear = 0,
    GeluTanh = 1,
    Gelu = 2,
    Convolution = 3,
}

struct Affine {
    weight: Plane,
    bias: Plane,
}

struct Block {
    norm1: Affine,
    qkv: Affine,
    output: Affine,
    norm2: Affine,
    up: Affine,
    down: Affine,
}

struct Merger {
    norm: Affine,
    up: Affine,
    down: Affine,
}

struct Scratch<T: VisionActivation> {
    projection: T::Projection,
    normalized: Plane<T>,
    update: Plane<T>,
    mlp: Plane<T>,
    qkv: Plane<T>,
    q: Plane<T>,
    k: Plane<T>,
    v: Plane<T>,
    attention: Plane<T>,
}

pub struct VisionEncoder {
    layout: VisionLayout,
    patch: Affine,
    position: Plane,
    inv_freq: CudaSlice<f32>,
    blocks: Vec<Block>,
    merger: Merger,
    deepstack: Vec<Merger>,
}

pub struct VisionOutput<T = u16> {
    pub embeddings: Plane<T>,
    pub deepstack: Vec<Plane<T>>,
    pub rows: usize,
}

struct SplitActivation {
    high: Plane,
    low: Plane,
    rows: usize,
}

trait VisionActivation: convrot::Activation + Sized {
    type Projection;

    fn buffers(
        g: &Gpu,
        rows: usize,
        max_input: usize,
        max_output: usize,
    ) -> Result<Self::Projection>;

    fn project(
        g: &Gpu,
        affine: &Affine,
        input: &Plane<Self>,
        output: &mut Plane<Self>,
        scratch: &mut Self::Projection,
        rows: usize,
        mode: Epilogue,
    ) -> Result<()>;
}

impl VisionActivation for u16 {
    type Projection = CudaSlice<f32>;

    fn buffers(g: &Gpu, _: usize, _: usize, max_output: usize) -> Result<Self::Projection> {
        unsafe { g.overwritten(max_output) }
    }

    fn project(
        g: &Gpu,
        affine: &Affine,
        input: &Plane,
        output: &mut Plane,
        scratch: &mut Self::Projection,
        rows: usize,
        mode: Epilogue,
    ) -> Result<()> {
        let n = affine.bias.len();
        let k = affine.weight.len() / n;
        g.gemm(input, &affine.weight, scratch, (rows, k, n), false, true)?;
        status(
            unsafe {
                ampweave_qwen3vl_vision_epilogue(
                    g.raw(),
                    g.read(scratch),
                    g.read(&affine.bias),
                    g.write(output),
                    rows.try_into()?,
                    n.try_into()?,
                    mode as i32,
                )
            },
            "Qwen3-VL vision projection bias and activation",
        )
    }
}

impl VisionActivation for f32 {
    type Projection = SplitActivation;

    fn buffers(g: &Gpu, rows: usize, max_input: usize, _: usize) -> Result<Self::Projection> {
        let rows = rows.min((1 << 20) / max_input);
        unsafe {
            Ok(SplitActivation {
                high: g.overwritten(rows * max_input)?,
                low: g.overwritten(rows * max_input)?,
                rows,
            })
        }
    }

    fn project(
        g: &Gpu,
        affine: &Affine,
        input: &Plane<Self>,
        output: &mut Plane<Self>,
        scratch: &mut Self::Projection,
        rows: usize,
        mode: Epilogue,
    ) -> Result<()> {
        let n = affine.bias.len();
        let k = affine.weight.len() / n;
        super::super::spans((rows, k, n), input.len(), affine.weight.len(), output.len())?;
        ensure!(
            scratch.high.len() >= scratch.rows * k,
            "short vision activation tile"
        );
        status(
            unsafe {
                ampweave_qwen3vl_vision_project_f32(
                    g.raw(),
                    g.blas,
                    g.read(input),
                    g.read(&affine.weight),
                    g.read(&affine.bias),
                    g.write(&mut scratch.high),
                    g.write(&mut scratch.low),
                    g.write(output),
                    rows.try_into()?,
                    k.try_into()?,
                    n.try_into()?,
                    scratch.rows.try_into()?,
                    mode as i32,
                )
            },
            "Qwen3-VL FP32 vision projection using BF16 weights",
        )
    }
}

impl Affine {
    fn load(
        a: &WeightArchive,
        stager: &mut Stager<'_>,
        name: &str,
        shape: &[usize],
    ) -> Result<Self> {
        Ok(Self {
            weight: load(a, stager, &format!("{name}.weight"), shape)?,
            bias: load(a, stager, &format!("{name}.bias"), &[shape[0]])?,
        })
    }

    fn norm<T: VisionActivation>(
        &self,
        g: &Gpu,
        input: &Plane<T>,
        output: &mut Plane<T>,
        rows: usize,
    ) -> Result<()> {
        status(
            unsafe {
                ampweave_qwen3vl_vision_norm(
                    g.raw(),
                    g.read(input),
                    g.read(&self.weight),
                    g.read(&self.bias),
                    g.write(output),
                    rows.try_into()?,
                    self.bias.len().try_into()?,
                    T::FP32,
                )
            },
            "Qwen3-VL vision LayerNorm",
        )
    }

    fn forward<T: VisionActivation>(
        &self,
        g: &Gpu,
        input: &Plane<T>,
        output: &mut Plane<T>,
        scratch: &mut T::Projection,
        rows: usize,
        mode: Epilogue,
    ) -> Result<()> {
        T::project(g, self, input, output, scratch, rows, mode)
    }
}

impl Merger {
    fn load(
        a: &WeightArchive,
        stager: &mut Stager<'_>,
        name: &str,
        norm: usize,
        merged: usize,
        output: usize,
    ) -> Result<Self> {
        Ok(Self {
            norm: Affine::load(a, stager, &format!("{name}.norm"), &[norm])?,
            up: Affine::load(a, stager, &format!("{name}.linear_fc1"), &[merged, merged])?,
            down: Affine::load(a, stager, &format!("{name}.linear_fc2"), &[output, merged])?,
        })
    }

    fn forward<T: VisionActivation>(
        &self,
        g: &Gpu,
        x: &Plane<T>,
        w: &mut Scratch<T>,
        rows: usize,
        merged: usize,
    ) -> Result<Plane<T>> {
        self.norm.norm(
            g,
            x,
            &mut w.normalized,
            rows * self.up.bias.len() / self.norm.bias.len(),
        )?;
        self.up.forward(
            g,
            &w.normalized,
            &mut w.mlp,
            &mut w.projection,
            rows,
            Epilogue::Gelu,
        )?;
        let mut output = unsafe { g.overwritten(rows * merged)? };
        self.down.forward(
            g,
            &w.mlp,
            &mut output,
            &mut w.projection,
            rows,
            Epilogue::Linear,
        )?;
        Ok(output)
    }
}

impl VisionEncoder {
    pub fn load(g: &Gpu, model: &Path) -> Result<Self> {
        Self::load_from(
            g,
            &WeightArchive::open(model)?,
            VisionLayout::open(model)?,
            VisionLayout::PREFIX,
        )
    }

    pub fn load_minimax_h3(g: &Gpu, weights: &WeightArchive) -> Result<Self> {
        Self::load_from(g, weights, VisionLayout::minimax_h3(), "visual")
    }

    fn load_from(g: &Gpu, a: &WeightArchive, layout: VisionLayout, p: &str) -> Result<Self> {
        ensure!(
            cfg!(target_endian = "little"),
            "Qwen3-VL loader requires little endian"
        );
        let c = layout.config();
        let mut s = Stager::new(g)?;
        let h = c.hidden;
        let i = c.intermediate;
        let merged = h * c.merge.pow(2);
        let patch = Affine::load(
            a,
            &mut s,
            &format!("{p}.patch_embed.proj"),
            &[h, c.channels, c.temporal_patch, c.patch, c.patch],
        )?;
        let position = load(
            a,
            &mut s,
            &format!("{p}.pos_embed.weight"),
            &[c.position_side.pow(2), h],
        )?;
        let mut blocks = Vec::with_capacity(c.depth);
        for index in 0..c.depth {
            let root = format!("{p}.blocks.{index}");
            let mut get =
                |key: &str, dims: &[usize]| Affine::load(a, &mut s, &format!("{root}.{key}"), dims);
            blocks.push(Block {
                norm1: get("norm1", &[h])?,
                qkv: get("attn.qkv", &[3 * h, h])?,
                output: get("attn.proj", &[h, h])?,
                norm2: get("norm2", &[h])?,
                up: get("mlp.linear_fc1", &[i, h])?,
                down: get("mlp.linear_fc2", &[h, i])?,
            });
        }
        let merger = Merger::load(a, &mut s, &format!("{p}.merger"), h, merged, c.out_hidden)?;
        let deepstack = (0..c.deepstack.len())
            .map(|n| {
                Merger::load(
                    a,
                    &mut s,
                    &format!("{p}.deepstack_merger_list.{n}"),
                    merged,
                    merged,
                    c.out_hidden,
                )
            })
            .collect::<Result<_>>()?;
        drop(s);
        let quarter = h / c.heads / 4;
        let inv_freq = g.upload(
            &(0..quarter)
                .map(|n| 1. / c.theta.powf(n as f32 / quarter as f32))
                .collect::<Vec<_>>(),
        )?;
        Ok(Self {
            layout,
            patch,
            position,
            inv_freq,
            blocks,
            merger,
            deepstack,
        })
    }

    pub fn layout(&self) -> &VisionLayout {
        &self.layout
    }

    /// Frames share projection launches, but bidirectional attention stays
    /// within each frame's own packed patch interval.
    pub fn encode(&self, g: &Gpu, patches: &Plane, grids: &[[usize; 3]]) -> Result<VisionOutput> {
        self.encode_observed(g, patches, grids, |_, _, _, _| Ok(()))
    }

    #[doc(hidden)]
    pub fn encode_observed(
        &self,
        g: &Gpu,
        patches: &Plane,
        grids: &[[usize; 3]],
        observe: impl FnMut(Option<usize>, &str, &Plane, usize) -> Result<()>,
    ) -> Result<VisionOutput> {
        self.run(g, patches, grids, observe)
    }

    /// Keep the MiniMax H3 image and video conditioning in FP32 on the GPU.
    pub fn encode_minimax_h3(
        &self,
        g: &Gpu,
        patches: &Plane<f32>,
        grids: &[[usize; 3]],
    ) -> Result<VisionOutput<f32>> {
        self.run(g, patches, grids, |_, _, _, _| Ok(()))
    }

    #[doc(hidden)]
    pub fn encode_minimax_h3_observed(
        &self,
        g: &Gpu,
        patches: &Plane<f32>,
        grids: &[[usize; 3]],
        observe: impl FnMut(Option<usize>, &str, &Plane<f32>, usize) -> Result<()>,
    ) -> Result<VisionOutput<f32>> {
        self.run(g, patches, grids, observe)
    }

    fn run<T: VisionActivation>(
        &self,
        g: &Gpu,
        patches: &Plane<T>,
        grids: &[[usize; 3]],
        mut observe: impl FnMut(Option<usize>, &str, &Plane<T>, usize) -> Result<()>,
    ) -> Result<VisionOutput<T>> {
        let c = self.layout.config();
        let plan = self.layout.plan(grids)?;
        let rows = plan.coordinates().len();
        ensure!(
            patches.len() == rows * self.layout.patch_width(),
            "Qwen3-VL vision patch span does not match its grid"
        );
        let (h, dim) = (c.hidden, c.hidden / c.heads);
        let padded = rows * c.heads * PADDED_HEAD;
        let merged = plan.output_rows();
        let mut x = unsafe { g.overwritten(rows * h)? };
        let mut w = unsafe {
            Scratch::<T> {
                projection: T::buffers(
                    g,
                    rows,
                    (h * c.merge.pow(2))
                        .max(c.intermediate)
                        .max(self.layout.patch_width()),
                    (rows * (3 * h).max(c.intermediate)).max(merged * c.out_hidden),
                )?,
                normalized: g.overwritten(rows * h)?,
                update: g.overwritten(rows * h)?,
                mlp: g.overwritten(rows * c.intermediate.max(h))?,
                qkv: g.overwritten(rows * h * 3)?,
                q: g.overwritten(padded)?,
                k: g.overwritten(padded)?,
                v: g.overwritten(padded)?,
                attention: g.overwritten(padded)?,
            }
        };
        self.patch.forward(
            g,
            patches,
            &mut x,
            &mut w.projection,
            rows,
            Epilogue::Convolution,
        )?;
        observe(None, "patch", &x, h)?;
        let (ids, coefficients) = plan.interpolation();
        let ids = g.upload(ids.as_flattened())?;
        let weights = g.upload(coefficients.as_flattened())?;
        let coords = g.upload(plan.coordinates().as_flattened())?;
        let mut angles: CudaSlice<f32> = unsafe { g.overwritten(rows * dim)? };
        status(
            unsafe {
                ampweave_qwen3vl_vision_position(
                    g.raw(),
                    g.write(&mut x),
                    g.read(&self.position),
                    g.read(&ids),
                    g.read(&weights),
                    rows as i32,
                    h as i32,
                    T::FP32,
                )
            },
            "Qwen3-VL learned position interpolation",
        )?;
        observe(None, "position", &x, h)?;
        status(
            unsafe {
                ampweave_qwen3vl_vision_angles(
                    g.raw(),
                    g.read(&coords),
                    g.read(&self.inv_freq),
                    g.write(&mut angles),
                    rows as i32,
                    dim as i32,
                )
            },
            "Qwen3-VL vision axial rotary",
        )?;
        let mut flash = if T::FP32 {
            None
        } else {
            reference_flash::workspace(g, rows, c.heads)?
        };
        let mut deepstack = Vec::with_capacity(self.deepstack.len());
        for (layer, block) in self.blocks.iter().enumerate() {
            block.norm1.norm(g, &x, &mut w.normalized, rows)?;
            if layer == 0 {
                observe(Some(layer), "norm1", &w.normalized, h)?;
            }
            block.qkv.forward(
                g,
                &w.normalized,
                &mut w.qkv,
                &mut w.projection,
                rows,
                Epilogue::Linear,
            )?;
            if layer == 0 {
                observe(Some(layer), "qkv", &w.qkv, 3 * h)?;
            }
            status(
                unsafe {
                    ampweave_qwen3vl_vision_qkv(
                        g.raw(),
                        g.read(&w.qkv),
                        g.read(&angles),
                        g.write(&mut w.q),
                        g.write(&mut w.k),
                        g.write(&mut w.v),
                        rows as i32,
                        c.heads as i32,
                        dim as i32,
                        T::FP32,
                    )
                },
                "Qwen3-VL vision rotary and head packing",
            )?;
            for frame in plan.frames() {
                let off = frame.start * c.heads * PADDED_HEAD * size_of::<T>();
                let (q, k, v, out) = (
                    g.read(&w.q).wrapping_byte_add(off),
                    g.read(&w.k).wrapping_byte_add(off),
                    g.read(&w.v).wrapping_byte_add(off),
                    g.write(&mut w.attention).wrapping_byte_add(off),
                );
                if matches!(dim, 72 | 128)
                    && let Some(lse) = &mut flash
                {
                    reference_flash::forward(
                        g,
                        (q, k, v, out),
                        (
                            (frame.len(), frame.len()),
                            (c.heads, c.heads),
                            (dim, PADDED_HEAD),
                        ),
                        false,
                        lse,
                    )?;
                    continue;
                }
                status(
                    unsafe {
                        if T::FP32 {
                            ampweave_qwen3vl_precise_attention_f32(
                                g.raw(),
                                q,
                                k,
                                v,
                                out,
                                frame.len() as i32,
                                c.heads as i32,
                                c.heads as i32,
                                dim as i32,
                                0,
                            )
                        } else {
                            ampweave_qwen3vl_vision_attention(
                                g.raw(),
                                q,
                                k,
                                v,
                                out,
                                frame.len() as i32,
                                c.heads as i32,
                                dim as i32,
                            )
                        }
                    },
                    "Qwen3-VL frame attention",
                )?;
            }
            status(
                unsafe {
                    let x = g.read(&w.attention);
                    let out = g.write(&mut w.normalized);
                    let count = (rows * h).try_into()?;
                    if T::FP32 {
                        ampweave_qwen3vl_vision_trim_f32(g.raw(), x, out, count, dim as i32)
                    } else {
                        ampweave_vl_trim(g.raw(), x, out, count, dim as i32)
                    }
                },
                "Qwen3-VL vision head trimming",
            )?;
            if layer == 0 {
                observe(Some(layer), "attn", &w.normalized, h)?;
            }
            block.output.forward(
                g,
                &w.normalized,
                &mut w.update,
                &mut w.projection,
                rows,
                Epilogue::Linear,
            )?;
            if layer == 0 {
                observe(Some(layer), "attn_proj", &w.update, h)?;
            }
            update(g, &mut x, &w.update, false)?;
            block.norm2.norm(g, &x, &mut w.normalized, rows)?;
            if layer == 0 {
                observe(Some(layer), "norm2", &w.normalized, h)?;
            }
            block.up.forward(
                g,
                &w.normalized,
                &mut w.mlp,
                &mut w.projection,
                rows,
                Epilogue::GeluTanh,
            )?;
            if layer == 0 {
                observe(Some(layer), "gelu", &w.mlp, c.intermediate)?;
            }
            block.down.forward(
                g,
                &w.mlp,
                &mut w.update,
                &mut w.projection,
                rows,
                Epilogue::Linear,
            )?;
            if layer == 0 {
                observe(Some(layer), "mlp", &w.update, h)?;
            }
            update(g, &mut x, &w.update, false)?;
            observe(Some(layer), "block", &x, h)?;
            let index = deepstack.len();
            if c.deepstack.get(index) == Some(&layer) {
                deepstack.push(self.deepstack[index].forward(
                    g,
                    &x,
                    &mut w,
                    merged,
                    c.out_hidden,
                )?);
            }
        }
        let embeddings = self.merger.forward(g, &x, &mut w, merged, c.out_hidden)?;
        Ok(VisionOutput {
            embeddings,
            deepstack,
            rows: merged,
        })
    }
}
