use super::{Const, Gpu, Linear, Ptr, status};
use crate::native::split_rope::DeviceSplitRope;
use ampweave_core::{
    ltx::Checkpoint,
    model::{Dtype, WeightArchive},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use std::ptr;

unsafe extern "C" {
    fn ampweave_ltx_rms(
        stream: Ptr,
        input: Const,
        weight: Const,
        output: Ptr,
        rows: u32,
        width: u32,
        eps: f32,
        single_round: bool,
    ) -> i32;
    fn ampweave_ltx_head_gate(stream: Ptr, out: Ptr, logits: Const, n: usize, dim: u32) -> i32;
    fn ampweave_ltx_add(stream: Ptr, state: Ptr, update: Const, n: usize) -> i32;
    fn ampweave_ltx_attention(
        stream: Ptr,
        q: Const,
        k: Const,
        v: Const,
        out: Ptr,
        rows: i32,
        keys: i32,
        heads: i32,
        dim: i32,
        bias: Const,
        mode: u32,
        first: u32,
        end: u32,
    ) -> i32;
    fn ampweave_ltx_short_attention(
        stream: Ptr,
        q: Const,
        k: Const,
        v: Const,
        out: Ptr,
        rows: i32,
        keys: i32,
        heads: i32,
        dim: i32,
        bias: Const,
        mode: u32,
        first: u32,
        end: u32,
    ) -> i32;
}

/// Additive logits, in natural log units, shared by all attention heads.
#[derive(Clone, Copy, Default)]
pub enum AttentionBias<'a> {
    #[default]
    None,
    Keys(&'a CudaSlice<f32>),
    Matrix(&'a CudaSlice<f32>),
    Guide {
        first: usize,
        log_weights: &'a CudaSlice<f32>,
    },
}

impl AttentionBias<'_> {
    fn device(self, g: &Gpu, rows: usize, keys: usize) -> Result<(Const, u32, u32, u32)> {
        Ok(match self {
            Self::None => (ptr::null(), 0, 0, 0),
            Self::Keys(values) => {
                ensure!(values.len() == keys, "LTX attention key bias length");
                (g.read(values), 1, 0, 0)
            }
            Self::Matrix(values) => {
                ensure!(
                    rows.checked_mul(keys) == Some(values.len()),
                    "LTX attention bias shape"
                );
                (g.read(values), 2, 0, 0)
            }
            Self::Guide { first, log_weights } => {
                let end = first
                    .checked_add(log_weights.len())
                    .context("LTX guide range overflow")?;
                ensure!(
                    rows == keys && end <= rows && end > first,
                    "invalid LTX guide range"
                );
                (g.read(log_weights), 3, first.try_into()?, end.try_into()?)
            }
        })
    }
}

#[expect(clippy::too_many_arguments)]
pub(super) fn rms(
    g: &Gpu,
    src: Const,
    dst: Ptr,
    len: usize,
    width: usize,
    weight: Const,
    eps: f32,
    single_round: bool,
) -> Result<()> {
    ensure!(
        width > 0 && len > 0 && len.is_multiple_of(width),
        "invalid LTX RMS span"
    );
    status(
        unsafe {
            ampweave_ltx_rms(
                g.raw(),
                src,
                weight,
                dst,
                (len / width).try_into()?,
                width.try_into()?,
                eps,
                single_round,
            )
        },
        "LTX row RMS",
    )
}

pub(super) fn normalized(g: &Gpu, input: &CudaSlice<u16>, width: usize) -> Result<CudaSlice<u16>> {
    let mut output = unsafe { g.overwritten(input.len())? };
    rms(
        g,
        g.read(input),
        g.write(&mut output),
        input.len(),
        width,
        ptr::null(),
        1e-6,
        true,
    )?;
    Ok(output)
}

pub(super) fn add(
    g: &Gpu,
    state: &mut impl DevicePtrMut<u16>,
    update: &impl DevicePtr<u16>,
) -> Result<()> {
    ensure!(state.len() == update.len(), "invalid LTX residual span");
    status(
        unsafe { ampweave_ltx_add(g.raw(), g.write(state), g.read_view(update), update.len()) },
        "LTX residual",
    )
}

pub(super) struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    gate: Option<Linear>,
    q_norm: CudaSlice<u16>,
    k_norm: CudaSlice<u16>,
    heads: usize,
    dim: usize,
    denoiser_precision: bool,
    pub(super) wide_bias: bool,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Routing<'a> {
    pub rotary: Option<(&'a DeviceSplitRope, &'a DeviceSplitRope)>,
    pub bias: AttentionBias<'a>,
    pub value_only: bool,
}

impl Attention {
    #[expect(clippy::too_many_arguments)]
    pub(super) fn load(
        g: &Gpu,
        pack: &Checkpoint,
        layer: usize,
        branch: &str,
        query_width: usize,
        key_width: usize,
        heads: usize,
        dim: usize,
    ) -> Result<Self> {
        let name = format!("transformer_blocks.{layer}.{branch}");
        let mut attn = Self::load_named(
            g,
            &pack.denoiser,
            &name,
            (query_width, key_width),
            (heads, dim),
            pack.gated_attention,
        )?;
        attn.denoiser_precision = true;
        attn.wide_bias = true;
        Ok(attn)
    }

    pub(super) fn load_named(
        g: &Gpu,
        weights: &WeightArchive,
        name: &str,
        (query_width, key_width): (usize, usize),
        (heads, dim): (usize, usize),
        gated: bool,
    ) -> Result<Self> {
        ensure!(
            heads > 0 && matches!(dim, 64 | 128),
            "unsupported LTX attention head geometry"
        );
        let width = heads
            .checked_mul(dim)
            .context("LTX attention width overflow")?;
        let linear = |suffix: &str, input, output| {
            Linear::load(g, weights, &format!("{name}.{suffix}"), input, output, true)
        };
        let norm = |suffix| {
            let key = format!("model.diffusion_model.{name}.{suffix}_norm.weight");
            weights.require(&key, Dtype::Bf16, &[width])?;
            g.upload(&weights.read_u16(&key)?)
        };
        Ok(Self {
            q: linear("to_q", query_width, width)?,
            k: linear("to_k", key_width, width)?,
            v: linear("to_v", key_width, width)?,
            out: linear("to_out.0", width, query_width)?,
            gate: gated
                .then(|| linear("to_gate_logits", query_width, heads))
                .transpose()?,
            q_norm: norm("q")?,
            k_norm: norm("k")?,
            heads,
            dim,
            denoiser_precision: false,
            wide_bias: false,
        })
    }

    fn projection_tile(&self, g: &Gpu, rows: usize) -> Result<CudaSlice<f32>> {
        let width = self.q.columns.max(self.out.columns);
        // Keep bias in the FP32 epilogue while bounding the temporary on large clips.
        let words = rows
            .min(1024)
            .checked_mul(width)
            .context("LTX attention projection tile")?;
        unsafe { g.overwritten(words) }
    }

    pub(super) fn compare_value(
        &self,
        g: &Gpu,
        input: &CudaSlice<u16>,
        scratch: &mut CudaSlice<u8>,
    ) -> Result<[CudaSlice<u16>; 2]> {
        let mut partial = self.projection_tile(g, self.v.rows(input.len())?)?;
        Ok([
            self.v.forward(g, input, scratch)?,
            self.v.forward_wide(g, input, &mut partial)?,
        ])
    }

    pub(super) fn forward(
        &self,
        g: &Gpu,
        query: &CudaSlice<u16>,
        context: Option<&CudaSlice<u16>>,
        route: Routing<'_>,
        scratch: &mut CudaSlice<u8>,
    ) -> Result<CudaSlice<u16>> {
        let source = context.unwrap_or(query);
        let rows = self.q.rows(query.len())?;
        let keys = self.k.rows(source.len())?;
        let mut tile = self
            .wide_bias
            .then(|| self.projection_tile(g, rows.max(keys)))
            .transpose()?;
        let mut project = |layer: &Linear, x: &CudaSlice<u16>| match &mut tile {
            Some(partial) => layer.forward_wide(g, x, partial),
            None => layer.forward(g, x, scratch),
        };
        let mut out = if route.value_only {
            ensure!(
                context.is_none(),
                "LTX value-only guidance requires self attention"
            );
            project(&self.v, source)?
        } else {
            let mut q = project(&self.q, query)?;
            let mut k = project(&self.k, source)?;
            let v = project(&self.v, source)?;
            for (x, scale) in [(&mut q, &self.q_norm), (&mut k, &self.k_norm)] {
                let buf = g.write(x);
                rms(
                    g,
                    buf.cast_const(),
                    buf,
                    x.len(),
                    self.q.columns,
                    g.read(scale),
                    1e-5,
                    self.denoiser_precision,
                )?;
            }
            if let Some((q_rope, k_rope)) = route.rotary {
                q_rope.apply(g, 0, &mut q)?;
                k_rope.apply(g, 0, &mut k)?;
            }
            let (bias, mode, first, end) = route.bias.device(g, rows, keys)?;
            let mut out = unsafe { g.overwritten(q.len())? };
            let kernel = if self.denoiser_precision && keys <= 32 {
                ampweave_ltx_short_attention
            } else {
                ampweave_ltx_attention
            };
            status(
                unsafe {
                    kernel(
                        g.raw(),
                        g.read(&q),
                        g.read(&k),
                        g.read(&v),
                        g.write(&mut out),
                        rows.try_into()?,
                        keys.try_into()?,
                        self.heads.try_into()?,
                        self.dim.try_into()?,
                        bias,
                        mode,
                        first,
                        end,
                    )
                },
                "LTX memory efficient BF16 attention",
            )?;
            out
        };
        if let Some(gate) = &self.gate {
            let logits = project(gate, query)?;
            status(
                unsafe {
                    ampweave_ltx_head_gate(
                        g.raw(),
                        g.write(&mut out),
                        g.read(&logits),
                        out.len(),
                        self.dim.try_into()?,
                    )
                },
                "LTX attention head gates",
            )?;
        }
        project(&self.out, &out)
    }
}
