//! Host-backed HY4 Engram weights with device-side projection and gating.
use super::unpack_engram;
use crate::native::{Const, Gpu, Ptr, status};
use ampweave_core::{
    hy4::{Checkpoint, engram},
    model::{Dtype, WeightArchive},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::sync::Arc;

type Bf = CudaSlice<u16>;

#[repr(C)]
struct Apply {
    residual: Ptr,
    projected: Const,
    bias: Const,
    pre_gamma: Const,
    key_norm: Const,
    query_norm: Const,
    scale: Const,
    mask: Const,
    signal: Ptr,
    rows: i32,
    width: i32,
    streams: i32,
}

unsafe extern "C" {
    fn ampweave_hy4_engram_norm(
        s: Ptr,
        x: Const,
        weight: Const,
        out: Ptr,
        rows: i32,
        heads: i32,
        width: i32,
    ) -> i32;
    fn ampweave_hy4_engram_add(s: Ptr, args: &Apply) -> i32;
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Shape {
    hidden: usize,
    streams: usize,
    heads: usize,
    width: usize,
}

impl Shape {
    fn embedding(self) -> usize {
        self.heads * self.width
    }
    fn projection(self) -> usize {
        (self.streams + 1) * self.hidden
    }
}

pub struct Engram {
    source: Arc<engram::Layer>,
    shape: Shape,
    norms: Bf,
    projection: Bf,
    bias: Bf,
    signal: Bf,
    key_norm: Bf,
    query_norm: Bf,
    stream_scale: Bf,
}

pub struct EngramWorkspace {
    shape: Shape,
    rows: usize,
    decoded: Bf,
    normalized: Bf,
    projected: CudaSlice<f32>,
    signal: Bf,
}

#[derive(Clone, Copy)]
pub struct EngramInput<'a> {
    pub start: usize,
    /// The last tokens of the same request, before this chunk.
    pub preceding: &'a [u32],
    pub tokens: &'a [u32],
}

impl Engram {
    pub fn load(g: &Gpu, checkpoint: &Checkpoint, layer: usize) -> Result<Self> {
        let source = checkpoint
            .engram
            .layers
            .get(&layer)
            .context("missing HY4 Engram table")?;
        Self::load_layer(
            g,
            &checkpoint.weights,
            &checkpoint.text,
            Arc::clone(source),
            layer,
        )
    }

    fn load_layer(
        g: &Gpu,
        weights: &WeightArchive,
        text: &ampweave_core::hy4::Text,
        source: Arc<engram::Layer>,
        layer: usize,
    ) -> Result<Self> {
        let shape = Shape {
            hidden: text.hidden_size,
            streams: text.hc_mult,
            heads: source.hash.heads(),
            width: source.table.width,
        };
        let Shape {
            hidden: h,
            streams,
            heads,
            width,
        } = shape;
        ensure!(
            (1..=16384).contains(&h)
                && (1..=8).contains(&streams)
                && (1..=112).contains(&heads)
                && (2..=8192).contains(&width)
                && width.is_multiple_of(2)
                && shape.embedding() <= 16384,
            "unsupported HY4 Engram shape"
        );
        let load = |suffix: &str, dims: &[usize]| -> Result<Vec<u16>> {
            let name = format!("model.layers.{layer}.engram_layer.{suffix}");
            weights.require(&name, Dtype::Bf16, dims)?;
            weights.read_u16(&name)
        };
        let mut norms = Vec::with_capacity(shape.embedding());
        for head in 0..heads {
            norms.extend(load(
                &format!("lookup_per_head_norms.{head}.weight"),
                &[width],
            )?);
        }
        let mut projection = load("value_proj.weight", &[h, shape.embedding()])?;
        let mut bias = load("value_proj.bias", &[h])?;
        let mut key_norm = Vec::new();
        let mut query_norm = Vec::new();
        let mut stream_scale = Vec::new();
        for s in 0..streams {
            projection.extend(load(
                &format!("key_projs.{s}.weight"),
                &[h, shape.embedding()],
            )?);
            bias.extend(load(&format!("key_projs.{s}.bias"), &[h])?);
            key_norm.extend(load(&format!("norm_key.{s}.weight"), &[h])?);
            query_norm.extend(load(&format!("norm_query.{s}.weight"), &[h])?);
            stream_scale.extend(load(&format!("unified_per_hc_scales.{s}"), &[h])?);
        }
        Ok(Self {
            source,
            shape,
            norms: g.upload(&norms)?,
            projection: g.upload(&projection)?,
            bias: g.upload(&bias)?,
            signal: g.upload(&load("unified_pre_gamma", &[h])?)?,
            key_norm: g.upload(&key_norm)?,
            query_norm: g.upload(&query_norm)?,
            stream_scale: g.upload(&stream_scale)?,
        })
    }

    pub fn workspace(&self, g: &Gpu, rows: usize) -> Result<EngramWorkspace> {
        let s = self.shape;
        ensure!(
            (1..=4096).contains(&rows) && rows * s.heads <= 65536,
            "HY4 Engram workspace exceeds lookup batch capacity"
        );
        Ok(unsafe {
            EngramWorkspace {
                shape: s,
                rows,
                decoded: g.overwritten(rows * s.embedding())?,
                normalized: g.overwritten(rows * s.embedding())?,
                projected: g.overwritten(rows * s.projection())?,
                signal: g.overwritten(rows * s.hidden)?,
            }
        })
    }

    pub fn inject(
        &self,
        g: &Gpu,
        w: &mut EngramWorkspace,
        streams: &mut Bf,
        inputs: &[EngramInput<'_>],
    ) -> Result<()> {
        self.inject_lanes(g, w, streams, inputs, &[])
    }

    pub(super) fn inject_lanes(
        &self,
        g: &Gpu,
        w: &mut EngramWorkspace,
        streams: &mut Bf,
        inputs: &[EngramInput<'_>],
        lanes: &[usize],
    ) -> Result<()> {
        let s = self.shape;
        let rows: usize = inputs.iter().map(|x| x.tokens.len()).sum();
        ensure!(
            w.shape == s
                && (1..=w.rows).contains(&rows)
                && rows <= streams.len() / (s.streams * s.hidden),
            "invalid HY4 Engram input or workspace"
        );
        let mut indices = Vec::with_capacity(rows * s.heads);
        for input in inputs {
            indices.extend(
                self.source
                    .hash
                    .select(input.preceding, input.start, input.tokens)?,
            );
        }
        let mask = indices
            .chunks_exact(s.heads)
            .map(|x| u8::from(x[0].is_some()))
            .collect::<Vec<_>>();
        if mask.iter().all(|&x| x == 0) {
            return Ok(());
        }
        let packed = g.upload(&self.source.table.gather(&indices)?)?;
        let mask = g.upload(&mask)?;
        unpack_engram(g, &packed, &mut w.decoded, s.width, rows * s.heads)?;
        status(
            unsafe {
                ampweave_hy4_engram_norm(
                    g.raw(),
                    g.read(&w.decoded),
                    g.read(&self.norms),
                    g.write(&mut w.normalized),
                    rows as i32,
                    s.heads as i32,
                    s.width as i32,
                )
            },
            "HY4 Engram lookup RMSNorm",
        )?;
        g.gemm_bf16_lanes(
            &w.normalized,
            &self.projection,
            &mut w.projected,
            (rows, s.embedding(), s.projection()),
            lanes,
        )?;
        let args = Apply {
            residual: g.write(streams),
            projected: g.read(&w.projected),
            bias: g.read(&self.bias),
            pre_gamma: g.read(&self.signal),
            key_norm: g.read(&self.key_norm),
            query_norm: g.read(&self.query_norm),
            scale: g.read(&self.stream_scale),
            mask: g.read(&mask),
            signal: g.write(&mut w.signal),
            rows: rows as i32,
            width: s.hidden as i32,
            streams: s.streams as i32,
        };
        status(
            unsafe { ampweave_hy4_engram_add(g.raw(), &args) },
            "HY4 Engram gated residual",
        )
    }
}
