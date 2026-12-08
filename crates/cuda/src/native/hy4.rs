//! HY4's BF16 stream stacks with FP32 hyperconnection weights and gates.
use super::{Const, Gpu, Ptr, status};
use ampweave_core::{
    hy4::Text,
    model::{Dtype, WeightArchive},
};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;

mod attention;
mod dense;
pub mod draft;
mod edge;
mod engram;
mod experts;
mod index;
mod latent;
mod layer;
pub mod pipeline;
pub mod serving;
mod sliding;
pub use attention::{
    AttentionBatch, AttentionWeights, AttentionWorkspace, DraftRecall, DraftSpan, Projected,
    Q8Cache,
};
pub use dense::{DenseMlp, DenseWorkspace};
pub use edge::{Embedding, Head};
pub use engram::{Engram, EngramInput, EngramWorkspace};
pub use experts::{ExpertWorkspace, Experts};
pub use index::{
    CompressedCache, CompressedIndexer, IndexWorkspace, IndexedSelection, PreparedIndex,
    StagedIndex, UploadedIndex,
};
pub use latent::{LatentMlp, LatentWorkspace, RoutedTokens};
pub use layer::{
    DecoderAttention, DecoderCache, DecoderInput, DecoderLayer, DecoderWorkspace, StagedLayer,
};
pub use sliding::{SlidingBatch, SlidingCache, StagedSliding, UploadedSliding};

#[repr(C)]
struct Call {
    input: Const,
    weight: Const,
    base: Const,
    scale: Const,
    partial: Ptr,
    mixed: Ptr,
    post: Ptr,
    rows: i32,
    width: i32,
    streams: i32,
    gates: i32,
    norm_eps: f32,
    gate_eps: f32,
    magnitude: f32,
}

unsafe extern "C" {
    fn ampweave_hy4_ihc_read(stream: Ptr, call: *const Call) -> i32;
    fn ampweave_hy4_ihc_write(
        stream: Ptr,
        streams: Ptr,
        branch: Const,
        post: Const,
        rows: i32,
        width: i32,
        count: i32,
    ) -> i32;
    fn ampweave_hy4_unpack_engram(
        stream: Ptr,
        source: Const,
        dest: Ptr,
        width: i32,
        rows: i32,
    ) -> i32;
}

const TILE: usize = 1024;

#[derive(Clone, Copy)]
pub enum Site {
    Attention(usize),
    Mlp(usize),
    Head,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Shape {
    width: usize,
    streams: usize,
    gates: usize,
}

pub struct Mixer {
    shape: Shape,
    weight: CudaSlice<f32>,
    scale: CudaSlice<f32>,
    base: CudaSlice<f32>,
    norm_eps: f32,
    gate_eps: f32,
    magnitude: f32,
}

pub struct Workspace {
    shape: Shape,
    partial: CudaSlice<f32>,
    post: CudaSlice<f32>,
    mixed: CudaSlice<u16>,
    pending: Option<usize>,
}

impl Mixer {
    pub fn load(gpu: &Gpu, a: &WeightArchive, t: &Text, site: Site) -> Result<Self> {
        let (prefix, write) = match site {
            Site::Attention(i) => (format!("model.layers.{i}.hc_attn_layer.hc_pre.hc_"), true),
            Site::Mlp(i) => (format!("model.layers.{i}.hc_mlp_layer.hc_pre.hc_"), true),
            Site::Head => ("model.hc_head.hc_head_".into(), false),
        };
        let shape = Shape {
            width: t.hidden_size,
            streams: t.hc_mult,
            gates: t.hc_mult * (1 + usize::from(write)),
        };
        ensure!(
            (128..=16384).contains(&shape.width) && (1..=8).contains(&shape.streams),
            "invalid HY4 mixer shape"
        );
        let load = |suffix, dims: &[usize]| -> Result<_> {
            let name = format!("{prefix}{suffix}");
            a.require(&name, Dtype::F32, dims)?;
            let values = a
                .read(&name)?
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                .collect::<Vec<_>>();
            ensure!(
                values.iter().all(|x| x.is_finite()),
                "nonfinite HY4 hyperconnection weight"
            );
            gpu.upload(&values)
        };
        Ok(Self {
            shape,
            weight: load("fn", &[shape.gates, shape.width * shape.streams])?,
            base: load("base", &[shape.gates])?,
            scale: load("scale", &[shape.gates / shape.streams])?,
            norm_eps: t.rms_norm_eps,
            gate_eps: t.hc_eps,
            magnitude: t.hc_magnitude,
        })
    }

    pub fn workspace(&self, gpu: &Gpu, rows: usize) -> Result<Workspace> {
        ensure!((1..=4096).contains(&rows), "invalid HY4 mixer row count");
        let s = self.shape;
        Ok(Workspace {
            shape: s,
            partial: gpu.zeros(rows * (s.gates + 1) * (s.width * s.streams).div_ceil(TILE))?,
            post: gpu.zeros(rows * s.streams)?,
            mixed: gpu.zeros(rows * s.width)?,
            pending: None,
        })
    }

    pub fn mix<'a>(
        &self,
        gpu: &Gpu,
        work: &'a mut Workspace,
        input: &CudaSlice<u16>,
        rows: usize,
    ) -> Result<&'a CudaSlice<u16>> {
        let s = self.shape;
        ensure!(
            s == work.shape
                && rows > 0
                && rows <= work.mixed.len() / s.width
                && rows <= input.len() / (s.width * s.streams),
            "invalid HY4 read stream span"
        );
        let call = Call {
            input: gpu.read(input),
            weight: gpu.read(&self.weight),
            base: gpu.read(&self.base),
            scale: gpu.read(&self.scale),
            partial: gpu.write(&mut work.partial),
            mixed: gpu.write(&mut work.mixed),
            post: gpu.write(&mut work.post),
            rows: rows.try_into()?,
            width: s.width.try_into()?,
            streams: s.streams.try_into()?,
            gates: s.gates.try_into()?,
            norm_eps: self.norm_eps,
            gate_eps: self.gate_eps,
            magnitude: self.magnitude,
        };
        status(
            unsafe { ampweave_hy4_ihc_read(gpu.raw(), &call) },
            "HY4 FP32 hyperconnection mix",
        )?;
        work.pending = (s.gates > s.streams).then_some(rows);
        Ok(&work.mixed)
    }

    pub fn inject(
        &self,
        gpu: &Gpu,
        work: &mut Workspace,
        streams: &mut CudaSlice<u16>,
        branch: &CudaSlice<u16>,
        rows: usize,
    ) -> Result<()> {
        let s = self.shape;
        ensure!(
            s == work.shape
                && s.gates == 2 * s.streams
                && work.pending == Some(rows)
                && rows <= streams.len() / (s.width * s.streams)
                && rows <= branch.len() / s.width,
            "invalid HY4 write stream span"
        );
        status(
            unsafe {
                ampweave_hy4_ihc_write(
                    gpu.raw(),
                    gpu.write(streams),
                    gpu.read(branch),
                    gpu.read(&work.post),
                    rows.try_into()?,
                    s.width.try_into()?,
                    s.streams.try_into()?,
                )
            },
            "HY4 hyperconnection injection",
        )?;
        work.pending = None;
        Ok(())
    }
}

pub fn unpack_engram(
    gpu: &Gpu,
    packed: &CudaSlice<u8>,
    output: &mut CudaSlice<u16>,
    width: usize,
    rows: usize,
) -> Result<()> {
    ensure!(
        (2..=8192).contains(&width)
            && width.is_multiple_of(2)
            && (1..=65536).contains(&rows)
            && rows <= packed.len() / (width + 2)
            && rows <= output.len() / width,
        "invalid packed HY4 Engram span"
    );
    status(
        unsafe {
            ampweave_hy4_unpack_engram(
                gpu.raw(),
                gpu.read(packed),
                gpu.write(output),
                width.try_into()?,
                rows.try_into()?,
            )
        },
        "HY4 E4M3 Engram unpack",
    )
}
