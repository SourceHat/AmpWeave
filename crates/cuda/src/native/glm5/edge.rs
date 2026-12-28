//! Token embedding and vocab projection on the two ends of a GLM5 model.
use super::{
    super::{Const, Gpu, Ptr, exl3::PackedLinear, inkling::loader::Stager, status},
    linear::{floats, normalize},
};
use ampweave_core::{
    glm5::Checkpoint,
    model::{Dtype, WeightArchive},
};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;

const EMBEDDING: &str = "model.language_model.embed_tokens.weight";
const NORM: &str = "model.language_model.norm.weight";
const LOGITS: &str = "lm_head";

unsafe extern "C" {
    fn ampweave_glm5_embed(
        stream: Ptr,
        weight: Const,
        ids: Const,
        out: Ptr,
        rows: i32,
        streams: i32,
        hidden: i32,
        bf16: i32,
    ) -> i32;
    fn ampweave_glm5_embed_half(
        stream: Ptr,
        weight: Const,
        ids: Const,
        out: Ptr,
        rows: i32,
        hidden: i32,
        bf16: i32,
    ) -> i32;
    fn ampweave_glm5_mean_rows(
        stream: Ptr,
        x: Const,
        ids: Const,
        out: Ptr,
        rows: i32,
        streams: i32,
        hidden: i32,
    ) -> i32;
    fn ampweave_glm5_bf16_to_half(stream: Ptr, weight: Ptr, n: usize) -> i32;
}

#[derive(Clone, Copy)]
struct Shape {
    vocabulary: usize,
    hidden: usize,
    streams: usize,
}

impl Shape {
    fn new(pack: &Checkpoint) -> Result<Self> {
        let cfg = &pack.text;
        ensure!(
            cfg.mhc && (1..=8).contains(&cfg.hc_mult),
            "unsupported GLM5 embedding geometry"
        );
        Ok(Self {
            vocabulary: cfg.vocab_size,
            hidden: cfg.hidden_size,
            streams: cfg.hc_mult,
        })
    }

    fn width(self) -> usize {
        self.hidden * self.streams
    }
}

fn load_dense(
    gpu: &Gpu,
    weights: &WeightArchive,
    name: &str,
    s: Shape,
) -> Result<(CudaSlice<u16>, bool)> {
    if let Some(m) = weights.fitq() {
        let r = m.get(name)?;
        ensure!(
            r.kind == ampweave_core::fitq::Kind::Int8Row && r.shape == [s.vocabulary, s.hidden],
            "invalid FITQ embedding"
        );
        let scales = weights.read_u16(&r.parts["scale"])?;
        let mut data = unsafe { gpu.overwritten::<u16>(s.vocabulary * s.hidden)? };
        for start in (0..s.vocabulary).step_by(1024) {
            let end = (start + 1024).min(s.vocabulary);
            let bytes = weights.read_slice(
                &r.parts["u8"],
                (start * s.hidden) as u64,
                (end - start) * s.hidden,
            )?;
            let mut values = Vec::with_capacity(bytes.len());
            for (row, &scale) in bytes.chunks_exact(s.hidden).zip(&scales[start..end]) {
                let scale = half::f16::from_bits(scale).to_f32();
                ensure!(
                    scale.is_finite() && scale != 0.,
                    "invalid FITQ embedding scale"
                );
                values.extend(
                    row.iter()
                        .map(|&v| half::bf16::from_f32((v as f32 - 128.) * scale).to_bits()),
                );
            }
            gpu.upload_view(
                &values,
                &mut data.slice_mut(start * s.hidden..end * s.hidden),
            )?;
        }
        return Ok((data, true));
    }
    let t = weights.tensor(name)?;
    ensure!(
        matches!(t.dtype, Dtype::Bf16 | Dtype::F16) && t.shape == [s.vocabulary, s.hidden],
        "invalid GLM5 vocabulary tensor: {name}"
    );
    let mut reader = weights.open_tensor(name)?;
    let mut stager = Stager::new(gpu)?;
    let buffer = stager.upload(&mut reader, t.byte_len().try_into()?, |_| Ok(()))?;
    if !gpu.staging.is_active() {
        gpu.synchronize()?;
    }
    Ok((buffer, t.dtype == Dtype::Bf16))
}

pub struct Embedding {
    shape: Shape,
    weight: CudaSlice<u16>,
    bf16: bool,
}

impl Embedding {
    pub fn load(gpu: &Gpu, pack: &Checkpoint) -> Result<Self> {
        let shape = Shape::new(pack)?;
        Self::load_at(gpu, &pack.weights, EMBEDDING, shape)
    }

    pub(crate) fn load_single_stream(
        gpu: &Gpu,
        weights: &WeightArchive,
        name: &str,
        hidden: usize,
        vocabulary: usize,
    ) -> Result<Self> {
        Self::load_streams(gpu, weights, name, hidden, vocabulary, 1)
    }

    pub(in crate::native) fn load_streams(
        gpu: &Gpu,
        weights: &WeightArchive,
        name: &str,
        hidden: usize,
        vocabulary: usize,
        streams: usize,
    ) -> Result<Self> {
        Self::load_at(
            gpu,
            weights,
            name,
            Shape {
                hidden,
                vocabulary,
                streams,
            },
        )
    }

    fn load_at(gpu: &Gpu, weights: &WeightArchive, name: &str, shape: Shape) -> Result<Self> {
        let (weight, bf16) = load_dense(gpu, weights, name, shape)?;
        Ok(Self {
            shape,
            weight,
            bf16,
        })
    }

    pub(super) fn hidden_size(&self) -> usize {
        self.shape.hidden
    }

    pub fn expand(&self, gpu: &Gpu, ids: &[u32], out: &mut CudaSlice<f32>) -> Result<()> {
        let s = self.shape;
        let tokens = self.ids(gpu, ids, out.len() / s.width())?;
        status(
            unsafe {
                ampweave_glm5_embed(
                    gpu.raw(),
                    gpu.read(&self.weight),
                    gpu.read(&tokens),
                    gpu.write(out),
                    ids.len().try_into()?,
                    s.streams.try_into()?,
                    s.hidden.try_into()?,
                    i32::from(self.bf16),
                )
            },
            "GLM5 token embedding",
        )
    }

    /// Read a single FP16 embedding plane from the original target table.
    pub fn lookup(&self, gpu: &Gpu, ids: &[u32], out: &mut CudaSlice<u16>) -> Result<()> {
        let s = self.shape;
        let tokens = self.ids(gpu, ids, out.len() / s.hidden)?;
        status(
            unsafe {
                ampweave_glm5_embed_half(
                    gpu.raw(),
                    gpu.read(&self.weight),
                    gpu.read(&tokens),
                    gpu.write(out),
                    ids.len().try_into()?,
                    s.hidden.try_into()?,
                    i32::from(self.bf16),
                )
            },
            "GLM5 draft token embedding",
        )
    }

    fn ids(&self, gpu: &Gpu, ids: &[u32], capacity: usize) -> Result<CudaSlice<u32>> {
        ensure!(
            (1..=4096).contains(&ids.len())
                && ids.len() <= capacity
                && ids.iter().all(|&id| (id as usize) < self.shape.vocabulary),
            "invalid GLM5 embedding batch"
        );
        gpu.upload(ids)
    }
}

enum VocabWeight {
    Dense(CudaSlice<u16>),
    Packed(PackedLinear),
}

pub struct Output {
    shape: Shape,
    norm: CudaSlice<f32>,
    eps: f32,
    weight: VocabWeight,
}

pub(in crate::native) struct HiddenWorkspace {
    collapsed: CudaSlice<f32>,
    normalized: CudaSlice<u16>,
}

pub struct OutputWorkspace {
    hidden: HiddenWorkspace,
    partial: CudaSlice<f32>,
}

impl Output {
    pub(crate) fn load_single_stream(
        gpu: &Gpu,
        weights: &WeightArchive,
        norm: &str,
        hidden: usize,
        vocabulary: usize,
        eps: f32,
    ) -> Result<Self> {
        let shape = Shape {
            hidden,
            vocabulary,
            streams: 1,
        };
        Ok(Self {
            shape,
            norm: gpu.upload(&floats(weights, norm, &[hidden])?)?,
            eps,
            weight: Self::packed_weight(gpu, weights, shape)?,
        })
    }

    fn packed_weight(gpu: &Gpu, a: &WeightArchive, s: Shape) -> Result<VocabWeight> {
        ensure!(
            !a.tensors.contains_key("lm_head.bias") && !a.tensors.contains_key("lm_head.weight"),
            "unsupported packed vocabulary projection"
        );
        let m = PackedLinear::load_streamed(gpu, a, LOGITS, s.hidden, s.vocabulary)?;
        ensure!(m.supports_direct(), "unsupported packed vocabulary layout");
        Ok(VocabWeight::Packed(m))
    }

    pub fn load(gpu: &Gpu, pack: &Checkpoint) -> Result<Self> {
        let s = Shape::new(pack)?;
        let a = &pack.weights;
        ensure!(
            !a.tensors.contains_key("lm_head.bias"),
            "unsupported GLM5 head bias"
        );
        let weight = if a.tensors.contains_key("lm_head.trellis") {
            Self::packed_weight(gpu, a, s)?
        } else {
            let key = if pack.text.tie_word_embeddings && !a.tensors.contains_key("lm_head.weight")
            {
                EMBEDDING
            } else {
                "lm_head.weight"
            };
            let (mut data, bf16) = load_dense(gpu, a, key, s)?;
            if bf16 {
                let len = data.len();
                status(
                    unsafe { ampweave_glm5_bf16_to_half(gpu.raw(), gpu.write(&mut data), len) },
                    "GLM5 vocabulary projection conversion",
                )?;
            }
            VocabWeight::Dense(data)
        };
        Ok(Self {
            shape: s,
            norm: gpu.upload(&floats(a, NORM, &[s.hidden])?)?,
            eps: pack.text.rms_norm_eps,
            weight,
        })
    }

    pub fn workspace(&self, gpu: &Gpu, rows: usize) -> Result<OutputWorkspace> {
        ensure!(
            (1..=64).contains(&rows),
            "invalid GLM5 output workspace size"
        );
        Ok(OutputWorkspace {
            hidden: self.hidden_workspace(gpu, rows)?,
            partial: gpu.zeros(match &self.weight {
                VocabWeight::Dense(_) => 1,
                VocabWeight::Packed(p) => p.score_workspace(rows),
            })?,
        })
    }

    pub fn score(
        &self,
        gpu: &Gpu,
        work: &mut OutputWorkspace,
        residual: &CudaSlice<f32>,
        select: &[u32],
        logits: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let normalized = self.normalize_rows(gpu, &mut work.hidden, residual, select)?;
        self.project(gpu, normalized, logits, &mut work.partial, select.len())
    }

    pub(in crate::native) fn hidden_workspace(
        &self,
        gpu: &Gpu,
        rows: usize,
    ) -> Result<HiddenWorkspace> {
        ensure!(
            (1..=4096).contains(&rows),
            "invalid GLM5 hidden workspace size"
        );
        Ok(HiddenWorkspace {
            collapsed: gpu.zeros(rows * self.shape.hidden)?,
            normalized: gpu.zeros(rows * self.shape.hidden)?,
        })
    }

    pub(in crate::native) fn normalize_rows<'a>(
        &self,
        gpu: &Gpu,
        work: &'a mut HiddenWorkspace,
        residual: &CudaSlice<f32>,
        select: &[u32],
    ) -> Result<&'a CudaSlice<u16>> {
        let s = self.shape;
        let rows = select.len();
        ensure!(
            rows > 0
                && rows <= work.collapsed.len() / s.hidden
                && select
                    .iter()
                    .all(|&r| (r as usize) < residual.len() / s.width()),
            "invalid GLM5 output row selection"
        );
        let selected = gpu.upload(select)?;
        status(
            unsafe {
                ampweave_glm5_mean_rows(
                    gpu.raw(),
                    gpu.read(residual),
                    gpu.read(&selected),
                    gpu.write(&mut work.collapsed),
                    rows.try_into()?,
                    s.streams.try_into()?,
                    s.hidden.try_into()?,
                )
            },
            "GLM5 residual stream mean",
        )?;
        normalize(
            gpu,
            &work.collapsed,
            &self.norm,
            None,
            &mut work.normalized,
            rows,
            self.eps,
        )?;
        Ok(&work.normalized)
    }

    /// Score a draft that has already applied its own final norm.
    pub fn score_normalized(
        &self,
        gpu: &Gpu,
        work: &mut OutputWorkspace,
        input: &CudaSlice<u16>,
        logits: &mut CudaSlice<f32>,
        rows: usize,
    ) -> Result<()> {
        self.project(gpu, input, logits, &mut work.partial, rows)
    }

    fn project(
        &self,
        gpu: &Gpu,
        input: &CudaSlice<u16>,
        logits: &mut CudaSlice<f32>,
        partial: &mut CudaSlice<f32>,
        rows: usize,
    ) -> Result<()> {
        let s = self.shape;
        match &self.weight {
            VocabWeight::Dense(w) => {
                gpu.gemm(input, w, logits, (rows, s.hidden, s.vocabulary), true, true)
            }
            VocabWeight::Packed(w) => w.score_mul1(gpu, input, logits, partial, rows),
        }
    }
}
