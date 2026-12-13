//! The original packed attention projections, partial RoPE, and Q8 cache.
use super::{Attention, Cache, Gpu, Inputs, KEY, Pending, Sequence, VALUE, status};
use crate::native::{Const, Ptr, exl3::PackedLinear};
use ampweave_core::{
    mimo::{Checkpoint, DRAFT, Layer, TRUNK},
    model::{Dtype, WeightArchive},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use half::{bf16, f16};

unsafe extern "C" {
    fn ampweave_mimo_rope(
        stream: Ptr,
        query: Ptr,
        key: Ptr,
        inverse_freq: Const,
        base: i32,
        rows: i32,
        q_heads: i32,
        kv_heads: i32,
        rotary: i32,
    ) -> i32;
}

type Half = CudaSlice<u16>;

pub struct Block {
    shape: Layer,
    width: usize,
    query: PackedLinear,
    key: PackedLinear,
    value: PackedLinear,
    output: PackedLinear,
    sink: Option<Half>,
    inverse_freq: Option<CudaSlice<f32>>,
}

pub struct BlockWorkspace {
    attention: Attention,
    query: Half,
    key: Half,
    value: Half,
    attended: Half,
    dense: Half,
    packed: Option<CudaSlice<f32>>,
}

impl Block {
    pub fn load(gpu: &Gpu, checkpoint: &Checkpoint, layer: usize) -> Result<Self> {
        Self::load_for(gpu, checkpoint, layer, false)
    }

    pub(crate) fn load_for(
        gpu: &Gpu,
        checkpoint: &Checkpoint,
        layer: usize,
        draft: bool,
    ) -> Result<Self> {
        let (parts, prefix) = if draft {
            (&checkpoint.layout.draft, DRAFT)
        } else {
            (&checkpoint.layout.text, TRUNK)
        };
        let shape = parts
            .get(layer)
            .context("missing MiMo attention layer")?
            .clone();
        ensure!(
            shape.qk_width == KEY
                && shape.value_width == VALUE
                && shape.rotary_columns <= KEY
                && shape.rotary_columns.is_multiple_of(2)
                && shape.rope_theta.is_finite()
                && shape.rope_theta > 0.,
            "unsupported native MiMo attention shape"
        );
        let width = checkpoint.layout.hidden_size;
        let prefix = format!("{prefix}{layer}.self_attn");
        let w = &checkpoint.weights;
        let linear = |name, input, output| {
            let name = format!("{prefix}.{name}");
            ensure!(
                !w.tensors.contains_key(&format!("{name}.bias")),
                "unsupported MiMo projection bias"
            );
            PackedLinear::load(gpu, w, &name, input, output)
        };
        let query = linear("q_proj", width, shape.query_heads * KEY)?;
        let key = linear("k_proj", width, shape.kv_heads * KEY)?;
        let value = linear("v_proj", width, shape.stored_v_columns)?;
        // The EXL3 pack's output projection already includes the value scale.
        let output = linear("o_proj", shape.query_heads * VALUE, width)?;
        let sink = shape
            .attention_sink
            .then(|| {
                let name = format!("{prefix}.attention_sink_bias");
                gpu.upload(&sink_words(w, &name, shape.query_heads)?)
            })
            .transpose()?;
        let inv = (0..shape.rotary_columns / 2)
            .map(|i| {
                shape
                    .rope_theta
                    .powf(-2. * i as f64 / shape.rotary_columns as f64) as f32
            })
            .collect::<Vec<_>>();
        let inverse_freq = (!inv.is_empty()).then(|| gpu.upload(&inv)).transpose()?;
        Ok(Self {
            shape,
            width,
            query,
            key,
            value,
            output,
            sink,
            inverse_freq,
        })
    }

    pub fn cache(&self, gpu: &Gpu, pool_tokens: usize) -> Result<Cache> {
        match self.shape.window {
            Some(window) => Cache::window(gpu, self.shape.kv_heads, window),
            None => Cache::paged(gpu, self.shape.kv_heads, pool_tokens),
        }
    }

    fn dense_words(&self) -> usize {
        let s = &self.shape;
        self.width
            * (s.query_heads * KEY)
                .max(s.kv_heads * KEY)
                .max(s.stored_v_columns)
    }

    pub fn workspace(&self, gpu: &Gpu, rows: usize) -> Result<BlockWorkspace> {
        self.workspace_with_packed_decode(gpu, rows, false)
    }

    pub fn workspace_with_packed_decode(
        &self,
        gpu: &Gpu,
        rows: usize,
        packed_decode: bool,
    ) -> Result<BlockWorkspace> {
        let s = &self.shape;
        let attention = Attention::new(gpu, s.query_heads, s.kv_heads, rows)?;
        let packed = if packed_decode {
            [&self.query, &self.key, &self.value, &self.output]
                .into_iter()
                .filter(|linear| linear.supports_direct())
                .map(|linear| linear.score_workspace(rows))
                .max()
                .map(|len| gpu.zeros(len))
                .transpose()?
        } else {
            None
        };
        Ok(BlockWorkspace {
            attention,
            query: gpu.zeros(rows * s.query_heads * KEY)?,
            key: gpu.zeros(rows * s.kv_heads * KEY)?,
            value: gpu.zeros(rows * s.stored_v_columns)?,
            attended: gpu.zeros(rows * s.query_heads * VALUE)?,
            dense: gpu.zeros(self.dense_words())?,
            packed,
        })
    }

    pub fn begin<'a>(
        &self,
        gpu: &'a Gpu,
        w: &'a mut BlockWorkspace,
        cache: &'a mut Cache,
        normalized: &Half,
        seq: Sequence<'a>,
        out: &mut CudaSlice<f32>,
    ) -> Result<Pending<'a>> {
        let s = &self.shape;
        let rows = seq.rows.len();
        ensure!(
            seq.rows.start == 0
                && (1..=w.attention.rows).contains(&rows)
                && rows <= normalized.len().min(out.len()) / self.width
                && seq
                    .base
                    .checked_add(rows)
                    .is_some_and(|end| end <= 2_097_152)
                && w.attention.q_heads == s.query_heads
                && w.attention.kv_heads == s.kv_heads
                && w.value.len() >= rows * s.stored_v_columns
                && w.dense.len() >= self.dense_words()
                && if let Some(window) = s.window {
                    cache.local && cache.capacity == window
                } else {
                    !cache.local
                },
            "invalid MiMo projection buffers"
        );
        for (linear, y, columns) in [
            (&self.query, &mut w.query, s.query_heads * KEY),
            (&self.key, &mut w.key, s.kv_heads * KEY),
            (&self.value, &mut w.value, s.stored_v_columns),
        ] {
            if rows == 1
                && let Some(partials) = &mut w.packed
                && linear.try_decode(gpu, normalized, y, partials)?
            {
                continue;
            }
            // EXL3 span reconstruction writes input-major FP16 weights.
            linear.reconstruct(gpu, &mut w.dense, 0..columns)?;
            gpu.gemm(
                normalized,
                &w.dense,
                y,
                (rows, self.width, columns),
                true,
                false,
            )?;
        }
        if let Some(inverse_freq) = &self.inverse_freq {
            status(
                unsafe {
                    ampweave_mimo_rope(
                        gpu.raw(),
                        gpu.write(&mut w.query),
                        gpu.write(&mut w.key),
                        gpu.read(inverse_freq),
                        seq.base.try_into()?,
                        rows.try_into()?,
                        s.query_heads.try_into()?,
                        s.kv_heads.try_into()?,
                        s.rotary_columns.try_into()?,
                    )
                },
                "MiMo partial RoPE",
            )?;
        }
        // Reuse the dense projection buffer until the output projection.
        // Both operations are ordered on the same CUDA stream.
        let pending = w.attention.begin_with_workspace(
            gpu,
            cache,
            Inputs {
                query: &w.query,
                key: &w.key,
                value: &w.value,
                value_stride: s.stored_v_columns / s.kv_heads,
                sink: self.sink.as_ref(),
            },
            seq,
            &mut w.attended,
            Some(&mut w.dense),
        )?;
        if rows <= 4
            && let Some(partials) = &mut w.packed
            && self.output.supports_direct()
        {
            self.output
                .score_mul1(gpu, &w.attended, out, partials, rows)?;
        } else {
            self.output.reconstruct(gpu, &mut w.dense, 0..self.width)?;
            gpu.gemm(
                &w.attended,
                &w.dense,
                out,
                (rows, s.query_heads * VALUE, self.width),
                true,
                false,
            )?;
        }
        Ok(pending)
    }
}

fn sink_words(w: &WeightArchive, name: &str, heads: usize) -> Result<Vec<u16>> {
    let tensor = w.tensor(name)?;
    ensure!(tensor.shape == [heads], "invalid MiMo attention sinks");
    match tensor.dtype {
        Dtype::F16 => w.read_u16(name),
        Dtype::Bf16 => Ok(w
            .read_u16(name)?
            .into_iter()
            .map(|x| f16::from_f32(bf16::from_bits(x).to_f32()).to_bits())
            .collect()),
        Dtype::F32 => Ok(w
            .read(name)?
            .chunks_exact(4)
            .map(|x| f16::from_f32(f32::from_le_bytes(x.try_into().unwrap())).to_bits())
            .collect()),
        _ => anyhow::bail!("unsupported MiMo attention sink dtype"),
    }
}
