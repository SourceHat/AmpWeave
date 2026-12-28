use super::{
    Gpu, ResidualBatch, ResidualNorm,
    projection::{Cast, cast},
};
use crate::native::{exl3::PackedLinear, glm5::edge::Embedding, inkling::loader::Stager};
use ampweave_core::{
    deepseek::ResidualLayout,
    model::{Dtype, WeightArchive},
};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;

pub struct Input {
    embed: Embedding,
    layout: ResidualLayout,
}

fn vocabulary(weights: &WeightArchive, layout: ResidualLayout) -> Result<usize> {
    let shape = if let Some(m) = weights.fitq() {
        &m.get("embed.weight")?.shape
    } else {
        &weights.tensor("embed.weight")?.shape
    };
    ensure!(
        shape.len() == 2 && shape[0] > 0 && shape[1] == layout.hidden(),
        "invalid DeepSeek embedding dimensions"
    );
    Ok(shape[0])
}

impl Input {
    pub fn load(gpu: &Gpu, weights: &WeightArchive, layout: ResidualLayout) -> Result<Self> {
        Ok(Self {
            embed: Embedding::load_streams(
                gpu,
                weights,
                "embed.weight",
                layout.hidden(),
                vocabulary(weights, layout)?,
                layout.streams(),
            )?,
            layout,
        })
    }

    pub fn forward(&self, gpu: &Gpu, tokens: &[u32]) -> Result<ResidualBatch> {
        ensure!(
            (1..=4096).contains(&tokens.len()),
            "invalid DeepSeek input rows"
        );
        let count = tokens.len() * self.layout.stream_width();
        let mut expanded = unsafe { gpu.overwritten::<f32>(count)? };
        self.embed.expand(gpu, tokens, &mut expanded)?;
        let mut bf16 = unsafe { gpu.overwritten(count)? };
        cast(gpu, &expanded, &mut bf16, count, Cast::FloatToBf16)?;
        ResidualBatch::new(self.layout, tokens.len(), bf16, None)
    }
}

pub struct Output {
    norm: ResidualNorm,
    head: VocabularyHead,
    vocab: usize,
    hidden: usize,
}

enum VocabularyHead {
    Fitq(crate::native::fitq::Linear),
    Packed(PackedLinear),
    Bf16(CudaSlice<u16>),
}

impl Output {
    pub fn load(gpu: &Gpu, weights: &WeightArchive, layout: ResidualLayout) -> Result<Self> {
        let hidden = layout.hidden();
        let vocab = vocabulary(weights, layout)?;
        ensure!(
            !weights.tensors.contains_key("head.bias"),
            "unsupported DeepSeek vocabulary bias"
        );
        let head = if weights.fitq().is_some() {
            VocabularyHead::Fitq(crate::native::fitq::Linear::load(
                gpu,
                weights,
                "head.weight",
                hidden,
                vocab,
            )?)
        } else if weights.tensors.contains_key("head.weight") {
            ensure!(
                !weights.tensors.contains_key("head.trellis"),
                "ambiguous DeepSeek vocabulary projection"
            );
            weights.require("head.weight", Dtype::Bf16, &[vocab, hidden])?;
            let bytes = weights.tensor("head.weight")?.byte_len().try_into()?;
            let mut reader = weights.open_tensor("head.weight")?;
            let mut stager = Stager::new(gpu)?;
            let buffer = stager.upload(&mut reader, bytes, |_| Ok(()))?;
            if !gpu.staging.is_active() {
                gpu.synchronize()?;
            }
            VocabularyHead::Bf16(buffer)
        } else {
            let packed = PackedLinear::load_streamed(gpu, weights, "head", hidden, vocab)?;
            ensure!(
                packed.supports_direct(),
                "unsupported packed DeepSeek vocabulary projection"
            );
            VocabularyHead::Packed(packed)
        };
        Ok(Self {
            norm: ResidualNorm::load(gpu, weights, layout)?,
            head,
            vocab,
            hidden,
        })
    }

    pub fn score(&self, gpu: &Gpu, batch: &ResidualBatch, rows: &[i32]) -> Result<Vec<Vec<f32>>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let logits = self.logits(gpu, batch, rows)?;
        let result = gpu.download(&logits)?;
        Ok(result
            .chunks_exact(self.vocab)
            .map(|row| row.to_vec())
            .collect())
    }

    pub(super) fn greedy(
        &self,
        gpu: &Gpu,
        batch: &ResidualBatch,
        rows: &[i32],
    ) -> Result<Vec<Option<u32>>> {
        let capacity = rows.len().min(32);
        if capacity == 0 {
            return Ok(Vec::new());
        }
        let mut scores = unsafe { gpu.overwritten(capacity * 32)? };
        let mut indices = unsafe { gpu.overwritten(capacity * 32)? };
        let mut winners = unsafe { gpu.overwritten(capacity)? };
        let mut tokens = Vec::with_capacity(rows.len());
        for indices_chunk in rows.chunks(capacity) {
            let logits = self.logits(gpu, batch, indices_chunk)?;
            tokens.extend(gpu.argmax(
                &logits,
                &mut scores,
                &mut indices,
                &mut winners,
                (indices_chunk.len(), self.vocab),
            )?);
        }
        Ok(tokens)
    }

    fn logits(
        &self,
        gpu: &Gpu,
        batch: &ResidualBatch,
        rows: &[i32],
    ) -> Result<cudarc::driver::CudaSlice<f32>> {
        ensure!(
            rows.len() <= 64 && rows.iter().all(|&row| (row as usize) < batch.rows()),
            "invalid DeepSeek vocabulary rows"
        );
        let mut bf16 = unsafe { gpu.overwritten(batch.rows() * self.hidden)? };
        self.norm.forward(gpu, batch, &mut bf16)?;
        let mut selected = unsafe { gpu.overwritten(rows.len() * self.hidden)? };
        gpu.gather(rows, &bf16, &mut selected, self.hidden)?;
        self.score_normed(gpu, &selected, rows.len())
    }

    pub(super) fn score_normed(
        &self,
        gpu: &Gpu,
        input: &cudarc::driver::CudaSlice<u16>,
        rows: usize,
    ) -> Result<cudarc::driver::CudaSlice<f32>> {
        let count = rows * self.hidden;
        ensure!(
            rows > 0 && rows <= 128 && input.len() == count,
            "invalid DeepSeek vocabulary input"
        );
        let mut logits = unsafe { gpu.overwritten(rows * self.vocab)? };
        match &self.head {
            VocabularyHead::Fitq(head) => {
                let mut half = unsafe { gpu.overwritten(count)? };
                cast(gpu, input, &mut half, count, Cast::Bf16ToHalf)?;
                let mut tmp = unsafe { gpu.overwritten(head.workspace(rows))? };
                head.apply(gpu, &half, &mut logits, rows, &mut tmp)?;
            }
            VocabularyHead::Bf16(weights) => {
                gpu.gemm(
                    input,
                    weights,
                    &mut logits,
                    (rows, self.hidden, self.vocab),
                    false,
                    true,
                )?;
            }
            VocabularyHead::Packed(packed) => {
                let mut half = unsafe { gpu.overwritten(count)? };
                cast(gpu, input, &mut half, count, Cast::Bf16ToHalf)?;
                let mut partial = unsafe { gpu.overwritten::<f32>(packed.score_workspace(rows))? };
                packed.score_mul1(gpu, &half, &mut logits, &mut partial, rows)?;
            }
        }
        Ok(logits)
    }
}
