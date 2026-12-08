use super::{
    Gpu, ResidualBatch, ResidualNorm,
    projection::{Cast, cast},
};
use crate::native::{exl3::PackedLinear, glm5::edge::Embedding};
use ampweave_core::{deepseek::ResidualLayout, model::WeightArchive};
use anyhow::{Result, ensure};

pub struct Input {
    embed: Embedding,
    layout: ResidualLayout,
}

fn vocabulary(weights: &WeightArchive, layout: ResidualLayout) -> Result<usize> {
    let shape = &weights.tensor("embed.weight")?.shape;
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
    head: PackedLinear,
    vocab: usize,
    hidden: usize,
}

impl Output {
    pub fn load(gpu: &Gpu, weights: &WeightArchive, layout: ResidualLayout) -> Result<Self> {
        let hidden = layout.hidden();
        let vocab = vocabulary(weights, layout)?;
        let head = PackedLinear::load_streamed(gpu, weights, "head", hidden, vocab)?;
        ensure!(
            head.supports_direct(),
            "unsupported packed DeepSeek vocabulary projection"
        );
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
        let mut half = unsafe { gpu.overwritten(count)? };
        cast(gpu, input, &mut half, count, Cast::Bf16ToHalf)?;
        let mut logits = unsafe { gpu.overwritten(rows * self.vocab)? };
        let mut partial = unsafe { gpu.overwritten::<f32>(self.head.score_workspace(rows))? };
        self.head
            .score_mul1(gpu, &half, &mut logits, &mut partial, rows)?;
        Ok(logits)
    }
}
