//! Native DeepSeek V4.1 state and Engram operations.

mod attention;
mod capture;
mod compressor;
pub mod draft;
mod edge;
mod host_relay;
mod index;
mod latent_pages;
mod layer;
mod mirror;
pub mod pipeline;
mod projection;
mod residual;
pub mod serving;
mod stage;
mod window;
pub use attention::{AttentionInput, AttentionScratch, PackedAttention};
pub use capture::DraftFeatures;
pub use compressor::{
    CompressedChunk, CompressionCursor, CompressionScratch, Compressor, PackedCompressor,
};
pub use edge::{Input, Output};
pub(super) use index::IndexRanker;
pub use index::{
    CandidateSelection, Candidates, IndexBatch, IndexCache, IndexOps, IndexQueries, IndexResult,
    SlotSelection,
};
pub use latent_pages::{CacheWrite, LatentPages, SparseKey};
pub use layer::{Layer, LayerWorkspace};
pub use projection::{IndexProjectionScratch, PackedIndexLayer};
pub use residual::{
    ResidualBatch, ResidualMix, ResidualMixer, ResidualNorm, ResidualSite, ResidualWorkspace,
};
pub use stage::{Stage, StageLink, StageState, StageWorkspace};
pub use window::{StagedWindow, WindowCache};

use super::{
    Const, Gpu, Ptr,
    glm5::linear::{Matrix, Projections, floats},
    status,
};
use ampweave_core::{
    deepseek::{EngramHash, EngramProjection, EngramQuery, EngramTable},
    model::WeightArchive,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::{path::Path, ptr};

unsafe extern "C" {
    fn ampweave_deepseek_engram_inject(
        stream: Ptr,
        hidden: Ptr,
        wkv: Const,
        q: Const,
        k: Const,
        mask: Const,
        tokens: i32,
        dim: i32,
        streams: i32,
        eps: f32,
    ) -> i32;
}

pub struct EngramGate {
    dim: usize,
    streams: usize,
    eps: f32,
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
}

impl EngramGate {
    pub fn load(
        gpu: &Gpu,
        dim: usize,
        streams: usize,
        eps: f32,
        q: &[f32],
        k: &[f32],
    ) -> Result<Self> {
        let len = dim
            .checked_mul(streams)
            .context("Engram gate size overflow")?;
        ensure!(
            len > 0
                && q.len() == len
                && k.len() == len
                && q.iter().chain(k).all(|v| v.is_finite())
                && eps.is_finite()
                && eps > 0.0,
            "invalid DeepSeek Engram gate"
        );
        Ok(Self {
            dim,
            streams,
            eps,
            q: gpu.upload(q)?,
            k: gpu.upload(k)?,
        })
    }

    /// Apply the projected keys and value to the BF16 streams in place.
    pub fn apply(
        &self,
        gpu: &Gpu,
        hidden: &mut CudaSlice<u16>,
        wkv_fp16: &CudaSlice<u16>,
        mask: Option<&CudaSlice<u8>>,
        rows: usize,
    ) -> Result<()> {
        let width = self.q.len();
        let packed = width
            .checked_add(self.dim)
            .context("Engram key/value size overflow")?;
        ensure!(
            rows > 0
                && rows <= hidden.len() / width
                && rows <= wkv_fp16.len() / packed
                && mask.is_none_or(|m| rows <= m.len()),
            "invalid DeepSeek Engram gate spans"
        );
        status(
            unsafe {
                ampweave_deepseek_engram_inject(
                    gpu.raw(),
                    gpu.write(hidden),
                    gpu.read(wkv_fp16),
                    gpu.read(&self.q),
                    gpu.read(&self.k),
                    mask.map_or(ptr::null(), |m| gpu.read(m)),
                    rows.try_into()?,
                    self.dim.try_into()?,
                    self.streams.try_into()?,
                    self.eps,
                )
            },
            "DeepSeek Engram gate",
        )
    }
}

pub struct Engram {
    pub layout: EngramProjection,
    wkv: Matrix,
    gate: EngramGate,
}

pub struct EngramScratch {
    rows: usize,
    embedding: CudaSlice<u16>,
    projected: CudaSlice<u16>,
    mask: CudaSlice<u8>,
    projection: Projections,
}

pub struct EngramBatch<'a> {
    pub table: &'a EngramTable,
    pub hash: &'a EngramHash,
    pub preceding: &'a [Option<u32>],
    pub tokens: &'a [Option<u32>],
    pub active: Option<&'a [u8]>,
}

impl Engram {
    pub fn load(gpu: &Gpu, model: &Path, weights: &WeightArchive, layer: usize) -> Result<Self> {
        let layout = EngramProjection::inspect(model, weights, layer)?;
        let path = format!("layers.{layer}.engram");
        let shape = [layout.streams, layout.hidden];
        let q = floats(weights, &format!("{path}.q_weight"), &shape)?;
        let k = floats(weights, &format!("{path}.k_weight"), &shape)?;
        let gate = EngramGate::load(gpu, layout.hidden, layout.streams, layout.eps, &q, &k)?;
        let wkv = Matrix::load(
            gpu,
            weights,
            &format!("{path}.wkv"),
            layout.wkv.input,
            layout.wkv.output,
        )?;
        Ok(Self { layout, wkv, gate })
    }

    pub fn scratch(&self, gpu: &Gpu, rows: usize) -> Result<EngramScratch> {
        ensure!(rows > 0, "empty DeepSeek Engram workspace");
        let size = |width: usize| rows.checked_mul(width).context("Engram workspace overflow");
        Ok(EngramScratch {
            rows,
            embedding: gpu.zeros(size(self.layout.wkv.input)?)?,
            projected: gpu.zeros(size(self.layout.wkv.output)?)?,
            mask: gpu.zeros(rows)?,
            projection: Projections::new(gpu, &[&self.wkv], rows, true)?,
        })
    }

    pub fn apply(
        &self,
        gpu: &Gpu,
        work: &mut EngramScratch,
        batch: EngramBatch<'_>,
        hidden: &mut CudaSlice<u16>,
    ) -> Result<()> {
        self.apply_batch(gpu, work, &[batch], hidden)
    }

    pub fn apply_batch(
        &self,
        gpu: &Gpu,
        work: &mut EngramScratch,
        batches: &[EngramBatch<'_>],
        hidden: &mut CudaSlice<u16>,
    ) -> Result<()> {
        let rows = batches
            .iter()
            .try_fold(0usize, |sum, b| sum.checked_add(b.tokens.len()))
            .context("DeepSeek Engram row count overflow")?;
        let input = self.layout.wkv.input;
        ensure!(
            rows <= work.rows
                && batches.iter().all(|b| {
                    b.table.geometry.layer == self.layout.layer
                        && b.active.is_none_or(|m| m.len() == b.tokens.len())
                        && b.hash.columns().checked_mul(b.table.geometry.width) == Some(input)
                }),
            "invalid DeepSeek Engram batch"
        );
        if rows == 0 {
            return Ok(());
        }
        let has_mask = batches.iter().any(|b| b.active.is_some());
        let mut embedding = vec![0; rows * input];
        let mut remaining = embedding.as_mut_slice();
        let mut mask = Vec::with_capacity(if has_mask { rows } else { 0 });
        for group in batches.chunk_by(|a, b| ptr::eq(a.table, b.table)) {
            let group_rows = group.iter().map(|b| b.tokens.len()).sum::<usize>();
            let (span, rest) = remaining.split_at_mut(group_rows * input);
            let table = group[0].table;
            if let [batch] = group {
                table.lookup_fp16_into(batch.hash, batch.preceding, batch.tokens, span)?;
            } else {
                table.lookup_fp16_batch_into(
                    group.iter().map(|b| EngramQuery {
                        hash: b.hash,
                        preceding: b.preceding,
                        tokens: b.tokens,
                    }),
                    span,
                )?;
            }
            remaining = rest;
        }
        if has_mask {
            for batch in batches {
                if let Some(active) = batch.active {
                    mask.extend_from_slice(active);
                } else {
                    mask.resize(mask.len() + batch.tokens.len(), 1);
                }
            }
        }
        self.apply_embedding(gpu, work, &embedding, &mask, hidden)
    }

    fn apply_embedding(
        &self,
        gpu: &Gpu,
        work: &mut EngramScratch,
        embedding: &[u16],
        mask: &[u8],
        hidden: &mut CudaSlice<u16>,
    ) -> Result<()> {
        let rows = embedding.len() / self.layout.wkv.input;
        gpu.stream
            .memcpy_htod(embedding, &mut work.embedding.slice_mut(..embedding.len()))?;
        self.wkv.half(
            gpu,
            &mut work.projection,
            &work.embedding,
            &mut work.projected,
            rows,
        )?;
        let mask = if !mask.is_empty() {
            gpu.stream
                .memcpy_htod(mask, &mut work.mask.slice_mut(..rows))?;
            Some(&work.mask)
        } else {
            None
        };
        self.gate.apply(gpu, hidden, &work.projected, mask, rows)
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires one Meshify-admitted GPU and the original DeepSeek Engram tables"]
fn projection_keeps_engram_words_and_masked_residuals() -> Result<()> {
    use half::{bf16, f16};
    use std::{fs::OpenOptions, io::Write, path::PathBuf};

    let check = || -> Result<_> {
        let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
        ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
        let path = |name| {
            std::env::var_os(name)
                .map(PathBuf::from)
                .context("missing Engram comparison input")
        };
        let model = path("AMPWEAVE_DEEPSEEK_MODEL")?;
        let store = path("AMPWEAVE_DEEPSEEK_ENGRAM")?;
        let hash = EngramHash::open(&model)?;
        let weights = WeightArchive::open(&model)?;
        let tables = EngramTable::open(&model, &store)?;
        let mut gpu = Gpu::open_ampweave(&uuid)?;
        gpu.full_precision_reduction(true)?;
        gpu.set_stable_fp16_matmul(true);
        let mut words = 0;
        let mut residuals = 0;
        let mut cases = 0;
        for table in &tables {
            let layer = Engram::load(&gpu, &model, &weights, table.geometry.layer)?;
            let input = layer.layout.wkv.input;
            let width = layer.layout.hidden * layer.layout.streams;
            let mut scratch = layer.scratch(&gpu, 256)?;
            for wide in [false, true] {
                let (count, len) = if wide { (4, 64) } else { (1, 1) };
                let mut tokens = (0..count)
                    .map(|seq| {
                        (0..len)
                            .map(|i| Some((11 + (i * 127 + seq * 53) % 367) as u32))
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                let histories = (0..count)
                    .map(|seq| [Some(19 + seq as u32), None, Some(221 + seq as u32 * 17)])
                    .collect::<Vec<_>>();
                let mut mask = vec![1_u8; len];
                if wide {
                    tokens[0][3] = None;
                    mask[3] = 0;
                }
                let batches = tokens
                    .iter()
                    .zip(&histories)
                    .enumerate()
                    .map(|(i, (tokens, preceding))| EngramBatch {
                        table,
                        hash: &hash,
                        preceding,
                        tokens,
                        active: (i == 0).then_some(mask.as_slice()),
                    })
                    .collect::<Vec<_>>();
                let mut legacy = Vec::new();
                let mut active = Vec::new();
                for batch in &batches {
                    let before = table.lookup(&hash, batch.preceding, batch.tokens)?;
                    let before = before
                        .into_iter()
                        .map(|word| f16::from_f32(bf16::from_bits(word).to_f32()).to_bits())
                        .collect::<Vec<_>>();
                    let mut now = vec![0; batch.tokens.len() * input];
                    table.lookup_fp16_into(&hash, batch.preceding, batch.tokens, &mut now)?;
                    ensure!(now == before);
                    legacy.extend(before);
                    words += now.len();
                    if let Some(mask) = batch.active {
                        active.extend_from_slice(mask);
                    } else {
                        active.resize(active.len() + batch.tokens.len(), 1);
                    }
                }
                if wide {
                    let mut merged = vec![0; legacy.len()];
                    table.lookup_fp16_batch_into(
                        batches.iter().map(|b| EngramQuery {
                            hash: b.hash,
                            preceding: b.preceding,
                            tokens: b.tokens,
                        }),
                        &mut merged,
                    )?;
                    ensure!(merged == legacy);
                }
                let rows = active.len();
                let state = (0..rows * width)
                    .map(|i| bf16::from_f32(((i * 97 % 513) as f32 - 256.) / 256.).to_bits())
                    .collect::<Vec<_>>();
                let mut control = gpu.upload(&state)?;
                let mut candidate = gpu.upload(&state)?;
                layer.apply_embedding(&gpu, &mut scratch, &legacy, &active, &mut control)?;
                layer.apply_batch(&gpu, &mut scratch, &batches, &mut candidate)?;
                let expected = gpu.download(&control)?;
                let actual = gpu.download(&candidate)?;
                ensure!(actual == expected && actual != state);
                if wide {
                    ensure!(actual[3 * width..4 * width] == state[3 * width..4 * width]);
                }
                residuals += actual.len();
                cases += 1;
            }
        }
        Ok(serde_json::json!({
            "passed":true,"tables":tables.len(),"cases":cases,
            "projection_words":words,"residual_words":residuals,
        }))
    };
    let result = check().unwrap_or_else(|error| {
        let driver = error.downcast_ref::<cudarc::driver::DriverError>().map(|e| e.0 as u32);
        serde_json::json!({"passed":false,"failure_site":"engram_projection","driver_status":driver})
    });
    let path = std::env::var_os("AMPWEAVE_ENGRAM_PROJECTION_REPORT").context("report path")?;
    let mut out = OpenOptions::new().write(true).create_new(true).open(path)?;
    serde_json::to_writer_pretty(&mut out, &result)?;
    writeln!(out)?;
    ensure!(result["passed"] == true, "Engram projection parity failed");
    Ok(())
}
