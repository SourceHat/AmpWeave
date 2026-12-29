use super::{
    CacheWrite, IndexCache, IndexOps, IndexProjectionScratch, LatentPages, PackedIndexLayer,
    projection::PackedWorkspace,
};
use crate::native::{
    Const, Gpu, Ptr,
    glm5::linear::{Matrix, floats},
    status,
};
use ampweave_core::{
    deepseek::{AttentionLayout, CacheBatch, CompressedSpan, Compression},
    model::WeightArchive,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::{ops::Range, ptr};

#[cfg(test)]
mod batch_test;

const WIDTH: usize = 512;

unsafe extern "C" {
    fn ampweave_deepseek_compress(
        stream: Ptr,
        kv: Const,
        gate: Const,
        pending_kv: Const,
        pending_gate: Const,
        norm: Const,
        out: Ptr,
        rows: i32,
        emitted: i32,
        first: i32,
        ratio: i32,
        eps: f32,
    ) -> i32;
}

pub struct Compressor {
    mode: Compression,
    norm: CudaSlice<f32>,
    epsilon: f32,
}

pub struct CompressionCursor {
    mode: Compression,
    next: usize,
    pending: Option<(CudaSlice<f32>, CudaSlice<f32>)>,
}

struct ProjectedRows<'a> {
    kv: &'a CudaSlice<f32>,
    gate: Option<&'a CudaSlice<f32>>,
    rows: Range<usize>,
}

impl CompressionCursor {
    fn commit_rows(&mut self, gpu: &Gpu, input: ProjectedRows<'_>) -> Result<()> {
        let span = self.mode.span(self.next, input.rows.len())?;
        if let Some(row) = span.pending_row {
            let (tail, score) = self
                .pending
                .as_mut()
                .context("missing DeepSeek pending row")?;
            let gate = input.gate.context("missing DeepSeek compression gate")?;
            let at = (input.rows.start + row) * WIDTH;
            ensure!(
                at + WIDTH <= input.kv.len().min(gate.len()),
                "short pending pair"
            );
            gpu.stream
                .memcpy_dtod(&input.kv.slice(at..at + WIDTH), tail)?;
            gpu.stream.memcpy_dtod(&gate.slice(at..at + WIDTH), score)?;
        }
        self.next += input.rows.len();
        Ok(())
    }

    pub fn position(&self) -> usize {
        self.next
    }

    pub(super) fn copy_from(&mut self, g: &Gpu, source: &Self) -> Result<()> {
        ensure!(
            self.mode == source.mode,
            "incompatible DeepSeek compressor checkpoint"
        );
        if !source.next.is_multiple_of(source.mode.stride()) {
            let (from_kv, from_gate) = source
                .pending
                .as_ref()
                .context("missing DeepSeek pending pair")?;
            let (kv, gate) = self
                .pending
                .as_mut()
                .context("missing DeepSeek pair destination")?;
            g.stream.memcpy_dtod(from_kv, kv)?;
            g.stream.memcpy_dtod(from_gate, gate)?;
        }
        self.next = source.next;
        Ok(())
    }
}

impl Compressor {
    pub fn load(
        gpu: &Gpu,
        weights: &WeightArchive,
        layout: &AttentionLayout,
        layer: usize,
    ) -> Result<Self> {
        let layer = layout
            .layers
            .get(layer)
            .filter(|l| l.writes_kv())
            .context("DeepSeek compressed cache has no owner")?;
        let mode = layer
            .shared
            .context("DeepSeek owner lacks compressed state")?
            .compression;
        let norm = floats(
            weights,
            &format!("layers.{}.attn.compressor.norm.weight", layer.layer),
            &[WIDTH],
        )?;
        Self::new(gpu, mode, layout.epsilon, &norm)
    }

    pub fn new(gpu: &Gpu, mode: Compression, epsilon: f32, norm: &[f32]) -> Result<Self> {
        ensure!(
            norm.len() == WIDTH
                && norm.iter().all(|x| x.is_finite())
                && epsilon.is_finite()
                && epsilon > 0.,
            "invalid DeepSeek compressor norm"
        );
        Ok(Self {
            mode,
            norm: gpu.upload(norm)?,
            epsilon,
        })
    }

    pub fn compression(&self) -> Compression {
        self.mode
    }

    /// Start an empty sequence or resume on a complete group's boundary. The
    /// caller restores the compressed rows belonging to that prefix separately.
    pub fn cursor(&self, gpu: &Gpu, prefix: usize) -> Result<CompressionCursor> {
        ensure!(
            prefix.is_multiple_of(self.mode.stride()),
            "DeepSeek prefix bisects a compression group"
        );
        let pending = if self.mode == Compression::GatedPair {
            // Only an appended even input can make the cursor odd and expose these rows.
            Some(unsafe { (gpu.overwritten(WIDTH)?, gpu.overwritten(WIDTH)?) })
        } else {
            None
        };
        Ok(CompressionCursor {
            mode: self.mode,
            next: prefix,
            pending,
        })
    }

    /// Emit contiguous BF16 pre-rotary latents. Preserve only the last unfinished
    /// pair so decoding and chunked prefill read the same source rows.
    pub fn append(
        &self,
        gpu: &Gpu,
        cursor: &mut CompressionCursor,
        kv: &CudaSlice<f32>,
        gate: Option<&CudaSlice<f32>>,
        latent: &mut CudaSlice<u16>,
    ) -> Result<CompressedSpan> {
        self.append_projected(
            gpu,
            cursor,
            ProjectedRows {
                kv,
                gate,
                rows: 0..kv.len() / WIDTH,
            },
            latent,
            0,
            false,
        )
    }

    fn append_projected(
        &self,
        gpu: &Gpu,
        cursor: &mut CompressionCursor,
        input: ProjectedRows<'_>,
        latent: &mut CudaSlice<u16>,
        output_row: usize,
        defer: bool,
    ) -> Result<CompressedSpan> {
        let ProjectedRows {
            kv,
            gate,
            rows: input_rows,
        } = input;
        ensure!(
            cursor.mode == self.mode
                && kv.len().is_multiple_of(WIDTH)
                && input_rows.end <= kv.len() / WIDTH
                && match self.mode {
                    Compression::PerToken => gate.is_none(),
                    Compression::GatedPair => gate.is_some_and(|g| g.len() == kv.len()),
                },
            "invalid DeepSeek projected compressor input"
        );
        let rows = input_rows.len();
        let span = self.mode.span(cursor.next, rows)?;
        let emitted = span.rows.len();
        ensure!(
            output_row
                .checked_add(emitted)
                .is_some_and(|end| end <= latent.len() / WIDTH),
            "short DeepSeek compressed output"
        );
        if emitted != 0 {
            let (pkv, pscore) = cursor
                .pending
                .as_ref()
                .filter(|_| span.needs_pending)
                .map_or((ptr::null(), ptr::null()), |(k, g)| {
                    (gpu.read(k), gpu.read(g))
                });
            let offset = input_rows.start * WIDTH * size_of::<f32>();
            status(
                unsafe {
                    ampweave_deepseek_compress(
                        gpu.raw(),
                        gpu.read(kv).wrapping_byte_add(offset),
                        gate.map_or(ptr::null(), |g| gpu.read(g).wrapping_byte_add(offset)),
                        pkv,
                        pscore,
                        gpu.read(&self.norm),
                        gpu.write(latent)
                            .wrapping_byte_add(output_row * WIDTH * size_of::<u16>()),
                        rows.try_into()?,
                        emitted.try_into()?,
                        span.first_close.try_into()?,
                        self.mode as i32,
                        self.epsilon,
                    )
                },
                "DeepSeek latent compression",
            )?;
        }
        if !defer {
            cursor.commit_rows(
                gpu,
                ProjectedRows {
                    kv,
                    gate,
                    rows: input_rows,
                },
            )?;
        }
        Ok(span)
    }
}

/// Projects the original packed compressor tensors before pooling in FP32.
pub struct PackedCompressor {
    layer: usize,
    width: usize,
    norm: Compressor,
    kv: Matrix,
    gate: Option<Matrix>,
}

pub struct CompressionScratch {
    layer: usize,
    workspace: PackedWorkspace,
    verification: Option<VerificationRows>,
}

struct VerificationRows {
    kv: CudaSlice<f32>,
    gate: Option<CudaSlice<f32>>,
}

impl CompressionScratch {
    pub(super) fn commit_verified(
        &mut self,
        gpu: &Gpu,
        cursors: &mut [CompressionCursor],
        sequences: &[ampweave_core::deepseek::WindowSequence],
        accepted: &[usize],
    ) -> Result<()> {
        let input = self
            .verification
            .take()
            .context("missing verified compressor rows")?;
        let mut offset = 0;
        ensure!(
            accepted.len() == sequences.len(),
            "wrong compressor commit count"
        );
        for (seq, &used) in sequences.iter().zip(accepted) {
            let cursor = cursors
                .get_mut(seq.slot)
                .context("missing verified compressor slot")?;
            ensure!(
                cursor.next == seq.start && used <= seq.rows,
                "invalid compressor commit"
            );
            if used > 0 {
                cursor.commit_rows(
                    gpu,
                    ProjectedRows {
                        kv: &input.kv,
                        gate: input.gate.as_ref(),
                        rows: offset..offset + used,
                    },
                )?;
            }
            offset += seq.rows;
        }
        ensure!(
            offset * WIDTH == input.kv.len(),
            "wrong verified projection length"
        );
        Ok(())
    }
}

pub struct CompressedChunk {
    owner: usize,
    pub span: CompressedSpan,
    latents: Option<CudaSlice<u16>>,
}

struct CompressionSequence {
    slot: usize,
    start: usize,
    input: Range<usize>,
    output: usize,
    span: CompressedSpan,
}

pub(super) struct CompressionBatch {
    pub(super) defer: bool,
    mode: Compression,
    rows: usize,
    sequences: Vec<CompressionSequence>,
    writes: Vec<Option<CacheWrite>>,
}

impl CompressionBatch {
    pub(super) fn new(cache: &CacheBatch<'_>, mode: Compression) -> Result<Self> {
        let mut rows = 0;
        let mut writes = Vec::new();
        let mut sequences = Vec::with_capacity(cache.requests().len());
        for (n, r) in cache.requests().iter().enumerate() {
            let span = mode.span(r.window.start, r.window.rows)?;
            let physical = cache.completed_slots(n, &span)?;
            let output = writes.len();
            writes.extend(
                physical
                    .into_iter()
                    .zip(span.rows.clone())
                    .map(|(slot, row)| {
                        Some(CacheWrite {
                            slot,
                            position: row * span.stride,
                        })
                    }),
            );
            sequences.push(CompressionSequence {
                slot: r.window.slot,
                start: r.window.start,
                input: rows..rows + r.window.rows,
                output,
                span,
            });
            rows += r.window.rows;
        }
        Ok(Self {
            defer: false,
            mode,
            rows,
            sequences,
            writes,
        })
    }
}

impl PackedCompressor {
    pub fn load(
        gpu: &Gpu,
        a: &WeightArchive,
        layout: &AttentionLayout,
        layer: usize,
    ) -> Result<Self> {
        let norm = Compressor::load(gpu, a, layout, layer)?;
        let width = layout.hidden;
        let prefix = format!("layers.{layer}.attn.compressor");
        let kv = Matrix::load(gpu, a, &format!("{prefix}.wkv"), width, WIDTH)?;
        let gate = (norm.compression() == Compression::GatedPair)
            .then(|| Matrix::load(gpu, a, &format!("{prefix}.wgate"), width, WIDTH))
            .transpose()?;
        Ok(Self {
            layer,
            norm,
            width,
            kv,
            gate,
        })
    }

    pub fn cursor(&self, gpu: &Gpu, position: usize) -> Result<CompressionCursor> {
        self.norm.cursor(gpu, position)
    }

    pub fn scratch(&self, gpu: &Gpu, rows: usize) -> Result<CompressionScratch> {
        let mut matrices = vec![&self.kv];
        matrices.extend(self.gate.as_ref());
        Ok(CompressionScratch {
            layer: self.layer,
            verification: None,
            workspace: PackedWorkspace::new(gpu, &matrices, rows, self.width, WIDTH)?,
        })
    }

    pub fn append(
        &self,
        gpu: &Gpu,
        scratch: &mut CompressionScratch,
        cursor: &mut CompressionCursor,
        hidden: &CudaSlice<u16>,
    ) -> Result<CompressedChunk> {
        ensure!(
            hidden.len().is_multiple_of(self.width),
            "invalid DeepSeek packed compressor input"
        );
        self.append_rows(gpu, scratch, cursor, hidden, hidden.len() / self.width)
    }

    pub fn append_rows(
        &self,
        gpu: &Gpu,
        scratch: &mut CompressionScratch,
        cursor: &mut CompressionCursor,
        hidden: &CudaSlice<u16>,
        rows: usize,
    ) -> Result<CompressedChunk> {
        self.append_span(gpu, scratch, cursor, hidden, 0..rows)
    }

    pub(super) fn append_span(
        &self,
        gpu: &Gpu,
        scratch: &mut CompressionScratch,
        cursor: &mut CompressionCursor,
        hidden: &CudaSlice<u16>,
        span: Range<usize>,
    ) -> Result<CompressedChunk> {
        ensure!(
            scratch.layer == self.layer && span.end <= hidden.len() / self.width,
            "invalid DeepSeek packed compressor workspace or input"
        );
        let rows = span.len();
        let planned = self.norm.compression().span(cursor.position(), rows)?;
        scratch
            .workspace
            .input_rows(gpu, hidden, span, self.width)?;
        let kv = scratch.workspace.float(gpu, &self.kv, rows, WIDTH)?;
        let gate = self
            .gate
            .as_ref()
            .map(|g| scratch.workspace.float(gpu, g, rows, WIDTH))
            .transpose()?;
        // Do not export the unwritten sentinel if this chunk only buffers half of a pair.
        let mut output = unsafe { gpu.overwritten((planned.rows.len() * WIDTH).max(1))? };
        let span = self
            .norm
            .append(gpu, cursor, &kv, gate.as_ref(), &mut output)?;
        let latents = (!span.rows.is_empty()).then_some(output);
        Ok(CompressedChunk {
            owner: self.layer,
            span,
            latents,
        })
    }

    /// Keep the request boundaries for pooling, but reconstruct each matrix only once.
    fn append_batch(
        &self,
        gpu: &Gpu,
        scratch: &mut CompressionScratch,
        cursors: &mut [CompressionCursor],
        hidden: &CudaSlice<u16>,
        plan: &CompressionBatch,
    ) -> Result<Option<CudaSlice<u16>>> {
        ensure!(
            scratch.layer == self.layer
                && self.norm.compression() == plan.mode
                && plan.rows <= hidden.len() / self.width,
            "invalid DeepSeek batched compressor input"
        );
        scratch
            .workspace
            .input(gpu, hidden, plan.rows, self.width)?;
        let kv = scratch.workspace.float(gpu, &self.kv, plan.rows, WIDTH)?;
        let gate = self
            .gate
            .as_ref()
            .map(|matrix| scratch.workspace.float(gpu, matrix, plan.rows, WIDTH))
            .transpose()?;
        let mut latent = unsafe { gpu.overwritten((plan.writes.len() * WIDTH).max(1))? };
        for sequence in &plan.sequences {
            let cursor = cursors
                .get_mut(sequence.slot)
                .context("missing DeepSeek compressor slot")?;
            ensure!(
                cursor.position() == sequence.start,
                "DeepSeek compressor position mismatch"
            );
            let span = self.norm.append_projected(
                gpu,
                cursor,
                ProjectedRows {
                    kv: &kv,
                    gate: gate.as_ref(),
                    rows: sequence.input.clone(),
                },
                &mut latent,
                sequence.output,
                plan.defer,
            )?;
            debug_assert_eq!(span, sequence.span);
        }
        if plan.defer {
            scratch.verification = Some(VerificationRows { kv, gate });
        }
        Ok((!plan.writes.is_empty()).then_some(latent))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_batch(
        &self,
        gpu: &Gpu,
        scratch: &mut CompressionScratch,
        cursors: &mut [CompressionCursor],
        hidden: &CudaSlice<u16>,
        plan: &CompressionBatch,
        mla: &mut LatentPages,
        index: &PackedIndexLayer,
        work: &mut IndexProjectionScratch,
        ops: &IndexOps,
        keys: &mut IndexCache,
    ) -> Result<()> {
        let latent = self.append_batch(gpu, scratch, cursors, hidden, plan)?;
        publish_rows(
            gpu,
            self.layer,
            latent.as_ref(),
            &plan.writes,
            mla,
            index,
            work,
            ops,
            keys,
        )
    }
}

impl CompressedChunk {
    pub fn latents(&self) -> Option<&CudaSlice<u16>> {
        self.latents.as_ref()
    }

    /// The scheduler supplies one physical slot for each completed logical
    /// row. Both cache planes receive the same rows and group positions.
    #[expect(clippy::too_many_arguments)]
    pub fn publish(
        &self,
        gpu: &Gpu,
        physical: &[usize],
        mla: &mut LatentPages,
        index: &PackedIndexLayer,
        work: &mut IndexProjectionScratch,
        ops: &IndexOps,
        keys: &mut IndexCache,
    ) -> Result<()> {
        ensure!(
            physical.len() == self.span.rows.len(),
            "DeepSeek compressed row count changed"
        );
        let writes = physical
            .iter()
            .zip(self.span.rows.clone())
            .map(|(&slot, row)| {
                Some(CacheWrite {
                    slot,
                    position: row * self.span.stride,
                })
            })
            .collect::<Vec<_>>();
        publish_rows(
            gpu,
            self.owner,
            self.latents.as_ref(),
            &writes,
            mla,
            index,
            work,
            ops,
            keys,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn publish_rows(
    gpu: &Gpu,
    owner: usize,
    latent: Option<&CudaSlice<u16>>,
    writes: &[Option<CacheWrite>],
    mla: &mut LatentPages,
    index: &PackedIndexLayer,
    work: &mut IndexProjectionScratch,
    ops: &IndexOps,
    keys: &mut IndexCache,
) -> Result<()> {
    let layout = index.owners();
    ensure!(
        layout.layer == owner
            && layout.writes_kv()
            && mla.layout().slots() == keys.layout().slots()
            && mla.layout().rows_per_page() == keys.layout().rows_per_page(),
        "DeepSeek compressed rows do not match the owner or cache geometry"
    );
    if let Some(latent) = latent {
        // Prepare packed index keys before either cache is updated.
        let k = index.project_keys(gpu, work, latent)?;
        mla.insert(gpu, latent, writes)?;
        ops.insert(gpu, keys, &k, writes)?;
    }
    Ok(())
}
