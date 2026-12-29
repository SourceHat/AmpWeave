//! NoPE latent attention with a paged, incrementally compressed indexer.
use super::{
    super::{Const, Gpu, Ptr, page_runs::PageRuns, status},
    layer::Observed,
    linear::{Matrix, Projections, floats, half_words, normalize},
};
use ampweave_core::{
    ampweave::PAGE,
    glm5::{Attention, Checkpoint, DRAFT_REWIND, TEXT, TextConfig},
    model::WeightArchive,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::{
    collections::{HashMap, HashSet},
    ops::Range,
    ptr::null_mut,
};

const SCORE_TILE: usize = 4096;
const MAX_WINNERS: usize = 512;
const SLAB: usize = 8;

#[repr(C)]
#[derive(Clone, Copy)]
struct CachePtr {
    fp16: Ptr,
    quantized: Ptr,
    scales: Ptr,
    pooled: Ptr,
    tail_keys: Ptr,
    tail_gates: Ptr,
}

#[repr(C)]
struct Append {
    latent: Const,
    keys: Const,
    gates: Const,
    ape: Const,
    pages: Const,
    cache: CachePtr,
    base: i32,
    rows: i32,
    latent_width: i32,
    index_width: i32,
    group: i32,
    tail_rows: i32,
}

#[repr(C)]
struct Gather {
    cache: CachePtr,
    pages: Const,
    winners: Const,
    output: Ptr,
    base: i32,
    rows: i32,
    count: i32,
    width: i32,
    budget: i32,
    group: i32,
    tail: i32,
    sparse: i32,
}

unsafe extern "C" {
    fn ampweave_glm5_append(stream: Ptr, call: *const Append) -> i32;
    fn ampweave_glm5_head_layout(
        stream: Ptr,
        input: Const,
        output: Ptr,
        rows: i32,
        heads: i32,
        width: i32,
        to_heads: i32,
    ) -> i32;
    fn ampweave_glm5_top_pools(
        stream: Ptr,
        dots: Const,
        weights: Const,
        winners: Ptr,
        rows: i32,
        heads: i32,
        width: i32,
        budget: i32,
        base: i32,
        group: i32,
        first: i32,
        count: i32,
    ) -> i32;
    fn ampweave_glm5_gather_latent(stream: Ptr, call: *const Gather) -> i32;
    fn ampweave_glm5_probabilities(
        stream: Ptr,
        scores: Const,
        output: Ptr,
        rows: i32,
        heads: i32,
        count: i32,
        base: i32,
        budget: i32,
        group: i32,
        tail: i32,
        scale: f32,
    ) -> i32;
    fn ampweave_glm5_bmm(
        blas: Ptr,
        a: Const,
        weights: Const,
        output: Ptr,
        m: i32,
        k: i32,
        n: i32,
        batches: i32,
        transpose: i32,
        fp32: i32,
    ) -> i32;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    hidden: usize,
    heads: usize,
    query_rank: usize,
    latent: usize,
    qk: usize,
    value: usize,
    index_heads: usize,
    index_width: usize,
    group: usize,
    budget: usize,
}

impl Shape {
    fn new(cfg: &TextConfig, layer: usize) -> Result<Self> {
        ensure!(
            cfg.layer_types.get(layer) == Some(&Attention::DeepseekSparseAttention)
                && cfg.indexer_types.get(layer).is_some_and(|m| m == "full"),
            "expected a full-indexer GLM5 sparse trunk layer"
        );
        Self::full_indexer(cfg)
    }

    fn full_indexer(cfg: &TextConfig) -> Result<Self> {
        ensure!(
            cfg.qk_rope_head_dim == 0
                && cfg.index_kpool_compress
                && cfg.index_kpool_always_select_tail
                && matches!(cfg.index_kpool, 2 | 4 | 8)
                && cfg.index_topk.is_multiple_of(cfg.index_kpool),
            "expected a full-indexer, NoPE GLM5 sparse layer with an uncompressed tail"
        );
        let shape = Self {
            hidden: cfg.hidden_size,
            heads: cfg.num_attention_heads,
            query_rank: cfg.q_lora_rank,
            latent: cfg.kv_lora_rank,
            qk: cfg.qk_nope_head_dim,
            value: cfg.v_head_dim,
            index_heads: cfg.index_n_heads,
            index_width: cfg.index_head_dim,
            group: cfg.index_kpool,
            budget: cfg.index_topk / cfg.index_kpool,
        };
        ensure!(
            (1..=128).contains(&shape.heads)
                && (1..=64).contains(&shape.index_heads)
                && (1..=4096).contains(&shape.query_rank)
                && (32..=1024).contains(&shape.latent)
                && shape.latent.is_multiple_of(32)
                && (1..=512).contains(&shape.qk)
                && (1..=512).contains(&shape.value)
                && (1..=256).contains(&shape.index_width)
                && (1..=MAX_WINNERS).contains(&shape.budget),
            "invalid GLM5 sparse attention geometry"
        );
        Ok(shape)
    }

    fn tail_rows(self) -> usize {
        self.group + DRAFT_REWIND - 1
    }

    fn selection_width(self) -> usize {
        self.budget * self.group + self.group - 1
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    Fp16,
    Q8,
}

type Half = CudaSlice<u16>;

enum Latent {
    Fp16(Half),
    Q8(CudaSlice<u8>, Half),
}

/// Pool keys and latents share physical page IDs. Only recent, incomplete
/// groups need raw index keys and gates. A page-aligned snapshot has no tail.
pub struct Cache {
    shape: Shape,
    capacity: usize,
    latent: Latent,
    pooled: Half,
    keys: Half,
    gates: Half,
    live: Vec<Option<Range<usize>>>,
}

impl Cache {
    pub(super) fn forget_tail(&mut self, slot: usize) -> Result<()> {
        *self.live.get_mut(slot).context("invalid GLM5 tail slot")? = None;
        Ok(())
    }

    pub fn bytes(&self) -> usize {
        let latent = match &self.latent {
            Latent::Fp16(v) => v.len() * 2,
            Latent::Q8(v, scale) => v.len() + scale.len() * 2,
        };
        latent + (self.pooled.len() + self.keys.len() + self.gates.len()) * 2
    }

    fn pointers(&mut self, gpu: &Gpu, slot: usize) -> CachePtr {
        let (fp16, quantized, scales) = match &mut self.latent {
            Latent::Fp16(v) => (gpu.write(v), null_mut(), null_mut()),
            Latent::Q8(v, s) => (null_mut(), gpu.write(v), gpu.write(s)),
        };
        let offset = slot * self.shape.tail_rows() * self.shape.index_width * 2;
        CachePtr {
            fp16,
            quantized,
            scales,
            pooled: gpu.write(&mut self.pooled),
            tail_keys: gpu.write(&mut self.keys).wrapping_byte_add(offset),
            tail_gates: gpu.write(&mut self.gates).wrapping_byte_add(offset),
        }
    }
}

pub struct Sequence<'a> {
    pub pages: &'a [u32],
    pub base: usize,
    pub rows: usize,
    pub slot: usize,
    /// Initial request or restoration from full, immutable pages.
    pub reset: bool,
}

struct Segment {
    page_offset: usize,
    page_runs: PageRuns,
    start: usize,
    base: usize,
    rows: usize,
    slot: usize,
    reset: bool,
}

/// Host validation and upload are shared across all sparse layers on one rank.
pub struct Batch {
    pages: CudaSlice<u32>,
    segments: Vec<Segment>,
    capacity: usize,
    rows: usize,
}

impl Batch {
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn new(gpu: &Gpu, capacity: usize, sequences: &[Sequence<'_>]) -> Result<Self> {
        ensure!(
            (PAGE..=i32::MAX as usize).contains(&capacity)
                && capacity.is_multiple_of(PAGE)
                && (1..=32).contains(&sequences.len()),
            "invalid GLM5 paged batch geometry"
        );
        let mut owners = HashMap::<u32, (usize, bool)>::new();
        let mut slots = HashSet::new();
        let mut segments = Vec::with_capacity(sequences.len());
        let mut pages = Vec::new();
        let mut rows = 0;
        for seq in sequences {
            let end = seq
                .base
                .checked_add(seq.rows)
                .context("GLM5 position overflow")?;
            ensure!(
                (1..=4096).contains(&seq.rows)
                    && end <= capacity
                    && seq.pages.len() == end.div_ceil(PAGE)
                    && (!seq.reset || seq.base.is_multiple_of(PAGE))
                    && slots.insert(seq.slot),
                "invalid GLM5 paged sequence"
            );
            let segment = segments.len();
            for (i, &page) in seq.pages.iter().enumerate() {
                ensure!(
                    (page as usize) < capacity / PAGE,
                    "GLM5 page is outside the cache"
                );
                let writable = i >= seq.base / PAGE;
                if let Some(&(other, written)) = owners.get(&page) {
                    ensure!(
                        other != segment && !written && !writable,
                        "GLM5 page aliases a writable or duplicate page"
                    );
                    // Keep the last owner so duplicate reads within this sequence are rejected.
                }
                owners.insert(page, (segment, writable));
            }
            segments.push(Segment {
                page_offset: pages.len(),
                page_runs: PageRuns::new(seq.pages),
                start: rows,
                base: seq.base,
                rows: seq.rows,
                slot: seq.slot,
                reset: seq.reset,
            });
            pages.extend_from_slice(seq.pages);
            rows += seq.rows;
        }
        ensure!(rows <= 4096, "GLM5 paged batch exceeds workspace limits");
        Ok(Self {
            pages: gpu.upload(&pages)?,
            segments,
            capacity,
            rows,
        })
    }
}

pub struct Block {
    shape: Shape,
    eps: f32,
    q_a: Matrix,
    q_b: Matrix,
    kv_a: Matrix,
    output: Matrix,
    idx_q: Matrix,
    idx_k: Matrix,
    idx_gate: Matrix,
    idx_weights: Matrix,
    q_norm: CudaSlice<f32>,
    kv_norm: CudaSlice<f32>,
    idx_norm: CudaSlice<f32>,
    idx_bias: CudaSlice<f32>,
    ape: CudaSlice<f32>,
    up_key: Half,
    up_value: Half,
}

pub struct Workspace {
    shape: Shape,
    rows: usize,
    projections: Projections,
    query_rank: Half,
    query_norm: Half,
    ckv_raw: Half,
    ckv: Half,
    index_raw: Half,
    index_norm: Half,
    index_gates: Half,
    index_query: Half,
    index_weights: Half,
    // Reused for the pre/post permutation, then by the output projection.
    projected: Half,
    head_major: Half,
    latent_heads: Half,
    latent_rows: Half,
    pooled_tile: Half,
    dots: CudaSlice<f32>,
    winners: CudaSlice<u64>,
    gathered: Half,
    scores: CudaSlice<f32>,
    probs: Half,
}

impl Workspace {
    /// Diagnostic for one sparse slab: signed-half score order and pool IDs.
    pub fn inspect_pool_selection(&self, gpu: &Gpu, rows: usize) -> Result<Vec<u64>> {
        ensure!(
            (1..=self.rows.min(SLAB)).contains(&rows),
            "invalid sparse inspection rows"
        );
        gpu.download_prefix(&self.winners, rows * self.shape.budget)
    }
}

impl Block {
    pub fn load(gpu: &Gpu, pack: &Checkpoint, layer: usize) -> Result<Self> {
        let s = Shape::new(&pack.text, layer)?;
        Self::load_weights(gpu, &pack.text, &pack.weights, layer, s)
    }

    pub(super) fn load_draft(
        gpu: &Gpu,
        pack: &ampweave_core::glm5::draft::Pack<'_>,
    ) -> Result<Self> {
        let s = Shape::full_indexer(pack.text())?;
        Self::load_weights(gpu, pack.text(), pack.weights(), pack.index(), s)
    }

    fn load_weights(
        gpu: &Gpu,
        cfg: &TextConfig,
        a: &WeightArchive,
        layer: usize,
        s: Shape,
    ) -> Result<Self> {
        let key = |suffix: &str| format!("{TEXT}{layer}.self_attn.{suffix}");
        let matrix = |suffix, input, output| Matrix::load(gpu, a, &key(suffix), input, output);
        let float = |name, dims: &[usize]| gpu.upload(&floats(a, &key(name), dims)?);
        let kv_up = half_words(
            a,
            &key("kv_b_proj.weight"),
            &[s.heads * (s.qk + s.value), s.latent],
        )?;
        let mut keys = Vec::with_capacity(s.heads * s.qk * s.latent);
        let mut values = Vec::with_capacity(s.heads * s.value * s.latent);
        for head in kv_up.chunks_exact((s.qk + s.value) * s.latent) {
            keys.extend_from_slice(&head[..s.qk * s.latent]);
            values.extend_from_slice(&head[s.qk * s.latent..]);
        }
        Ok(Self {
            shape: s,
            eps: cfg.rms_norm_eps,
            q_a: matrix("q_a_proj", s.hidden, s.query_rank)?,
            q_b: matrix("q_b_proj", s.query_rank, s.heads * s.qk)?,
            kv_a: matrix("kv_a_proj_with_mqa", s.hidden, s.latent)?,
            output: matrix("o_proj", s.heads * s.value, s.hidden)?,
            idx_q: matrix("indexer.wq_b", s.query_rank, s.index_heads * s.index_width)?,
            idx_k: matrix("indexer.wk", s.hidden, s.index_width)?,
            idx_gate: Matrix::dense_tensor(
                gpu,
                a,
                &key("indexer.index_kpool_compress_gate"),
                s.hidden,
                s.index_width,
            )?,
            idx_weights: matrix("indexer.weights_proj", s.hidden, s.index_heads)?,
            q_norm: float("q_a_layernorm.weight", &[s.query_rank])?,
            kv_norm: float("kv_a_layernorm.weight", &[s.latent])?,
            idx_norm: float("indexer.k_norm.weight", &[s.index_width])?,
            idx_bias: float("indexer.k_norm.bias", &[s.index_width])?,
            ape: float(
                "indexer.index_kpool_compress_ape",
                &[s.group, s.index_width],
            )?,
            up_key: gpu.upload(&keys)?,
            up_value: gpu.upload(&values)?,
        })
    }

    pub fn cache(
        &self,
        gpu: &Gpu,
        capacity: usize,
        slots: usize,
        precision: Precision,
    ) -> Result<Cache> {
        ensure!(
            (PAGE..=i32::MAX as usize).contains(&capacity)
                && capacity.is_multiple_of(PAGE)
                && (1..=32).contains(&slots),
            "invalid GLM5 sparse cache geometry"
        );
        let s = self.shape;
        let len = capacity
            .checked_mul(s.latent)
            .context("GLM5 cache size overflow")?;
        let tail = slots * s.tail_rows() * s.index_width;
        Ok(Cache {
            shape: s,
            capacity,
            latent: match precision {
                Precision::Fp16 => Latent::Fp16(gpu.zeros(len)?),
                Precision::Q8 => Latent::Q8(gpu.zeros(len)?, gpu.zeros(len / 32)?),
            },
            pooled: gpu.zeros(capacity / s.group * s.index_width)?,
            keys: gpu.zeros(tail)?,
            gates: gpu.zeros(tail)?,
            live: vec![None; slots],
        })
    }

    fn matrices(&self) -> [&Matrix; 8] {
        [
            &self.q_a,
            &self.q_b,
            &self.kv_a,
            &self.output,
            &self.idx_q,
            &self.idx_k,
            &self.idx_gate,
            &self.idx_weights,
        ]
    }

    pub(super) fn projection_need(&self, rows: usize, direct: bool) -> (usize, usize) {
        Projections::need(&self.matrices(), rows, direct)
    }

    pub fn workspace(&self, gpu: &Gpu, rows: usize, direct: bool) -> Result<Workspace> {
        ensure!(
            (1..=4096).contains(&rows),
            "invalid GLM5 sparse scratch rows"
        );
        let s = self.shape;
        let projections = Projections::new(gpu, &self.matrices(), rows, direct)?;
        let slab = rows.min(SLAB);
        let count = s.selection_width();
        Ok(Workspace {
            shape: s,
            rows,
            projections,
            query_rank: gpu.zeros(rows * s.query_rank)?,
            query_norm: gpu.zeros(rows * s.query_rank)?,
            ckv_raw: gpu.zeros(rows * s.latent)?,
            ckv: gpu.zeros(rows * s.latent)?,
            index_raw: gpu.zeros(rows * s.index_width)?,
            index_norm: gpu.zeros(rows * s.index_width)?,
            index_gates: gpu.zeros(rows * s.index_width)?,
            index_query: gpu.zeros(rows * s.index_heads * s.index_width)?,
            index_weights: gpu.zeros(rows * s.index_heads)?,
            projected: gpu.zeros(rows * s.heads * s.qk.max(s.value))?,
            head_major: gpu.zeros(rows * s.heads * s.qk.max(s.value))?,
            latent_heads: gpu.zeros(rows * s.heads * s.latent)?,
            latent_rows: gpu.zeros(rows * s.heads * s.latent)?,
            pooled_tile: gpu.zeros(SCORE_TILE * s.index_width)?,
            dots: gpu.zeros(slab * s.index_heads * SCORE_TILE)?,
            winners: gpu.zeros(slab * s.budget)?,
            gathered: gpu.zeros(slab * count * s.latent)?,
            scores: gpu.zeros(slab * s.heads * count)?,
            probs: gpu.zeros(slab * s.heads * count)?,
        })
    }

    pub fn forward(
        &self,
        gpu: &Gpu,
        w: &mut Workspace,
        cache: &mut Cache,
        x: &Half,
        y: &mut CudaSlice<f32>,
        batch: &Batch,
    ) -> Result<()> {
        self.forward_observed(gpu, w, cache, x, y, batch, |_, _, _| Ok(()))
    }

    #[expect(clippy::too_many_arguments)]
    pub(super) fn forward_observed(
        &self,
        gpu: &Gpu,
        w: &mut Workspace,
        cache: &mut Cache,
        x: &Half,
        y: &mut CudaSlice<f32>,
        batch: &Batch,
        mut observe: impl FnMut(&'static str, usize, Observed<'_>) -> Result<()>,
    ) -> Result<()> {
        let s = self.shape;
        let rows = batch.rows;
        ensure!(
            s == w.shape
                && s == cache.shape
                && batch.capacity == cache.capacity
                && rows <= w.rows
                && rows <= x.len().min(y.len()) / s.hidden,
            "invalid GLM5 sparse forward buffers"
        );
        let live = batch.tails(cache)?;
        self.project_cache(gpu, w, x, rows)?;
        observe("sparse_kv", s.latent, Observed::Half(&w.ckv))?;
        observe(
            "sparse_index_key",
            s.index_width,
            Observed::Half(&w.index_norm),
        )?;
        observe(
            "sparse_index_gate",
            s.index_width,
            Observed::Half(&w.index_gates),
        )?;
        let p = &mut w.projections;
        self.q_a.half(gpu, p, x, &mut w.query_rank, rows)?;
        normalize(
            gpu,
            &w.query_rank,
            &self.q_norm,
            None,
            &mut w.query_norm,
            rows,
            self.eps,
        )?;
        self.q_b
            .half(gpu, p, &w.query_norm, &mut w.projected, rows)?;
        observe("sparse_query", s.heads * s.qk, Observed::Half(&w.projected))?;
        if batch
            .segments
            .iter()
            .any(|seq| (seq.base + seq.rows) / s.group > s.budget)
        {
            self.idx_q
                .half(gpu, p, &w.query_norm, &mut w.index_query, rows)?;
            self.idx_weights
                .half(gpu, p, x, &mut w.index_weights, rows)?;
        }
        // The heads are contiguous at a fixed row pitch for small decode tiles.
        // Unused rows do not enter the cache or the attention reduction.
        let projection_rows = gpu.matmul_width(rows, w.rows, w.rows);
        layout(
            gpu,
            &w.projected,
            &mut w.head_major,
            (projection_rows, s.heads, s.qk),
            true,
        )?;
        bmm(
            gpu,
            gpu.read(&w.head_major),
            gpu.read(&self.up_key),
            gpu.write(&mut w.latent_heads),
            (projection_rows, s.qk, s.latent),
            s.heads,
            false,
            false,
        )?;
        layout(
            gpu,
            &w.latent_heads,
            &mut w.latent_rows,
            (projection_rows, s.heads, s.latent),
            false,
        )?;
        observe(
            "sparse_latent_query",
            s.heads * s.latent,
            Observed::Half(&w.latent_rows),
        )?;

        // In the fixed decode mode, each row uses exactly the same visible
        // span and GEMM geometry as it would in a one-row forward pass.
        let slab_rows = if rows <= gpu.matmul_width(1, w.rows, w.rows) {
            1
        } else {
            SLAB
        };
        for (seq, live) in batch.segments.iter().zip(live) {
            let pages = gpu
                .read(&batch.pages)
                .wrapping_byte_add(seq.page_offset * 4);
            let cache_ptr = cache.pointers(gpu, seq.slot);
            self.append(gpu, w, cache_ptr, pages, seq)?;
            for offset in (0..seq.rows).step_by(slab_rows) {
                self.attend(
                    gpu,
                    w,
                    cache_ptr,
                    &cache.pooled,
                    pages,
                    &seq.page_runs,
                    seq.start + offset,
                    seq.base + offset,
                    (seq.rows - offset).min(slab_rows),
                )?;
            }
            cache.live[seq.slot] = Some(live);
        }
        observe(
            "sparse_weighted_latent",
            s.heads * s.latent,
            Observed::Half(&w.latent_heads),
        )?;
        // The query latents are dead; reuse their buffers for the weighted sum.
        layout(
            gpu,
            &w.latent_heads,
            &mut w.latent_rows,
            (projection_rows, s.heads, s.latent),
            true,
        )?;
        bmm(
            gpu,
            gpu.read(&w.latent_rows),
            gpu.read(&self.up_value),
            gpu.write(&mut w.head_major),
            (projection_rows, s.latent, s.value),
            s.heads,
            true,
            false,
        )?;
        layout(
            gpu,
            &w.head_major,
            &mut w.projected,
            (projection_rows, s.heads, s.value),
            false,
        )?;
        observe(
            "sparse_value",
            s.heads * s.value,
            Observed::Half(&w.projected),
        )?;
        self.output
            .float(gpu, &mut w.projections, &w.projected, y, rows)
    }

    /// Publish the cache without paying for queries or for unused hidden states.
    pub fn cache_only(
        &self,
        gpu: &Gpu,
        w: &mut Workspace,
        cache: &mut Cache,
        x: &Half,
        batch: &Batch,
    ) -> Result<()> {
        ensure!(
            self.shape == w.shape
                && self.shape == cache.shape
                && batch.capacity == cache.capacity
                && batch.rows <= w.rows
                && batch.rows <= x.len() / self.shape.hidden,
            "invalid GLM5 sparse append buffers"
        );
        let live = batch.tails(cache)?;
        self.project_cache(gpu, w, x, batch.rows)?;
        for (seq, live) in batch.segments.iter().zip(live) {
            let pages = gpu
                .read(&batch.pages)
                .wrapping_byte_add(seq.page_offset * 4);
            self.append(gpu, w, cache.pointers(gpu, seq.slot), pages, seq)?;
            cache.live[seq.slot] = Some(live);
        }
        Ok(())
    }

    fn project_cache(&self, gpu: &Gpu, w: &mut Workspace, x: &Half, rows: usize) -> Result<()> {
        let p = &mut w.projections;
        self.kv_a.half(gpu, p, x, &mut w.ckv_raw, rows)?;
        normalize(
            gpu,
            &w.ckv_raw,
            &self.kv_norm,
            None,
            &mut w.ckv,
            rows,
            self.eps,
        )?;
        self.idx_k.half(gpu, p, x, &mut w.index_raw, rows)?;
        normalize(
            gpu,
            &w.index_raw,
            &self.idx_norm,
            Some(&self.idx_bias),
            &mut w.index_norm,
            rows,
            1e-6,
        )?;
        self.idx_gate.half(gpu, p, x, &mut w.index_gates, rows)
    }

    fn append(
        &self,
        gpu: &Gpu,
        w: &Workspace,
        cache: CachePtr,
        pages: Const,
        seq: &Segment,
    ) -> Result<()> {
        let s = self.shape;
        let index_offset = seq.start * s.index_width * 2;
        let append = Append {
            latent: gpu.read(&w.ckv).wrapping_byte_add(seq.start * s.latent * 2),
            keys: gpu.read(&w.index_norm).wrapping_byte_add(index_offset),
            gates: gpu.read(&w.index_gates).wrapping_byte_add(index_offset),
            ape: gpu.read(&self.ape),
            pages,
            cache,
            base: seq.base as i32,
            rows: seq.rows as i32,
            latent_width: s.latent as i32,
            index_width: s.index_width as i32,
            group: s.group as i32,
            tail_rows: s.tail_rows() as i32,
        };
        status(
            unsafe { ampweave_glm5_append(gpu.raw(), &append) },
            "GLM5 latent and pooled-key append",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        gpu: &Gpu,
        w: &mut Workspace,
        cache: CachePtr,
        pooled: &Half,
        pages: Const,
        page_runs: &PageRuns,
        start: usize,
        base: usize,
        rows: usize,
    ) -> Result<()> {
        let s = self.shape;
        let pools = (base + rows) / s.group;
        let sparse = pools > s.budget;
        if sparse {
            let queries = gpu
                .read(&w.index_query)
                .wrapping_byte_add(start * s.index_heads * s.index_width * 2);
            let weights = gpu
                .read(&w.index_weights)
                .wrapping_byte_add(start * s.index_heads * 2);
            for first in (0..pools).step_by(SCORE_TILE) {
                let count = (pools - first).min(SCORE_TILE);
                let keys = page_runs.keys(
                    gpu,
                    pooled,
                    pages,
                    &mut w.pooled_tile,
                    first..first + count,
                    (s.group, s.index_width),
                )?;
                bmm(
                    gpu,
                    queries,
                    gpu.read_view(&keys),
                    gpu.write(&mut w.dots),
                    (rows * s.index_heads, s.index_width, count),
                    1,
                    true,
                    true,
                )?;
                status(
                    unsafe {
                        ampweave_glm5_top_pools(
                            gpu.raw(),
                            gpu.read(&w.dots),
                            weights,
                            gpu.write(&mut w.winners),
                            rows as i32,
                            s.index_heads as i32,
                            s.index_width as i32,
                            s.budget as i32,
                            base as i32,
                            s.group as i32,
                            first as i32,
                            count as i32,
                        )
                    },
                    "GLM5 select visible pools",
                )?;
            }
        }
        let count = (base + rows).min(s.selection_width());
        let gather = Gather {
            cache,
            pages,
            winners: gpu.read(&w.winners),
            output: gpu.write(&mut w.gathered),
            base: base as i32,
            rows: rows as i32,
            count: count as i32,
            width: s.latent as i32,
            budget: s.budget as i32,
            group: s.group as i32,
            tail: 1,
            sparse: i32::from(sparse),
        };
        status(
            unsafe { ampweave_glm5_gather_latent(gpu.raw(), &gather) },
            "GLM5 gather selected latent rows",
        )?;
        let (heads, batches) = if sparse {
            (s.heads, rows)
        } else {
            (rows * s.heads, 1)
        };
        let byte_offset = start * s.heads * s.latent * 2;
        bmm(
            gpu,
            gpu.read(&w.latent_rows).wrapping_byte_add(byte_offset),
            gpu.read(&w.gathered),
            gpu.write(&mut w.scores),
            (heads, s.latent, count),
            batches,
            true,
            true,
        )?;
        status(
            unsafe {
                ampweave_glm5_probabilities(
                    gpu.raw(),
                    gpu.read(&w.scores),
                    gpu.write(&mut w.probs),
                    rows as i32,
                    s.heads as i32,
                    count as i32,
                    base as i32,
                    s.budget as i32,
                    s.group as i32,
                    1,
                    (s.qk as f32).sqrt().recip(),
                )
            },
            "GLM5 causal attention softmax",
        )?;
        bmm(
            gpu,
            gpu.read(&w.probs),
            gpu.read(&w.gathered),
            gpu.write(&mut w.latent_heads)
                .wrapping_byte_add(byte_offset),
            (heads, count, s.latent),
            batches,
            false,
            false,
        )
    }
}

impl Batch {
    fn tails(&self, cache: &Cache) -> Result<Vec<Range<usize>>> {
        self.segments
            .iter()
            .map(|seq| {
                let previous = cache
                    .live
                    .get(seq.slot)
                    .context("GLM5 sparse slot is outside the cache")?;
                next_tail(cache.shape, seq, previous.as_ref())
            })
            .collect()
    }
}

fn next_tail(s: Shape, seq: &Segment, previous: Option<&Range<usize>>) -> Result<Range<usize>> {
    let base = seq.base;
    let prior = previous.filter(|p| !seq.reset && base >= p.start && base <= p.end);
    if !base.is_multiple_of(s.group) {
        let first = base / s.group * s.group;
        ensure!(
            prior.is_some_and(|p| p.start <= first && p.end - base <= DRAFT_REWIND),
            "GLM5 partial index pool has no valid live tail"
        );
    }
    let end = base + seq.rows;
    Ok(prior
        .map_or(base, |p| p.start)
        .max(end.saturating_sub(s.tail_rows()))..end)
}

fn layout(
    gpu: &Gpu,
    src: &Half,
    dst: &mut Half,
    (rows, heads, width): (usize, usize, usize),
    to_heads: bool,
) -> Result<()> {
    status(
        unsafe {
            ampweave_glm5_head_layout(
                gpu.raw(),
                gpu.read(src),
                gpu.write(dst),
                rows as i32,
                heads as i32,
                width as i32,
                i32::from(to_heads),
            )
        },
        "GLM5 latent head layout",
    )
}

#[allow(clippy::too_many_arguments)]
fn bmm(
    gpu: &Gpu,
    a: Const,
    w: Const,
    out: Ptr,
    (m, k, n): (usize, usize, usize),
    batches: usize,
    transpose: bool,
    fp32: bool,
) -> Result<()> {
    status(
        unsafe {
            ampweave_glm5_bmm(
                gpu.blas,
                a,
                w,
                out,
                m.try_into()?,
                k.try_into()?,
                n.try_into()?,
                batches.try_into()?,
                i32::from(transpose),
                i32::from(fp32),
            )
        },
        "GLM5 latent batched GEMM",
    )
}
