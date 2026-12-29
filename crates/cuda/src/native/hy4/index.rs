//! HY4's learned group index and transactional partial-group cache.
use super::attention::{DeviceRows, rotary_table};
use crate::native::{
    Const, Gpu, Ptr,
    deepseek::{IndexBatch, IndexCache, IndexQueries, IndexRanker},
    glm5::linear::floats,
    status,
};
use ampweave_core::{
    ampweave::PAGE,
    deepseek::{Compression, Fp8IndexPages},
    hy4::{
        Attention, Text,
        index::{DeviceRecall, IndexedBatch},
    },
    model::{Dtype, WeightArchive},
};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;
use std::{collections::HashSet, ops::Range, ptr, rc::Rc};

const DIM: usize = Fp8IndexPages::HEAD;
type Words = CudaSlice<u16>;

#[repr(C)]
struct PackGroups {
    projection: Const,
    ape: Const,
    gamma: Const,
    frequency: Const,
    positions: Const,
    slots: Const,
    cache: Ptr,
    stride: usize,
    rows: i32,
    group: i32,
    page: i32,
    eps: f32,
}

#[repr(C)]
struct PackQueries {
    projected: Const,
    weight: Const,
    decode: Const,
    positions: Const,
    rows: Const,
    frequency: Const,
    words: Ptr,
    weights: Ptr,
    count: i32,
    heads: i32,
    pitch: i32,
    scale: f32,
}

unsafe extern "C" {
    fn ampweave_hy4_index_gather(
        s: Ptr,
        current: Const,
        tail: Const,
        rows: Const,
        out: Ptr,
        count: i32,
    ) -> i32;
    fn ampweave_hy4_index_groups(s: Ptr, args: &PackGroups) -> i32;
    fn ampweave_hy4_index_queries(s: Ptr, args: &PackQueries) -> i32;
    fn ampweave_hy4_index_expand(
        s: Ptr,
        pages: Const,
        queries: Const,
        winners: Const,
        out: Ptr,
        group: i32,
        top: i32,
        count: i32,
        width: i32,
    ) -> i32;
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Shape {
    hidden: usize,
    q_rank: usize,
    heads: usize,
    group: usize,
    budget: usize,
}

pub struct CompressedIndexer {
    shape: Shape,
    context: usize,
    eps: f32,
    token_key: Words,
    token_norm: Words,
    group_projection: CudaSlice<f32>,
    group_ape: CudaSlice<f32>,
    group_norm: CudaSlice<f32>,
    query: Words,
    head: Words,
    rotary: CudaSlice<u32>,
    ranker: IndexRanker,
}

pub struct IndexWorkspace {
    shape: Shape,
    rows: usize,
    key: Words,
    norm: Words,
    query: Words,
    head: Words,
}

#[derive(Clone, Copy, Default)]
struct Tail {
    next: usize,
    first: [u32; 3],
}

pub struct CompressedCache {
    packed: IndexCache,
    group: usize,
    context: usize,
    state: Vec<Tail>,
    tails: Words,
}

struct Append<'a> {
    slot: usize,
    start: usize,
    offset: usize,
    positions: &'a [[u32; 3]],
}

pub struct IndexedSelection {
    pub(super) capacity: usize,
    pub(super) rows: Rc<DeviceRows>,
    pub(super) width: usize,
    pub(super) row_keys: Rc<[i32]>,
    pub(super) slots: CudaSlice<i32>,
}

/// These tables describe the batch, independent of the layer's cache contents.
pub struct PreparedIndex<'a> {
    batch: &'a IndexedBatch<'a>,
    recall: DeviceRecall,
    positions: Vec<u32>,
    writes: Vec<i32>,
}

pub struct UploadedIndex<'a> {
    batch: &'a IndexedBatch<'a>,
    rows: Rc<DeviceRows>,
    pages: CudaSlice<u32>,
    queries: CudaSlice<i32>,
    score: Option<(IndexBatch, CudaSlice<i32>)>,
    width: usize,
    row_keys: Rc<[i32]>,
}

impl<'a> PreparedIndex<'a> {
    pub fn new(batch: &'a IndexedBatch<'a>) -> Result<Self> {
        Ok(Self {
            batch,
            recall: batch.device_recall()?,
            positions: batch
                .sequences()
                .iter()
                .flat_map(|r| r.positions.as_flattened().iter().copied())
                .collect(),
            writes: batch
                .token_slots()
                .map(i32::try_from)
                .collect::<Result<_, _>>()?,
        })
    }

    pub fn upload(&self, g: &Gpu) -> Result<UploadedIndex<'a>> {
        let r = &self.recall;
        let score = r
            .score_plan
            .as_ref()
            .map(|plan| -> Result<_> {
                Ok((IndexBatch::upload(g, plan)?, g.upload(&r.score_rows)?))
            })
            .transpose()?;
        Ok(UploadedIndex {
            batch: self.batch,
            rows: Rc::new(DeviceRows::upload(g, &self.positions, &self.writes)?),
            pages: g.upload(&r.pages)?,
            queries: g.upload(r.queries.as_flattened())?,
            score,
            width: r.keys,
            row_keys: r.row_keys.as_slice().into(),
        })
    }
}

impl<'a> UploadedIndex<'a> {
    pub(super) fn batch(&self) -> &'a IndexedBatch<'a> {
        self.batch
    }
}

struct Appends<'a> {
    gpu: &'a Gpu,
    cache: &'a mut CompressedCache,
    rows: Vec<Append<'a>>,
}

pub struct StagedIndex<'a, 'w> {
    appends: Appends<'a>,
    normalized: &'w Words,
    selection: IndexedSelection,
}

pub(super) struct DeferredIndex<'a> {
    appends: Appends<'a>,
    normalized: Words,
}

impl CompressedIndexer {
    pub fn load(g: &Gpu, archive: &WeightArchive, text: &Text, layer: usize) -> Result<Self> {
        let shape = Shape {
            hidden: text.hidden_size,
            q_rank: text.q_lora_rank,
            heads: text.compressed_indexer_num_attention_heads,
            group: text.compressed_indexer_compress_ratio,
            budget: text.compressed_indexer_group_topk,
        };
        let kind = Attention::DeepseekSparseAttention;
        let rope = text.rope(kind)?;
        ensure!(
            text.layer_types.get(layer) == Some(&kind)
                && text.compressed_indexer_head_dim == DIM
                && text.qk_rope_head_dim == DIM / 2
                && (1..=64).contains(&shape.heads)
                && (1..=16384).contains(&shape.hidden)
                && (1..=4096).contains(&shape.q_rank)
                && matches!(shape.group, 2 | 4 | 8)
                && (1..=8192 / shape.group).contains(&shape.budget)
                && text.rms_norm_eps.is_finite()
                && text.rms_norm_eps > 0.
                && rope.mrope_interleaved
                && rope.mrope_section.iter().all(|&n| n <= DIM / 4)
                && rope.mrope_section.iter().sum::<usize>() == DIM / 4
                && rope.rope_theta > 0.
                && (rope.rope_theta as f32).is_finite(),
            "unsupported HY4 compressed indexer geometry"
        );
        let name =
            |field: &str| format!("model.layers.{layer}.self_attn.compressed_indexer.{field}");
        let bf = |field, dims: &[usize]| {
            let key = name(field);
            archive.require(&key, Dtype::Bf16, dims)?;
            g.upload(&archive.read_u16(&key)?)
        };
        let fp = |field, dims: &[usize]| {
            let key = name(field);
            archive.require(&key, Dtype::F32, dims)?;
            floats(archive, &key, dims)
        };
        let mut pool = fp("key_value_projection.weight", &[DIM, DIM])?;
        pool.extend(fp("key_gate_projection.weight", &[DIM, DIM])?);
        Ok(Self {
            shape,
            context: text.max_position_embeddings,
            eps: text.rms_norm_eps,
            token_key: bf("token_key_projection.weight", &[DIM, shape.hidden])?,
            token_norm: bf("token_key_norm.weight", &[DIM])?,
            group_projection: g.upload(&pool)?,
            group_ape: g.upload(&fp("intra_group_ape", &[shape.group, DIM])?)?,
            group_norm: g.upload(&fp("key_norm.weight", &[DIM])?)?,
            query: bf(
                "query_projection.weight",
                &[shape.heads * DIM, shape.q_rank],
            )?,
            head: bf(
                "head_weight_projection.weight",
                &[shape.heads, shape.hidden],
            )?,
            rotary: g.upload(&rotary_table(rope.rope_theta as f32, rope.mrope_section))?,
            ranker: IndexRanker::new(g)?,
        })
    }

    pub fn cache(
        &self,
        g: &Gpu,
        token_capacity: usize,
        state_slots: usize,
    ) -> Result<CompressedCache> {
        let group = self.shape.group;
        ensure!(
            token_capacity >= PAGE
                && token_capacity.is_multiple_of(PAGE)
                && (1..=4096).contains(&state_slots),
            "invalid HY4 index state capacity"
        );
        let layout = Fp8IndexPages::new(token_capacity / PAGE, PAGE / group)?;
        Ok(CompressedCache {
            packed: IndexCache::mirror(g, layout, Compression::PerToken)?,
            group,
            context: self.context,
            state: vec![Tail::default(); state_slots],
            tails: g.zeros(state_slots * group * DIM)?,
        })
    }

    pub fn workspace(&self, g: &Gpu, rows: usize) -> Result<IndexWorkspace> {
        ensure!((1..=4096).contains(&rows), "invalid HY4 index workspace");
        Ok(unsafe {
            IndexWorkspace {
                shape: self.shape,
                rows,
                key: g.overwritten(rows * DIM)?,
                norm: g.overwritten(rows * DIM)?,
                query: g.overwritten(rows * self.shape.heads * DIM)?,
                head: g.overwritten(rows * self.shape.heads)?,
            }
        })
    }

    fn close_groups(
        &self,
        g: &Gpu,
        cache: &mut CompressedCache,
        plan: &IndexedBatch<'_>,
        appends: &[Append<'_>],
        normalized: &Words,
    ) -> Result<()> {
        let group = self.shape.group;
        let mut slots = Vec::new();
        let mut positions = Vec::new();
        let mut inputs = Vec::new();
        for (n, a) in appends.iter().enumerate() {
            for w in plan.completed_groups(n)? {
                let first = if w.prior_rows != 0 {
                    cache.state[a.slot].first
                } else {
                    a.positions[w.first_token - a.start]
                };
                slots.push(i32::try_from(w.slot)?);
                positions.extend(first);
                inputs.extend((0..w.prior_rows).map(|i| -1 - (a.slot * group + i) as i32));
                inputs.extend(w.new_rows.map(|j| j as i32));
            }
        }
        if slots.is_empty() {
            return Ok(());
        }
        let rows = inputs.len();
        let count = slots.len();
        debug_assert_eq!(rows, count * group);
        let input_ids = g.upload(&inputs)?;
        let slots = g.upload(&slots)?;
        let positions = g.upload(&positions)?;
        let mut raw = unsafe { g.overwritten::<f32>(rows * DIM)? };
        let mut projected = unsafe { g.overwritten::<f32>(rows * 2 * DIM)? };
        status(
            unsafe {
                ampweave_hy4_index_gather(
                    g.raw(),
                    g.read(normalized),
                    g.read(&cache.tails),
                    g.read(&input_ids),
                    g.write(&mut raw),
                    rows.try_into()?,
                )
            },
            "assemble complete HY4 index groups",
        )?;
        g.gemm_f32(
            &raw,
            &self.group_projection,
            &mut projected,
            (rows, DIM, 2 * DIM),
            true,
        )?;
        let layout = cache.packed.layout();
        let args = PackGroups {
            projection: g.read(&projected),
            ape: g.read(&self.group_ape),
            gamma: g.read(&self.group_norm),
            frequency: g.read(&self.rotary),
            positions: g.read(&positions),
            slots: g.read(&slots),
            cache: g.write(cache.packed.bytes_mut()),
            stride: layout.page_bytes(),
            rows: count.try_into()?,
            group: group as i32,
            page: layout.rows_per_page().try_into()?,
            eps: self.eps,
        };
        status(
            unsafe { ampweave_hy4_index_groups(g.raw(), &args) },
            "HY4 gated FP8 index groups",
        )
    }

    /// Stage an append, keeping unfinished groups separate until commit.
    /// Completed trial groups are safe to write because later queries cannot
    /// read beyond their own committed or explicitly staged causal boundary.
    #[expect(clippy::too_many_arguments)]
    pub fn stage<'a, 'w>(
        &self,
        g: &'a Gpu,
        w: &'w mut IndexWorkspace,
        cache: &'a mut CompressedCache,
        plan: &'a IndexedBatch<'a>,
        state_slots: &[usize],
        input: &Words,
        query_residual: &Words,
    ) -> Result<StagedIndex<'a, 'w>> {
        let device = PreparedIndex::new(plan)?.upload(g)?;
        self.stage_lanes(
            g,
            w,
            cache,
            &device,
            state_slots,
            input,
            query_residual,
            &[],
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub(super) fn stage_lanes<'a, 'w>(
        &self,
        g: &'a Gpu,
        w: &'w mut IndexWorkspace,
        cache: &'a mut CompressedCache,
        device: &UploadedIndex<'a>,
        state_slots: &[usize],
        input: &Words,
        query_residual: &Words,
        lanes: &[usize],
    ) -> Result<StagedIndex<'a, 'w>> {
        let s = self.shape;
        let plan = device.batch();
        let rows = plan.rows();
        ensure!(
            w.shape == s
                && (1..=w.rows).contains(&rows)
                && cache.context == self.context
                && cache.group == s.group
                && rows <= input.len() / s.hidden
                && rows <= query_residual.len() / s.q_rank
                && plan.group() == s.group
                && plan.budget() == s.budget
                && plan.index_pages()? == cache.packed.layout()
                && device.rows.positions.context().cu_ctx() == g.ctx.cu_ctx()
                && (device.rows.max_position as usize) < self.context
                && state_slots.len() == plan.sequences().len(),
            "HY4 index state does not match batch",
        );
        let mut seen = HashSet::new();
        let mut appends = Vec::with_capacity(state_slots.len());
        let mut offset = 0;
        for (r, &slot) in plan.sequences().iter().zip(state_slots) {
            ensure!(
                cache.state.get(slot).is_some_and(|x| x.next == r.start)
                    && seen.insert(slot)
                    && r.start + r.positions.len() <= self.context,
                "stale HY4 partial group state"
            );
            appends.push(Append {
                slot,
                start: r.start,
                offset,
                positions: r.positions,
            });
            offset += r.positions.len();
        }
        g.gemm_bf16_lanes(
            input,
            &self.token_key,
            &mut w.key,
            (rows, s.hidden, DIM),
            lanes,
        )?;
        g.norm(&w.key, &self.token_norm, &mut w.norm, rows, self.eps, false)?;
        self.close_groups(g, cache, plan, &appends, &w.norm)?;
        let result = if let Some((batch, ids)) = &device.score {
            let count = ids.len();
            let pitch = s.heads.next_multiple_of(16);
            g.gemm_bf16_lanes(
                query_residual,
                &self.query,
                &mut w.query,
                (rows, s.q_rank, s.heads * DIM),
                lanes,
            )?;
            g.gemm_bf16_lanes(
                input,
                &self.head,
                &mut w.head,
                (rows, s.hidden, s.heads),
                lanes,
            )?;
            let mut words = unsafe { g.overwritten(count * pitch * DIM)? };
            let mut weights = unsafe { g.overwritten(count * s.heads)? };
            let args = PackQueries {
                projected: g.read(&w.query),
                weight: g.read(&w.head),
                decode: g.read(self.ranker.decode()),
                positions: g.read(&device.rows.positions),
                rows: g.read(ids),
                frequency: g.read(&self.rotary),
                words: g.write(&mut words),
                weights: g.write(&mut weights),
                count: count.try_into()?,
                heads: s.heads as i32,
                pitch: pitch as i32,
                scale: 1. / ((s.heads * DIM) as f32).sqrt(),
            };
            status(
                unsafe { ampweave_hy4_index_queries(g.raw(), &args) },
                "HY4 H128 FP8 index queries",
            )?;
            let q = IndexQueries::from_device(batch, s.heads, words, weights)?;
            Some(
                self.ranker
                    .select_logical(g, &cache.packed, &q, s.budget - 1)?,
            )
        } else {
            None
        };
        let width = device.width;
        let mut slots = unsafe { g.overwritten(rows * width)? };
        status(
            unsafe {
                ampweave_hy4_index_expand(
                    g.raw(),
                    g.read(&device.pages),
                    g.read(&device.queries),
                    result.as_ref().map_or(ptr::null(), |r| g.read(r)),
                    g.write(&mut slots),
                    s.group as i32,
                    s.budget as i32,
                    rows as i32,
                    width as i32,
                )
            },
            "expand HY4 causal index groups",
        )?;
        Ok(StagedIndex {
            appends: Appends {
                gpu: g,
                cache,
                rows: appends,
            },
            normalized: &w.norm,
            selection: IndexedSelection {
                capacity: plan.capacity(),
                rows: device.rows.clone(),
                width,
                row_keys: device.row_keys.clone(),
                slots,
            },
        })
    }
}

impl CompressedCache {
    pub fn position(&self, slot: usize) -> Option<usize> {
        self.state.get(slot).map(|t| t.next)
    }

    /// An aligned prefix already owns its complete, read-only packed pages.
    /// There is no pending FP32 pooling input at this boundary.
    pub fn restore_page_prefix(&mut self, slot: usize, tokens: usize) -> Result<()> {
        ensure!(
            slot < self.state.len() && tokens <= self.context && tokens.is_multiple_of(PAGE),
            "HY4 recall prefixes must end on a complete page"
        );
        self.state[slot] = Tail {
            next: tokens,
            first: [0; 3],
        };
        Ok(())
    }

    pub fn encoded(&self) -> &CudaSlice<u8> {
        self.packed.bytes()
    }
}

impl IndexedSelection {
    pub fn physical_slots(&self) -> &CudaSlice<i32> {
        &self.slots
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub(super) fn retain_row(&self, g: &Gpu, row: usize) -> Result<super::DraftRecall> {
        ensure!(row < self.rows.write.len(), "invalid HY4 recall anchor row");
        let mut dst = unsafe { g.overwritten(self.width)? };
        g.stream.memcpy_dtod(
            &self.slots.slice(row * self.width..(row + 1) * self.width),
            &mut dst,
        )?;
        Ok(super::DraftRecall {
            capacity: self.capacity,
            slots: dst,
        })
    }
}

struct TailCopy {
    from: Range<usize>,
    to: Range<usize>,
    first: Option<usize>,
}

fn tail_copy(start: usize, accepted: usize, group: usize) -> Option<TailCopy> {
    let end = start + accepted;
    let tail = end % group;
    if accepted == 0 || tail == 0 {
        return None;
    }
    let first = end - tail;
    let begin = first.max(start);
    Some(TailCopy {
        from: begin - start..accepted,
        to: begin - first..tail,
        first: first.checked_sub(start),
    })
}

impl<'a> StagedIndex<'a, '_> {
    pub fn selection(&self) -> &IndexedSelection {
        &self.selection
    }

    /// Only accepted rows become the next unfinished group. Trial group
    /// bytes beyond that boundary remain unreachable and can be overwritten.
    pub fn commit(self, accepted: &[usize]) -> Result<()> {
        self.appends.commit(self.normalized, accepted)
    }

    pub(super) fn defer(
        self,
        keep_selection: bool,
    ) -> Result<(DeferredIndex<'a>, Option<IndexedSelection>)> {
        // Keep only the active token keys, then release the shared scratch.
        let len = self.selection.rows.write.len() * DIM;
        let g = self.appends.gpu;
        let mut normalized = unsafe { g.overwritten(len)? };
        g.stream
            .memcpy_dtod(&self.normalized.slice(..len), &mut normalized)?;
        Ok((
            DeferredIndex {
                appends: self.appends,
                normalized,
            },
            keep_selection.then_some(self.selection),
        ))
    }
}

impl DeferredIndex<'_> {
    pub(super) fn commit(self, accepted: &[usize]) -> Result<()> {
        self.appends.gpu.ctx.bind_to_thread()?;
        self.appends.commit(&self.normalized, accepted)
    }
}

impl Appends<'_> {
    fn commit(self, normalized: &Words, accepted: &[usize]) -> Result<()> {
        ensure!(
            accepted.len() == self.rows.len()
                && self
                    .rows
                    .iter()
                    .zip(accepted)
                    .all(|(a, &n)| n <= a.positions.len()),
            "wrong HY4 indexed commit span"
        );
        let g = self.gpu;
        let group = self.cache.group;
        for (a, &n) in self.rows.iter().zip(accepted) {
            let dst = &mut self.cache.state[a.slot];
            if let Some(copy) = tail_copy(a.start, n, group) {
                let from = (a.offset + copy.from.start) * DIM..(a.offset + copy.from.end) * DIM;
                let base = a.slot * group;
                let to = (base + copy.to.start) * DIM..(base + copy.to.end) * DIM;
                g.stream
                    .memcpy_dtod(&normalized.slice(from), &mut self.cache.tails.slice_mut(to))?;
                if let Some(first) = copy.first {
                    dst.first = a.positions[first];
                }
            }
            dst.next = a.start + n;
        }
        Ok(())
    }
}

#[cfg(test)]
mod prepared_test;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trial_rejection_retains_only_accepted_index_inputs() {
        assert!(tail_copy(254, 0, 4).is_none());
        assert!(tail_copy(254, 2, 4).is_none());
        let partial = tail_copy(254, 1, 4).unwrap();
        assert_eq!(partial.from, 0..1);
        assert_eq!(partial.to, 2..3);
        assert_eq!(partial.first, None);
        let new_group = tail_copy(254, 5, 4).unwrap();
        assert_eq!(new_group.from, 2..5);
        assert_eq!(new_group.to, 0..3);
        assert_eq!(new_group.first, Some(2));
    }
}
