//! Paged Flash Next QSA index with a bounded per-request rewind tail.
use crate::native::{
    Const, Gpu, Ptr,
    glm5::linear::{Matrix, Projections, half_words},
    inkling_q8::PageTable,
    status,
};
use ampweave_core::{ampweave::PAGE, flash_next::IndexLayout, model::WeightArchive};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, CudaView};
use std::{ops::Range, ptr};

type Half = CudaSlice<u16>;
pub const SLAB: usize = 16;
pub(in crate::native) const WIDE_SLAB: usize = 128;
const TILE: usize = 4096;
const SHORT_ROWS: usize = 5;
const SHORT_LANES: usize = 8;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RankStorage {
    Separate,
    Gather,
    Borrowed,
}

fn rank_bands(
    scored: usize,
    pools: usize,
    blocks: usize,
    narrow: bool,
    score_bytes: usize,
    gather_bytes: usize,
    output_bytes: usize,
) -> Option<(usize, RankStorage)> {
    let tiles = pools.div_ceil(TILE);
    let scores = 2 * pools;
    let ranks = 8 * blocks * (tiles + tiles.div_ceil(2));
    let separate = (score_bytes / scores).min(gather_bytes / ranks);
    if separate >= scored {
        return Some((scored, RankStorage::Separate));
    }
    // Each arena holds the 16-bit scores followed by aligned 64-bit ranks.
    let fit = |bytes: usize| (bytes.saturating_sub(7) / (scores + ranks)).min(scored);
    let output = fit(output_bytes);
    if !narrow {
        // Wide prefill keeps its eight-query scoring groups.
        let band = if output == scored {
            output
        } else {
            output / 8 * 8
        };
        return (scored > SLAB && band >= 8).then_some((band, RankStorage::Borrowed));
    }
    let gather = fit(gather_bytes);
    if output > separate.max(gather) {
        Some((output, RankStorage::Borrowed))
    } else if gather > separate {
        Some((gather, RankStorage::Gather))
    } else {
        (separate != 0).then_some((separate, RankStorage::Separate))
    }
}

#[cfg(test)]
#[test]
fn rank_bands_preserve_parallel_decode_at_full_context() {
    let pools = 1_048_576 / 4;
    let mib = 1 << 20;
    let plan = |rows, scores, output| rank_bands(rows, pools, 512, true, scores, mib, output);
    assert_eq!(plan(1, 65536, 0), Some((1, RankStorage::Gather)));
    assert_eq!(plan(3, mib, 0), Some((2, RankStorage::Separate)));
    assert_eq!(plan(3, mib, 3 * mib), Some((3, RankStorage::Borrowed)));
    assert_eq!(plan(2, mib, 3 * mib), Some((2, RankStorage::Separate)));
}

#[cfg(test)]
mod compact_test;
#[cfg(test)]
mod projection_test;
#[cfg(test)]
mod prune_test;
#[cfg(test)]
mod wide_test;

fn dense_prefix_rows(base: usize, blocks: usize, group: usize) -> usize {
    ((blocks + 1) * group).saturating_sub(base + 1)
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Update {
    qk: Const,
    q_norm: Const,
    k_norm: Const,
    freq: Const,
    pages: Const,
    query: Ptr,
    pool: Ptr,
    tail: Ptr,
    rows: i32,
    heads: i32,
    base: i32,
    group: i32,
    ring: i32,
    rotary: i32,
    stride: i32,
    eps: f32,
}

unsafe extern "C" {
    fn ampweave_qsa_update(stream: Ptr, call: *const Update) -> i32;
    fn ampweave_qsa_update_short(stream: Ptr, calls: *const Update, count: i32) -> i32;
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
    fn ampweave_qsa_score_and_select(
        stream: Ptr,
        queries: Const,
        keys: Const,
        scores: Ptr,
        winners: Ptr,
        rows: i32,
        budget: i32,
        base: i32,
        group: i32,
        first: i32,
        count: i32,
        prune: i32,
    ) -> i32;
    fn ampweave_qsa_select_paged(
        stream: Ptr,
        queries: Const,
        pool: Const,
        pages: Const,
        scores: Ptr,
        scratch: Ptr,
        winners: Ptr,
        rows: i32,
        budget: i32,
        base: i32,
    ) -> i32;
    fn ampweave_qsa_select_paged_tile(
        stream: Ptr,
        queries: Const,
        pool: Const,
        pages: Const,
        scores: Ptr,
        winners: Ptr,
        rows: i32,
        budget: i32,
        base: i32,
        first: i32,
        count: i32,
        prune: i32,
    ) -> i32;
}

pub struct Indexer {
    spec: IndexLayout,
    qk: Matrix,
    norm_q: Half,
    norm_k: Half,
    frequencies: CudaSlice<f32>,
}

pub struct Cache {
    spec: IndexLayout,
    capacity: usize,
    ring_rows: usize,
    rewind: usize,
    ends: Vec<Option<usize>>,
    pool: Half,
    ring: Half,
}

pub struct Workspace {
    spec: IndexLayout,
    rows: usize,
    projected: usize,
    stride: usize,
    score_queries: bool,
    linear: Projections,
    qk: Half,
    q: Half,
    queries: Half,
    tile: Half,
    scores: CudaSlice<f32>,
    winners: CudaSlice<u64>,
}

pub struct Span<'a> {
    pub rows: Range<usize>,
    pub position: usize,
    pub slot: usize,
    /// New slot or restore at an immutable full-page boundary.
    pub reset: bool,
    pub pages: &'a PageTable,
}

pub struct Selection<'a> {
    pub(in crate::native) winners: CudaView<'a, u64>,
    pub(in crate::native) blocks: usize,
    pub(in crate::native) group: usize,
    pub(in crate::native) rows: Range<usize>,
    pub(in crate::native) base: usize,
    pub(in crate::native) pages: &'a PageTable,
}

impl Selection<'_> {
    pub(super) fn slabs(&self, width: usize) -> impl Iterator<Item = Self> + '_ {
        (0..self.rows.len()).step_by(width).map(move |start| {
            let end = (start + width).min(self.rows.len());
            Self {
                winners: self.winners.slice(start * self.blocks..end * self.blocks),
                rows: self.rows.start + start..self.rows.start + end,
                base: self.base + start,
                blocks: self.blocks,
                group: self.group,
                pages: self.pages,
            }
        })
    }

    /// A diagnostic view of logical pool IDs. Dense rows bypass the selector.
    pub fn inspect_pools(&self, gpu: &Gpu) -> Result<Vec<Vec<u32>>> {
        let n = self.rows.len();
        let keys = if (self.base + n) / self.group > self.blocks {
            gpu.download_view(&self.winners)?
        } else {
            Vec::new()
        };
        Ok((0..n)
            .map(|r| {
                let visible = (self.base + r + 1) / self.group;
                if visible <= self.blocks {
                    (0..visible as u32).collect()
                } else {
                    keys[r * self.blocks..(r + 1) * self.blocks]
                        .iter()
                        .map(|&key| u32::MAX - key as u32)
                        .collect()
                }
            })
            .collect())
    }
}

impl Indexer {
    pub fn load(
        gpu: &Gpu,
        archive: &WeightArchive,
        prefix: &str,
        spec: IndexLayout,
    ) -> Result<Self> {
        spec.validate()?;
        let norm = |k| {
            gpu.upload(&half_words(
                archive,
                &format!("{prefix}.{k}_layernorm.weight"),
                &[spec.width],
            )?)
        };
        let freq = (0..spec.rotary / 2)
            .map(|i| (spec.theta as f64).powf(-2. * i as f64 / spec.rotary as f64) as f32)
            .collect::<Vec<_>>();
        Ok(Self {
            spec,
            qk: Matrix::load(
                gpu,
                archive,
                &format!("{prefix}.index_qk_proj"),
                spec.hidden,
                (spec.heads + 1) * spec.width,
            )?,
            norm_q: norm("q")?,
            norm_k: norm("k")?,
            frequencies: gpu.upload(&freq)?,
        })
    }

    pub fn cache(&self, gpu: &Gpu, capacity: usize, slots: usize, rewind: usize) -> Result<Cache> {
        ensure!(
            (PAGE..=i32::MAX as usize).contains(&capacity)
                && capacity.is_multiple_of(PAGE)
                && (1..=64).contains(&slots)
                && rewind <= 32,
            "invalid Flash Next index cache geometry"
        );
        let s = self.spec;
        let ring_rows = s.group - 1 + rewind;
        Ok(Cache {
            spec: s,
            capacity,
            ring_rows,
            rewind,
            ends: vec![None; slots],
            pool: gpu.zeros(capacity / s.group * s.width)?,
            ring: gpu.zeros(slots * ring_rows * s.width)?,
        })
    }

    pub fn workspace(&self, gpu: &Gpu, rows: usize) -> Result<Workspace> {
        ensure!(
            (1..=4096).contains(&rows),
            "invalid Flash Next index workspace rows"
        );
        let s = self.spec;
        let slab = rows.min(SLAB);
        let selection_rows = rows.min(if self.compact_geometry() {
            WIDE_SLAB
        } else {
            SLAB
        });
        Ok(Workspace {
            spec: s,
            rows,
            projected: 0,
            stride: 0,
            score_queries: false,
            linear: Projections::new(gpu, &[&self.qk], rows, true)?,
            qk: gpu.zeros(rows * (s.heads + 1) * s.width)?,
            q: gpu.zeros(rows * s.heads * s.width)?,
            queries: gpu.zeros(slab * s.heads * s.width)?,
            tile: gpu.zeros(TILE * s.width)?,
            scores: gpu.zeros(slab * s.heads * TILE)?,
            winners: gpu.zeros(selection_rows * s.blocks)?,
        })
    }

    fn compact_geometry(&self) -> bool {
        (self.spec.heads, self.spec.width) == (4, 128)
    }

    fn compact(&self, gpu: &Gpu) -> bool {
        gpu.use_compact_qsa && gpu.stable_fp16_matmul && self.compact_geometry()
    }

    pub(super) fn selection_rows(&self, gpu: &Gpu) -> usize {
        if gpu.use_wide_qsa && self.compact(gpu) {
            WIDE_SLAB
        } else {
            SLAB
        }
    }

    pub fn project(&self, gpu: &Gpu, w: &mut Workspace, x: &Half, rows: usize) -> Result<()> {
        self.project_for(gpu, w, x, rows, true)
    }

    pub(super) fn needs_queries(&self, end: usize) -> bool {
        end / self.spec.group > self.spec.blocks
    }

    pub(super) fn project_for(
        &self,
        gpu: &Gpu,
        w: &mut Workspace,
        x: &Half,
        rows: usize,
        score_queries: bool,
    ) -> Result<()> {
        let s = self.spec;
        ensure!(
            s == w.spec && rows > 0 && rows <= w.rows && rows <= x.len() / s.hidden,
            "invalid Flash Next projection spans"
        );
        w.projected = 0;
        let full = (s.heads + 1) * s.width;
        w.stride = if !score_queries
            && self.qk.half_fixed_span(
                gpu,
                &mut w.linear,
                x,
                &mut w.qk,
                rows,
                full - s.width..full,
            )? {
            s.width
        } else {
            self.qk.half(gpu, &mut w.linear, x, &mut w.qk, rows)?;
            full
        };
        w.score_queries = score_queries;
        w.projected = rows;
        Ok(())
    }

    fn prepare_append(
        &self,
        gpu: &Gpu,
        w: &mut Workspace,
        cache: &mut Cache,
        span: &Span,
    ) -> Result<Update> {
        let s = self.spec;
        let end = span
            .position
            .checked_add(span.rows.len())
            .context("QSA position overflow")?;
        ensure!(
            s == w.spec
                && s == cache.spec
                && !span.rows.is_empty()
                && span.rows.end <= w.projected
                && span.slot < cache.ends.len()
                && cache.capacity == span.pages.capacity
                && end <= cache.capacity
                && end.div_ceil(PAGE) <= span.pages.len(),
            "invalid Flash Next index append spans"
        );
        if span.reset {
            ensure!(
                span.position.is_multiple_of(PAGE),
                "QSA prefix ends inside a page"
            );
        } else {
            let previous = cache.ends[span.slot].context("QSA slot has no live history")?;
            ensure!(
                span.position <= previous && previous - span.position <= cache.rewind,
                "QSA rewind exceeds live raw key history"
            );
        }
        let row = span.rows.start;
        let score = w.score_queries && self.needs_queries(end);
        Ok(Update {
            qk: gpu.read(&w.qk).wrapping_byte_add(2 * row * w.stride),
            q_norm: gpu.read(&self.norm_q),
            k_norm: gpu.read(&self.norm_k),
            freq: gpu.read(&self.frequencies),
            pages: gpu.read_view(&span.pages.device_view()),
            query: if score {
                gpu.write(&mut w.q)
                    .wrapping_byte_add(2 * row * s.heads * s.width)
            } else {
                ptr::null_mut()
            },
            pool: gpu.write(&mut cache.pool),
            tail: gpu
                .write(&mut cache.ring)
                .wrapping_byte_add(2 * span.slot * cache.ring_rows * s.width),
            rows: span.rows.len() as i32,
            heads: s.heads as i32,
            base: span.position as i32,
            group: s.group as i32,
            ring: cache.ring_rows as i32,
            rotary: s.rotary as i32,
            stride: w.stride as i32,
            eps: s.eps,
        })
    }

    pub fn append(
        &self,
        gpu: &Gpu,
        w: &mut Workspace,
        cache: &mut Cache,
        span: &Span,
    ) -> Result<()> {
        let call = self.prepare_append(gpu, w, cache, span)?;
        status(
            unsafe { ampweave_qsa_update(gpu.raw(), &call) },
            "Flash Next QSA cache append",
        )?;
        cache.ends[span.slot] = Some((call.base + call.rows) as usize);
        Ok(())
    }

    /// The trunk has already validated distinct writable pages and state slots.
    pub(super) fn try_append_short(
        &self,
        gpu: &Gpu,
        w: &mut Workspace,
        cache: &mut Cache,
        batch: &[Span<'_>],
    ) -> Result<bool> {
        if !gpu.use_sm80_qwen4_prefetch
            || !self.compact_geometry()
            || self.spec.group != 4
            || batch.iter().any(|span| span.rows.len() > SHORT_ROWS)
        {
            return Ok(false);
        }
        for spans in batch.chunks(SHORT_LANES) {
            let mut calls = [Update::default(); SHORT_LANES];
            for (span, call) in spans.iter().zip(&mut calls) {
                *call = self.prepare_append(gpu, w, cache, span)?;
            }
            status(
                unsafe { ampweave_qsa_update_short(gpu.raw(), calls.as_ptr(), spans.len() as i32) },
                "Flash Next batched QSA cache append",
            )?;
            for (span, call) in spans.iter().zip(&calls) {
                cache.ends[span.slot] = Some((call.base + call.rows) as usize);
            }
        }
        Ok(true)
    }

    /// Retain the best complete pools for a group of queries on the device.
    pub fn select<'a>(
        &self,
        gpu: &Gpu,
        w: &'a mut Workspace,
        cache: &Cache,
        span: &Span<'a>,
        within: Range<usize>,
        spare: Option<&mut CudaSlice<f32>>,
    ) -> Result<Selection<'a>> {
        self.select_with_rank_scratch(gpu, w, cache, span, within, spare, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn select_with_rank_scratch<'a>(
        &self,
        gpu: &Gpu,
        w: &'a mut Workspace,
        cache: &Cache,
        span: &Span<'a>,
        within: Range<usize>,
        spare: Option<&mut CudaSlice<f32>>,
        experts: Option<&mut CudaSlice<u8>>,
    ) -> Result<Selection<'a>> {
        let s = self.spec;
        let rows = within.len();
        let end = span
            .position
            .checked_add(span.rows.len())
            .context("QSA position overflow")?;
        ensure!(
            s == w.spec
                && s == cache.spec
                && cache.ends.get(span.slot) == Some(&Some(end))
                && cache.capacity == span.pages.capacity
                && within.end <= span.rows.len()
                && span.rows.end <= w.projected
                && (1..=self.selection_rows(gpu)).contains(&rows)
                && rows * s.blocks <= w.winners.len()
                && end.div_ceil(PAGE) <= span.pages.len(),
            "invalid Flash Next index selection rows"
        );
        let base = span.position + within.start;
        let row = span.rows.start + within.start;
        let count_visible = (base + rows) / s.group;
        let selection = |winners: &'a CudaSlice<u64>| Selection {
            winners: winners.slice(..rows * s.blocks),
            blocks: s.blocks,
            group: s.group,
            rows: row..row + rows,
            base,
            pages: span.pages,
        };
        if count_visible > s.blocks {
            ensure!(
                w.score_queries,
                "Flash Next selection needs projected queries"
            );
            let compact = self.compact(gpu);
            // Dense leading rows do not consume winner records.
            let skip = if rows > SLAB {
                dense_prefix_rows(base, s.blocks, s.group)
            } else {
                0
            };
            let scored = rows - skip;
            let len = scored * s.heads * s.width;
            let start = (row + skip) * s.heads * s.width;
            let queries = w.q.slice(start..start + len);
            let pages = gpu.read_view(&span.pages.device_view());
            let paged = compact && gpu.use_paged_qsa && s.group == 4;
            let rank_plan = || {
                let plan = |bytes| {
                    rank_bands(
                        scored,
                        count_visible,
                        s.blocks,
                        rows <= SLAB,
                        w.scores.len() * 4,
                        w.tile.len() * 2,
                        bytes,
                    )
                };
                let output_bytes = spare.as_ref().map_or(0, |buf| buf.len() * 4);
                let incumbent = plan(output_bytes);
                if let Some(experts) = experts.as_ref()
                    && experts.len() > output_bytes
                    && incumbent.is_none_or(|(width, _)| width < scored)
                    && let Some((band, RankStorage::Borrowed)) = plan(experts.len())
                    && incumbent.is_none_or(|(width, _)| band > width)
                {
                    Some((band, RankStorage::Borrowed, true))
                } else {
                    incumbent.map(|(band, storage)| (band, storage, false))
                }
            };
            if paged
                && !gpu.use_pruned_qsa
                && count_visible > TILE
                && let Some((band, storage, use_experts)) = rank_plan()
                && (base + skip + band) / s.group > TILE
            {
                let (scores, ranks) = match storage {
                    RankStorage::Separate => {
                        (gpu.write(&mut w.scores), Some(gpu.write(&mut w.tile)))
                    }
                    RankStorage::Gather => (gpu.write(&mut w.tile), None),
                    RankStorage::Borrowed => {
                        let scratch = if use_experts {
                            gpu.write(experts.context("missing Flash Next expert scratch")?)
                        } else {
                            gpu.write(spare.context("missing Flash Next output scratch")?)
                        };
                        (scratch, None)
                    }
                };
                let width = s.heads * s.width;
                for first in (0..scored).step_by(band) {
                    let end = (first + band).min(scored);
                    let count = end - first;
                    let at = base + skip + first;
                    let pools = (at + count) / s.group;
                    let rank_ptr = ranks.unwrap_or_else(|| {
                        scores.wrapping_byte_add((2 * count * pools).next_multiple_of(8))
                    });
                    let query = queries.slice(first * width..end * width);
                    let mut winners = w
                        .winners
                        .slice_mut((skip + first) * s.blocks..(skip + end) * s.blocks);
                    status(
                        unsafe {
                            ampweave_qsa_select_paged(
                                gpu.raw(),
                                gpu.read_view(&query),
                                gpu.read(&cache.pool),
                                pages,
                                scores,
                                rank_ptr,
                                gpu.write(&mut winners),
                                count as i32,
                                s.blocks as i32,
                                at as i32,
                            )
                        },
                        "Flash Next paged QSA scores and ranking",
                    )?;
                }
                return Ok(selection(&w.winners));
            }
            if !compact {
                gpu.stream
                    .memcpy_dtod(&queries, &mut w.queries.slice_mut(..len))?;
            }
            for first in (0..count_visible).step_by(TILE) {
                let count = (count_visible - first).min(TILE);
                let keys = if paged {
                    let Some(words) = span.pages.runs.pooled_words(first, count, s.group, s.width)
                    else {
                        status(
                            unsafe {
                                ampweave_qsa_select_paged_tile(
                                    gpu.raw(),
                                    gpu.read_view(&queries),
                                    gpu.read(&cache.pool),
                                    pages,
                                    gpu.write(&mut w.scores),
                                    gpu.write(
                                        &mut w.winners.slice_mut(skip * s.blocks..rows * s.blocks),
                                    ),
                                    scored as i32,
                                    s.blocks as i32,
                                    (base + skip) as i32,
                                    first as i32,
                                    count as i32,
                                    gpu.use_pruned_qsa as i32,
                                )
                            },
                            "Flash Next paged QSA tile",
                        )?;
                        continue;
                    };
                    cache.pool.slice(words)
                } else {
                    span.pages.runs.keys(
                        gpu,
                        &cache.pool,
                        pages,
                        &mut w.tile,
                        first..first + count,
                        (s.group, s.width),
                    )?
                };
                if compact {
                    // Four FP32 scores per original row fit eight compact u16 rows.
                    status(
                        unsafe {
                            ampweave_qsa_score_and_select(
                                gpu.raw(),
                                gpu.read_view(&queries),
                                gpu.read_view(&keys),
                                gpu.write(&mut w.scores),
                                gpu.write(
                                    &mut w.winners.slice_mut(skip * s.blocks..rows * s.blocks),
                                ),
                                scored as i32,
                                s.blocks as i32,
                                (base + skip) as i32,
                                s.group as i32,
                                first as i32,
                                count as i32,
                                gpu.use_pruned_qsa as i32,
                            )
                        },
                        "Flash Next compact QSA scores",
                    )?;
                    continue;
                }
                gpu.gemm_view(
                    &w.queries,
                    &keys,
                    &mut w.scores,
                    (rows * s.heads, s.width, count),
                    true,
                    true,
                )?;
                status(
                    unsafe {
                        ampweave_glm5_top_pools(
                            gpu.raw(),
                            gpu.read(&w.scores),
                            ptr::null(),
                            gpu.write(&mut w.winners),
                            rows as i32,
                            s.heads as i32,
                            s.width as i32,
                            s.blocks as i32,
                            base as i32,
                            s.group as i32,
                            first as i32,
                            count as i32,
                        )
                    },
                    "Flash Next QSA top pools",
                )?;
            }
        }
        Ok(selection(&w.winners))
    }
}

impl Cache {
    pub fn bytes(&self) -> usize {
        (self.pool.len() + self.ring.len()) * 2
    }
}

impl Workspace {
    /// Read the loaded projection before the indexer's normalization and pooling.
    pub fn inspect_projection(&self, gpu: &Gpu) -> Result<Vec<u16>> {
        gpu.download_prefix(&self.qk, self.projected * self.stride)
    }
}
