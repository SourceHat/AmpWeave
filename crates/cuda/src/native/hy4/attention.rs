//! Gated HY4 MLA over bounded selections from a compact, scheduler-owned pool.
use super::IndexedSelection;
use crate::native::{Const, Gpu, Ptr, inkling::loader::Stager, status};
use ampweave_core::{
    deepseek::WindowPlan,
    hy4::{DraftConfig, Text},
    model::{Dtype, WeightArchive},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::collections::HashSet;

pub(super) mod correction;

const LATENT: usize = 512;
const ROTARY: usize = 64;
const KEY: usize = LATENT + ROTARY;
const MAX_KEYS: usize = 8192;
const MAX_ROWS: usize = 4096;
type Bf = CudaSlice<u16>;

#[repr(C)]
struct Geometry {
    rows: i32,
    projection_rows: i32,
    heads: i32,
    nope: i32,
    value: i32,
    keys: i32,
    tile: i32,
    selection_stride: i32,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Call {
    cache: Const,
    selected: Const,
    private_keys: Const,
    query: Const,
    projection: Const,
    sink: Const,
    phases: Const,
    headwise: Ptr,
    latent: Ptr,
    rotated: Ptr,
    gathered: Ptr,
    prob: Ptr,
    scores: Ptr,
    weighted: Ptr,
}

unsafe extern "C" {
    fn ampweave_hy4_cache_write(
        stream: Ptr,
        raw: Const,
        norm: Const,
        positions: Const,
        table: Const,
        phases: Ptr,
        slots: Const,
        cache: Ptr,
        rows: i32,
        eps: f32,
    ) -> i32;
    fn ampweave_hy4_cache_copy(stream: Ptr, cache: Ptr, pairs: Const, count: i32) -> i32;
    fn ampweave_hy4_draft_keys(
        stream: Ptr,
        raw: Const,
        norm: Const,
        positions: Const,
        table: Const,
        phases: Ptr,
        keys: Ptr,
        rows: i32,
        eps: f32,
    ) -> i32;
    fn ampweave_hy4_draft_selection(
        stream: Ptr,
        recall: Const,
        width: i32,
        selected: Ptr,
        stride: i32,
        first: i32,
        rows: i32,
        causal: i32,
    ) -> i32;
    fn ampweave_hy4_attention(
        stream: Ptr,
        blas: Ptr,
        call: *const Call,
        g: *const Geometry,
        row_keys: *const i32,
        stable_projections: bool,
        stable_reads: bool,
    ) -> i32;
    fn ampweave_hy4_gate(
        stream: Ptr,
        gate: Ptr,
        attended: Const,
        rows: i32,
        projection_rows: i32,
        heads: i32,
        value: i32,
    ) -> i32;
    fn ampweave_hy4_copy_heads(
        stream: Ptr,
        out: Ptr,
        src: Const,
        rows: i32,
        heads: i32,
        width: i32,
    ) -> i32;
}

fn copy_headwise(
    g: &Gpu,
    src: &Bf,
    out: &mut Bf,
    rows: usize,
    heads: usize,
    width: usize,
) -> Result<()> {
    ensure!(
        rows * heads * width <= src.len().min(out.len()),
        "invalid HY4 output head span"
    );
    status(
        unsafe {
            ampweave_hy4_copy_heads(
                g.raw(),
                g.write(out),
                g.read(src),
                rows as i32,
                heads as i32,
                width as i32,
            )
        },
        "HY4 attention head layout",
    )
}

pub struct Q8Cache {
    slots: usize,
    data: CudaSlice<u8>,
}

impl Q8Cache {
    pub const ROW_BYTES: usize = LATENT + LATENT / 16 + 2 * ROTARY;

    /// Physical slots are independent of sequence identity and rotary position.
    pub fn new(g: &Gpu, slots: usize) -> Result<Self> {
        ensure!(
            (1..=i32::MAX as usize).contains(&slots),
            "invalid HY4 Q8 cache capacity"
        );
        let bytes = slots
            .checked_mul(Self::ROW_BYTES)
            .context("HY4 Q8 cache byte count overflow")?;
        Ok(Self {
            slots,
            data: g.zeros(bytes)?,
        })
    }

    pub fn encoded(&self) -> &CudaSlice<u8> {
        &self.data
    }

    /// Publish staged window rows or fork private rows. Shared pages stay put.
    pub fn copy_rows(&mut self, g: &Gpu, copies: &[(usize, usize)]) -> Result<()> {
        if copies.is_empty() {
            return Ok(());
        }
        let mut dest = HashSet::with_capacity(copies.len());
        let mut pairs = Vec::new();
        for &(src, dst) in copies {
            ensure!(
                src < self.slots && dst < self.slots && dest.insert(dst),
                "invalid HY4 Q8 cache copy"
            );
            pairs.extend([src as i32, dst as i32]);
        }
        ensure!(
            copies.iter().all(|(src, _)| !dest.contains(src)),
            "overlapping HY4 Q8 cache copies"
        );
        let pairs = g.upload(&pairs)?;
        status(
            unsafe {
                ampweave_hy4_cache_copy(
                    g.raw(),
                    g.write(&mut self.data),
                    g.read(&pairs),
                    copies.len().try_into()?,
                )
            },
            "copy HY4 cache rows",
        )
    }
}

/// The caller resolves logical selections against a causal page or window plan.
/// Physical slot numbers alone cannot identify a request or its logical time.
pub struct AttentionBatch {
    capacity: usize,
    width: usize,
    positions: Vec<u32>,
    write: Vec<i32>,
    selected: Vec<i32>,
    row_keys: Vec<i32>,
}

pub(super) struct DeviceRows {
    pub(super) positions: CudaSlice<u32>,
    pub(super) write: CudaSlice<i32>,
    pub(super) max_position: u32,
}

impl DeviceRows {
    pub(super) fn upload(g: &Gpu, positions: &[u32], write: &[i32]) -> Result<Self> {
        Ok(Self {
            positions: g.upload(positions)?,
            write: g.upload(write)?,
            max_position: positions.iter().copied().max().unwrap_or_default(),
        })
    }
}

pub(super) struct UploadedAttention<'a> {
    batch: &'a AttentionBatch,
    rows: DeviceRows,
    selected: CudaSlice<i32>,
}

impl AttentionBatch {
    pub fn new(
        capacity: usize,
        positions: &[[u32; 3]],
        write: &[usize],
        selected: &[&[usize]],
    ) -> Result<Self> {
        let rows = positions.len();
        ensure!(
            (1..=i32::MAX as usize).contains(&capacity)
                && (1..=MAX_ROWS).contains(&rows)
                && write.len() == rows
                && selected.len() == rows,
            "invalid HY4 attention batch span"
        );
        let keys = selected.iter().map(|s| s.len()).max().unwrap_or(0);
        ensure!(keys <= MAX_KEYS, "HY4 attention selection is too wide");
        let width = keys.max(1).next_multiple_of(16);
        let mut seen = HashSet::with_capacity(keys.max(rows));
        ensure!(
            write.iter().all(|&p| p < capacity && seen.insert(p)),
            "invalid or repeated HY4 cache write"
        );
        let mut indices = Vec::with_capacity(rows * width);
        for row in selected {
            seen.clear();
            for &p in *row {
                ensure!(
                    p < capacity && seen.insert(p),
                    "invalid or repeated HY4 cache selection"
                );
                indices.push(p as i32);
            }
            indices.resize(indices.len() + width - row.len(), -1);
        }
        Ok(Self {
            capacity,
            width,
            positions: positions.as_flattened().to_vec(),
            write: write.iter().map(|&p| p as i32).collect(),
            selected: indices,
            row_keys: selected
                .iter()
                .map(|row| row.len().max(1).next_multiple_of(16) as i32)
                .collect(),
        })
    }

    pub fn window(plan: &WindowPlan, positions: &[[u32; 3]]) -> Result<Self> {
        let rows = plan.positions().len();
        let window = plan.shape().width();
        ensure!(
            rows <= MAX_ROWS && window <= MAX_KEYS && positions.len() == rows,
            "invalid HY4 sliding attention batch"
        );
        let write = (0..rows)
            .map(|r| plan.staging_slot(r).expect("valid window row") as i32)
            .collect::<Vec<_>>();
        let row_keys = plan
            .positions()
            .iter()
            .map(|&p| (p as usize + 1).min(window).next_multiple_of(16) as i32)
            .collect::<Vec<_>>();
        let width = row_keys.iter().copied().max().context("empty HY4 window")? as usize;
        let mut selected = Vec::with_capacity(rows * width);
        // WindowPlan validates the requests and yields unique slots in causal order.
        for r in 0..rows {
            selected.extend(plan.visible(r).expect("valid window row").map(|p| p as i32));
            selected.resize((r + 1) * width, -1);
        }
        Ok(Self {
            capacity: plan.shape().rows(),
            width,
            positions: positions.as_flattened().to_vec(),
            write,
            selected,
            row_keys,
        })
    }

    pub(super) fn upload(&self, g: &Gpu) -> Result<UploadedAttention<'_>> {
        Ok(UploadedAttention {
            batch: self,
            rows: DeviceRows::upload(g, &self.positions, &self.write)?,
            selected: g.upload(&self.selected)?,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Shape {
    hidden: usize,
    q_rank: usize,
    heads: usize,
    nope: usize,
    value: usize,
}

pub struct AttentionWeights {
    s: Shape,
    context: usize,
    eps: f32,
    q_a: Bf,
    q_norm: Bf,
    q_b: Bf,
    kv_a: Bf,
    kv_norm: Bf,
    kv_b: Bf,
    gate: Bf,
    out: Bf,
    norm: Bf,
    sinks: CudaSlice<f32>,
    // Each pair is the FP32 frequency bits and its position axis.
    rotary: CudaSlice<u32>,
}

pub struct AttentionWorkspace {
    s: Shape,
    rows: usize,
    keys: usize,
    tile: usize,
    query_tile_limit: Option<std::num::NonZeroUsize>,
    serial_key_widths: bool,
    stable_reads: bool,
    q_a: Bf,
    q_resid: Bf,
    q: Bf,
    kv: Bf,
    phase: Bf,
    headwise: Bf,
    latent: Bf,
    rotated: CudaSlice<u16>,
    gathered: CudaSlice<u16>,
    prob: CudaSlice<u16>,
    scores: CudaSlice<f32>,
    weighted: CudaSlice<f32>,
    gate: Bf,
    out: Bf,
    norm: Bf,
}

struct Layout {
    shape: Shape,
    latent: usize,
    rotary: usize,
    context: usize,
    eps: f32,
}

/// One request's last committed recall and the positions of its draft block.
pub struct DraftSpan<'a> {
    pub recalled: &'a DraftRecall,
    pub positions: &'a [[u32; 3]],
}

pub struct DraftRecall {
    pub(super) capacity: usize,
    pub(super) slots: CudaSlice<i32>,
}

impl DraftRecall {
    /// Upload an explicit, bounds-checked selection for stand-alone probes.
    pub fn upload(g: &Gpu, cache: &Q8Cache, slots: &[Option<usize>]) -> Result<Self> {
        ensure!(
            (1..=MAX_KEYS).contains(&slots.len())
                && slots.iter().flatten().all(|&slot| slot < cache.slots),
            "invalid HY4 draft recall slots"
        );
        let slots = slots
            .iter()
            .map(|slot| slot.map_or(-1, |p| p as i32))
            .collect::<Vec<_>>();
        Ok(Self {
            capacity: cache.slots,
            slots: g.upload(&slots)?,
        })
    }
}

pub(super) fn rotary_table(base: f32, sections: [usize; 3]) -> Vec<u32> {
    (0..ROTARY / 2)
        .flat_map(|i| {
            let axis = i % 3;
            let axis = if axis != 0 && i < 3 * sections[axis] {
                axis as u32
            } else {
                0
            };
            [
                (1. / base.powf((2 * i) as f32 / ROTARY as f32)).to_bits(),
                axis,
            ]
        })
        .collect()
}

impl AttentionWeights {
    pub fn load(g: &Gpu, archive: &WeightArchive, text: &Text, layer: usize) -> Result<Self> {
        let attn = *text
            .layer_types
            .get(layer)
            .context("HY4 attention layer is outside the trunk")?;
        let (heads, nope, rotary, value) = text.head_shape(attn);
        let layout = Layout {
            shape: Shape {
                hidden: text.hidden_size,
                q_rank: text.q_lora_rank,
                heads,
                nope,
                value,
            },
            latent: text.kv_lora_rank,
            rotary,
            context: text.max_position_embeddings,
            eps: text.rms_norm_eps,
        };
        Self::load_layout(g, archive, layer, layout, text.rope(attn)?)
    }

    pub fn load_draft(
        g: &Gpu,
        archive: &WeightArchive,
        config: &DraftConfig,
        layer: usize,
    ) -> Result<Self> {
        let layout = Layout {
            shape: Shape {
                hidden: config.hidden_size,
                q_rank: config.q_lora_rank,
                heads: config.num_attention_heads,
                nope: config.qk_nope_head_dim,
                value: config.v_head_dim,
            },
            latent: config.kv_lora_rank,
            rotary: config.qk_rope_head_dim,
            context: config.max_position_embeddings,
            eps: config.rms_norm_eps,
        };
        Self::load_layout(g, archive, layer, layout, &config.rope_parameters)
    }

    fn load_layout(
        g: &Gpu,
        archive: &WeightArchive,
        layer: usize,
        layout: Layout,
        rope: &ampweave_core::hy4::Rope,
    ) -> Result<Self> {
        let s @ Shape {
            hidden,
            q_rank,
            heads,
            nope,
            value,
        } = layout.shape;
        let eps = layout.eps;
        ensure!(
            cfg!(target_endian = "little")
                && layout.latent == LATENT
                && layout.rotary == ROTARY
                && (1..=128).contains(&heads)
                && [nope, value]
                    .into_iter()
                    .all(|n| (32..=512).contains(&n) && n.is_multiple_of(32))
                && (1..=16384).contains(&hidden)
                && (1..=4096).contains(&q_rank)
                && eps.is_finite()
                && eps > 0.
                && rope.mrope_interleaved
                && rope.mrope_section.iter().all(|&n| n <= ROTARY / 2)
                && rope.mrope_section.iter().sum::<usize>() == ROTARY / 2
                && (rope.rope_theta as f32).is_finite()
                && rope.rope_theta > 0.,
            "unsupported HY4 MLA geometry"
        );
        let name = |suffix| format!("model.layers.{layer}.self_attn.{suffix}");
        let mut stager = Stager::new(g)?;
        let mut bf = |suffix, shape: &[usize]| {
            let key = name(suffix);
            archive.require(&key, Dtype::Bf16, shape)?;
            stager.upload(
                &mut archive.open_tensor(&key)?,
                archive.tensor(&key)?.byte_len().try_into()?,
                |_| Ok(()),
            )
        };
        let sink = name("learnable_sink_param");
        archive.require(&sink, Dtype::F32, &[heads])?;
        let sink = archive
            .read(&sink)?
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect::<Vec<_>>();
        ensure!(
            sink.iter().all(|x| x.is_finite()),
            "invalid HY4 attention sink"
        );
        Ok(Self {
            s,
            context: layout.context,
            eps,
            q_a: bf("q_a_proj.weight", &[q_rank, hidden])?,
            q_norm: bf("q_a_layernorm.weight", &[q_rank])?,
            q_b: bf("q_b_proj.weight", &[heads * (nope + ROTARY), q_rank])?,
            kv_a: bf("kv_a_proj_with_mqa.weight", &[KEY, hidden])?,
            kv_norm: bf("kv_a_layernorm.weight", &[LATENT])?,
            kv_b: bf("kv_b_proj.weight", &[heads * (nope + value), LATENT])?,
            gate: bf("linear_gate.weight", &[heads * value, hidden])?,
            out: bf("o_proj.weight", &[hidden, heads * value])?,
            norm: bf("post_proj_norm.weight", &[hidden])?,
            sinks: g.upload(&sink)?,
            rotary: g.upload(&rotary_table(rope.rope_theta as f32, rope.mrope_section))?,
        })
    }

    pub fn workspace(&self, g: &Gpu, rows: usize, max_keys: usize) -> Result<AttentionWorkspace> {
        AttentionWorkspace::new(g, self.s, rows, max_keys)
    }

    pub fn project<'a, 'w>(
        &'a self,
        g: &'a Gpu,
        w: &'w mut AttentionWorkspace,
        input: &'a Bf,
        rows: usize,
    ) -> Result<Projected<'a, 'w>> {
        self.project_lanes(g, w, input, rows, &[])
    }

    /// Keep each packed lane's ordinary projection and read geometry.
    pub fn project_lanes<'a, 'w>(
        &'a self,
        g: &'a Gpu,
        w: &'w mut AttentionWorkspace,
        input: &'a Bf,
        rows: usize,
        lanes: &'a [usize],
    ) -> Result<Projected<'a, 'w>> {
        let s = self.s;
        ensure!(
            s == w.s && (1..=w.rows).contains(&rows) && rows <= input.len() / s.hidden,
            "invalid HY4 attention input or workspace"
        );
        g.gemm_bf16_lanes(
            input,
            &self.q_a,
            &mut w.q_a,
            (rows, s.hidden, s.q_rank),
            lanes,
        )?;
        g.norm(&w.q_a, &self.q_norm, &mut w.q_resid, rows, self.eps, false)?;
        g.gemm_bf16_lanes(
            &w.q_resid,
            &self.q_b,
            &mut w.q,
            (rows, s.q_rank, s.heads * (s.nope + ROTARY)),
            lanes,
        )?;
        g.gemm_bf16_lanes(input, &self.kv_a, &mut w.kv, (rows, s.hidden, KEY), lanes)?;
        Ok(Projected {
            weights: self,
            g,
            w,
            input,
            rows,
            lanes,
        })
    }
}

impl AttentionWorkspace {
    /// Limit concurrent attention reads without changing the projection geometry.
    pub fn limit_query_tile(&mut self, limit: std::num::NonZeroUsize) {
        self.set_query_tile_limit(Some(limit));
    }

    pub(super) fn set_query_tile_limit(&mut self, limit: Option<std::num::NonZeroUsize>) {
        self.query_tile_limit = limit;
    }

    /// Read each query with both the batch count and key width of a serial call.
    pub fn match_serial_reads(&mut self) {
        self.limit_query_tile(std::num::NonZeroUsize::MIN);
        self.set_serial_key_widths(true);
    }

    pub(super) fn set_serial_key_widths(&mut self, enabled: bool) {
        self.serial_key_widths = enabled;
    }

    /// Keep the score and value accumulation order fixed across query groups.
    pub fn set_stable_reads(&mut self, enabled: bool) {
        self.stable_reads = enabled;
    }

    fn new(g: &Gpu, s: Shape, rows: usize, max_keys: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_ROWS).contains(&rows) && (1..=MAX_KEYS).contains(&max_keys),
            "invalid HY4 MLA workspace span"
        );
        let keys = max_keys.next_multiple_of(16);
        let tile = rows.min(8).min(16384 / keys);
        Ok(unsafe {
            AttentionWorkspace {
                s,
                rows,
                keys,
                tile,
                query_tile_limit: None,
                serial_key_widths: false,
                stable_reads: false,
                q_a: g.overwritten(rows * s.q_rank)?,
                q_resid: g.overwritten(rows * s.q_rank)?,
                q: g.overwritten(rows * s.heads * (s.nope + ROTARY))?,
                kv: g.overwritten(rows * KEY)?,
                phase: g.overwritten(rows * ROTARY)?,
                headwise: g.overwritten(rows * s.heads * s.nope.max(s.value))?,
                latent: g.overwritten(rows * s.heads * LATENT)?,
                rotated: g.overwritten(rows * s.heads * KEY)?,
                gathered: g.overwritten(tile * keys * KEY)?,
                prob: g.overwritten(tile * s.heads * keys)?,
                scores: g.overwritten(tile * s.heads * keys)?,
                weighted: g.overwritten(tile * s.heads * LATENT)?,
                gate: g.overwritten(rows * s.heads * s.value)?,
                out: g.overwritten(rows * s.hidden)?,
                norm: g.overwritten(rows * s.hidden)?,
            }
        })
    }

    fn geometry(&self, rows: usize, keys: usize) -> Geometry {
        Geometry {
            rows: rows as i32,
            projection_rows: rows as i32,
            heads: self.s.heads as i32,
            nope: self.s.nope as i32,
            value: self.s.value as i32,
            keys: keys as i32,
            selection_stride: keys as i32,
            tile: self
                .query_tile_limit
                .map_or(self.tile, |n| self.tile.min(n.get())) as i32,
        }
    }

    fn call(
        &mut self,
        g: &Gpu,
        cache: &Q8Cache,
        selected: &CudaSlice<i32>,
        weights: (&Bf, &CudaSlice<f32>),
        private: Option<&Bf>,
    ) -> Call {
        Call {
            cache: g.read(&cache.data),
            selected: g.read(selected),
            private_keys: private.map_or(std::ptr::null(), |keys| g.read(keys)),
            query: g.read(&self.q),
            projection: g.read(weights.0),
            sink: g.read(weights.1),
            phases: g.read(&self.phase),
            headwise: g.write(&mut self.headwise),
            latent: g.write(&mut self.latent),
            rotated: g.write(&mut self.rotated),
            gathered: g.write(&mut self.gathered),
            prob: g.write(&mut self.prob),
            scores: g.write(&mut self.scores),
            weighted: g.write(&mut self.weighted),
        }
    }
}

pub struct Projected<'a, 'w> {
    weights: &'a AttentionWeights,
    g: &'a Gpu,
    w: &'w mut AttentionWorkspace,
    input: &'a Bf,
    rows: usize,
    lanes: &'a [usize],
}

impl<'w> Projected<'_, 'w> {
    pub(super) fn observe_projections(
        &self,
        mut observe: impl FnMut(&'static str, &Bf, usize) -> Result<()>,
    ) -> Result<()> {
        let s = self.weights.s;
        observe("attention_query_a", &self.w.q_a, s.q_rank)?;
        observe("attention_query_norm", &self.w.q_resid, s.q_rank)?;
        observe("attention_query_b", &self.w.q, s.heads * (s.nope + ROTARY))?;
        observe("attention_kv", &self.w.kv, KEY)
    }

    pub fn query_residual(&self) -> &CudaSlice<u16> {
        &self.w.q_resid
    }

    pub fn attend(self, cache: &mut Q8Cache, batch: &AttentionBatch) -> Result<&'w CudaSlice<u16>> {
        let uploaded = batch.upload(self.g)?;
        self.attend_uploaded(cache, &uploaded)
    }

    pub(super) fn attend_uploaded(
        self,
        cache: &mut Q8Cache,
        uploaded: &UploadedAttention<'_>,
    ) -> Result<&'w CudaSlice<u16>> {
        let batch = uploaded.batch;
        self.attend_slots(
            cache,
            batch.capacity,
            &uploaded.rows,
            (batch.width, &uploaded.selected, &batch.row_keys),
        )
    }

    pub fn attend_indexed(
        self,
        cache: &mut Q8Cache,
        batch: &IndexedSelection,
    ) -> Result<&'w CudaSlice<u16>> {
        self.attend_slots(
            cache,
            batch.capacity,
            &batch.rows,
            (batch.width, &batch.slots, &batch.row_keys),
        )
    }

    /// Draft rows share the committed selection and see only their own causal
    /// prefix of private keys. This function has no write access to the target pool.
    pub fn attend_draft(
        mut self,
        cache: &Q8Cache,
        spans: &[DraftSpan<'_>],
    ) -> Result<&'w CudaSlice<u16>> {
        let g = self.g;
        let w = &mut self.w;
        ensure!(
            cache.data.context().cu_ctx() == g.ctx.cu_ctx()
                && !spans.is_empty()
                && spans.iter().map(|s| s.positions.len()).sum::<usize>() == self.rows
                && spans.iter().all(|s| {
                    (1..=16).contains(&s.positions.len())
                        && s.recalled.capacity == cache.slots
                        && s.recalled.slots.context().cu_ctx() == g.ctx.cu_ctx()
                        && !s.recalled.slots.is_empty()
                        && s.recalled.slots.len() <= MAX_KEYS - s.positions.len()
                        && s.positions
                            .iter()
                            .flatten()
                            .all(|&p| (p as usize) < self.weights.context)
                }),
            "invalid HY4 draft attention spans"
        );
        let keys = spans
            .iter()
            .map(|s| s.recalled.slots.len() + s.positions.len())
            .max()
            .unwrap()
            .next_multiple_of(16);
        ensure!(keys <= w.keys, "HY4 draft recall exceeds scratch");
        let positions = g.upload(
            &spans
                .iter()
                .flat_map(|s| s.positions.iter().flatten().copied())
                .collect::<Vec<_>>(),
        )?;
        let mut local = unsafe { g.overwritten::<u16>(self.rows * KEY)? };
        status(
            unsafe {
                ampweave_hy4_draft_keys(
                    g.raw(),
                    g.read(&w.kv),
                    g.read(&self.weights.kv_norm),
                    g.read(&positions),
                    g.read(&self.weights.rotary),
                    g.write(&mut w.phase),
                    g.write(&mut local),
                    self.rows as i32,
                    self.weights.eps,
                )
            },
            "prepare private HY4 draft keys",
        )?;
        let mut selected = unsafe { g.overwritten::<i32>(self.rows * keys)? };
        let mut first = 0;
        for span in spans {
            let n = span.positions.len() as i32;
            status(
                unsafe {
                    ampweave_hy4_draft_selection(
                        g.raw(),
                        g.read(&span.recalled.slots),
                        span.recalled.slots.len() as i32,
                        g.write(&mut selected),
                        keys as i32,
                        first,
                        n,
                        1,
                    )
                },
                "combine committed HY4 recall and causal draft rows",
            )?;
            first += n;
        }
        self.read(cache, keys, &selected, Some(&local), None)
    }

    fn attend_slots(
        mut self,
        cache: &mut Q8Cache,
        capacity: usize,
        meta: &DeviceRows,
        (keys, selected, widths): (usize, &CudaSlice<i32>, &[i32]),
    ) -> Result<&'w CudaSlice<u16>> {
        let (weights, g, w, rows) = (self.weights, self.g, &mut self.w, self.rows);
        let ctx = g.ctx.cu_ctx();
        ensure!(
            capacity == cache.slots
                && meta.write.len() == rows
                && meta.positions.len() == rows * 3
                && (1..=w.keys).contains(&keys)
                && selected.len() == rows * keys
                && widths.len() == rows
                && (meta.max_position as usize) < weights.context
                && meta.positions.context().cu_ctx() == ctx
                && selected.context().cu_ctx() == ctx
                && cache.data.context().cu_ctx() == ctx,
            "HY4 attention selection does not match cache or query"
        );
        let rows_i = rows as i32;
        status(
            unsafe {
                ampweave_hy4_cache_write(
                    g.raw(),
                    g.read(&w.kv),
                    g.read(&weights.kv_norm),
                    g.read(&meta.positions),
                    g.read(&weights.rotary),
                    g.write(&mut w.phase),
                    g.read(&meta.write),
                    g.write(&mut cache.data),
                    rows_i,
                    weights.eps,
                )
            },
            "encode HY4 H32 Q8 cache",
        )?;
        self.read(cache, keys, selected, None, Some(widths))
    }

    fn read(
        self,
        cache: &Q8Cache,
        keys: usize,
        selected: &CudaSlice<i32>,
        private: Option<&Bf>,
        row_keys: Option<&[i32]>,
    ) -> Result<&'w Bf> {
        let Self {
            weights,
            g,
            w,
            input,
            rows,
            lanes,
        } = self;
        let s = weights.s;
        let mut geom = w.geometry(rows, keys);
        geom.projection_rows = g.matmul_width(rows, w.rows, w.rows) as i32;
        let call = w.call(g, cache, selected, (&weights.kv_b, &weights.sinks), private);
        let read = |call: &Call,
                    geom: &Geometry,
                    row_keys: Option<&[i32]>,
                    stable_projections,
                    stable_reads| {
            status(
                unsafe {
                    ampweave_hy4_attention(
                        g.raw(),
                        g.blas,
                        call,
                        geom,
                        row_keys.map_or(std::ptr::null(), <[i32]>::as_ptr),
                        stable_projections,
                        stable_reads,
                    )
                },
                "HY4 absorbed Q8 attention",
            )
        };
        let gate = |gate, attn, geom: &Geometry| {
            status(
                unsafe {
                    ampweave_hy4_gate(
                        g.raw(),
                        gate,
                        attn,
                        geom.rows,
                        geom.projection_rows,
                        geom.heads,
                        geom.value,
                    )
                },
                "HY4 BF16 attention gate",
            )
        };
        let width = s.heads * s.value;
        if lanes.is_empty() {
            let trim = if w.serial_key_widths || w.stable_reads {
                row_keys
            } else {
                None
            };
            read(&call, &geom, trim, g.stable_bf16_matmul, w.stable_reads)?;
        }
        g.gemm_bf16_lanes(
            input,
            &weights.gate,
            &mut w.gate,
            (rows, s.hidden, width),
            lanes,
        )?;
        let gates = g.write(&mut w.gate);
        let attended = g.read(&w.headwise);
        if lanes.is_empty() {
            gate(gates, attended, &geom)?;
        } else {
            let widths = row_keys.context("missing key widths for HY4 lanes")?;
            let mut start = 0;
            for &m in lanes {
                let mut lane = call;
                let mut shape = w.geometry(m, keys);
                shape.keys = *widths[start..start + m]
                    .iter()
                    .max()
                    .context("empty HY4 lane")?;
                shape.projection_rows = g.matmul_width(m, w.rows, w.rows) as i32;
                lane.query = call
                    .query
                    .cast::<u16>()
                    .wrapping_add(start * s.heads * (s.nope + ROTARY))
                    .cast();
                lane.phases = call
                    .phases
                    .cast::<u16>()
                    .wrapping_add(start * ROTARY)
                    .cast();
                lane.selected = call
                    .selected
                    .cast::<i32>()
                    .wrapping_add(start * keys)
                    .cast();
                // Each lane keeps its solo key width while reading the packed table.
                read(&lane, &shape, None, false, false)?;
                gate(
                    gates.cast::<u16>().wrapping_add(start * width).cast(),
                    attended,
                    &shape,
                )?;
                start += m;
            }
        }
        g.gemm_bf16_lanes(
            &w.gate,
            &weights.out,
            &mut w.out,
            (rows, width, s.hidden),
            lanes,
        )?;
        g.norm(&w.out, &weights.norm, &mut w.norm, rows, weights.eps, false)?;
        Ok(&w.norm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ampweave_core::deepseek::{WindowSequence, WindowShape};

    #[test]
    fn sliding_batch_does_not_expose_future_or_unaccepted_keys() -> Result<()> {
        let shape = WindowShape::new(4, 2, 4, 100)?;
        let plan = WindowPlan::new(
            shape,
            &[
                WindowSequence {
                    slot: 1,
                    start: 5,
                    rows: 3,
                },
                WindowSequence {
                    slot: 0,
                    start: 0,
                    rows: 1,
                },
            ],
        )?;
        let batch = AttentionBatch::window(&plan, &[[5, 5, 4], [6; 3], [7; 3], [0; 3]])?;
        assert_eq!(batch.write, [8, 9, 10, 11]);
        assert_eq!(batch.positions[..3], [5, 5, 4]);
        let picks = |r: usize| &batch.selected[r * batch.width..(r + 1) * batch.width];
        assert_eq!(&picks(0)[..4], [6, 7, 4, 8]);
        assert_eq!(&picks(2)[..4], [4, 8, 9, 10]);
        assert_eq!(picks(3)[0], 11);
        assert!(picks(3)[1..].iter().all(|&x| x == -1));
        assert_eq!(plan.commit(&[1, 0])?, [(8, 5)]);
        Ok(())
    }

    #[test]
    fn malformed_physical_slots_cannot_reach_cuda() {
        assert!(AttentionBatch::new(2, &[[0; 3]], &[2], &[&[0]]).is_err());
        assert!(AttentionBatch::new(2, &[[0; 3]; 2], &[0, 0], &[&[], &[]]).is_err());
        assert!(AttentionBatch::new(2, &[[0; 3]], &[0], &[&[1, 1]]).is_err());
        assert!(AttentionBatch::new(2, &[[0; 3]], &[0], &[&[2]]).is_err());
    }

    #[test]
    fn ragged_window_matches_checked_explicit_selection() -> Result<()> {
        for start in [0, 511, 2051] {
            let shape = WindowShape::new(512, 3, 99, 4096)?;
            let plan = WindowPlan::new(
                shape,
                &[
                    WindowSequence {
                        slot: 2,
                        start,
                        rows: 81,
                    },
                    WindowSequence {
                        slot: 0,
                        start: 0,
                        rows: 18,
                    },
                ],
            )?;
            let positions = plan.positions().iter().map(|&p| [p; 3]).collect::<Vec<_>>();
            let write = (0..positions.len())
                .map(|r| plan.staging_slot(r).unwrap())
                .collect::<Vec<_>>();
            let visible = (0..positions.len())
                .map(|r| plan.visible(r).unwrap().collect::<Vec<_>>())
                .collect::<Vec<_>>();
            let checked = AttentionBatch::new(
                shape.rows(),
                &positions,
                &write,
                &visible.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            )?;
            let direct = AttentionBatch::window(&plan, &positions)?;
            assert_eq!(direct.capacity, checked.capacity);
            assert_eq!(direct.positions, checked.positions);
            assert_eq!(direct.write, checked.write);
            assert_eq!(direct.width, checked.width);
            assert_eq!(direct.row_keys, checked.row_keys);
            assert_eq!(direct.selected, checked.selected);
        }
        Ok(())
    }

    #[test]
    fn rotary_axes_match_the_model_interleave() {
        let table = rotary_table(10000., [12, 10, 10]);
        let axes = (0..32).map(|i| table[i * 2 + 1]).collect::<Vec<_>>();
        assert_eq!(&axes[..9], &[0, 1, 2, 0, 1, 2, 0, 1, 2]);
        assert_eq!(&axes[27..], &[0, 1, 2, 0, 0]);
        assert_eq!(f32::from_bits(table[0]), 1.);
        assert!(f32::from_bits(table[62]) < 0.001);
    }
}
