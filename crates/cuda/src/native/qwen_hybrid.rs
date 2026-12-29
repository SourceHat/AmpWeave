//! Native dense Qwen hybrid text execution.
pub mod clef;
mod loader;
mod mtp;
mod sensenova;
pub mod vision;

#[cfg(test)]
mod draft_fault_test;
#[cfg(test)]
mod fixed_projection_test;

use super::{
    Gpu,
    exl3::PackedLinear,
    inkling_q8::{AttentionScratch, PageTable, Q6, Q8, ResidentPageTable},
    qwen_attention,
    qwen_gdn::{self, Inputs},
};
use ampweave_core::{
    ampweave::{
        PAGE,
        vision::{ImageInput, ImageRejection},
    },
    exl3::LinearSpec,
    model::{Dtype, WeightArchive},
    qwen_hybrid::{Architecture, LayerKind, TEXT, TextConfig, TextPack, vision::ImageSpan},
    scheduler::{
        Batch, GenerationRow, InklingPrefixPolicy, RequestId, ScoreRow, SnapshotKey, Work,
    },
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use half::{bf16, f16};
use std::{collections::BTreeMap, ops::Range, rc::Rc};

type Plane = CudaSlice<u16>;

fn read_floats(weights: &WeightArchive, name: &str) -> Result<Vec<f32>> {
    let t = weights.tensor(name)?;
    let out = match t.dtype {
        Dtype::Bf16 => weights
            .read_u16(name)?
            .into_iter()
            .map(|x| bf16::from_bits(x).to_f32())
            .collect(),
        Dtype::F16 => weights
            .read_u16(name)?
            .into_iter()
            .map(|x| f16::from_bits(x).to_f32())
            .collect(),
        Dtype::F32 => weights
            .read(name)?
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().expect("complete F32 tensor word")))
            .collect(),
        _ => anyhow::bail!("invalid floating Qwen weight: {name}"),
    };
    Ok(out)
}

fn read_half(weights: &WeightArchive, name: &str, add: f32) -> Result<Vec<u16>> {
    if add == 0.0 && weights.tensor(name)?.dtype == Dtype::F16 {
        return weights.read_u16(name);
    }
    if weights.tensor(name)?.dtype == Dtype::Bf16 {
        let mut out = weights.read_u16(name)?;
        for x in &mut out {
            *x = f16::from_f32(bf16::from_bits(*x).to_f32() + add).to_bits();
        }
        return Ok(out);
    }
    Ok(read_floats(weights, name)?
        .into_iter()
        .map(|x| f16::from_f32(x + add).to_bits())
        .collect())
}

struct Linear {
    w: LinearWeights,
    input: usize,
    output: usize,
}

enum LinearWeights {
    Exl3(PackedLinear),
    Gguf(super::gguf::PackedLinear),
    GgufTensor(super::gguf::Q8TensorLinear),
}

impl Linear {
    fn load(
        weights: &mut loader::Weights<'_>,
        layout: &BTreeMap<String, LinearSpec>,
        name: &str,
    ) -> Result<Self> {
        let spec = layout
            .get(name)
            .with_context(|| format!("unverified projection {name}"))?;
        Ok(Self {
            w: LinearWeights::Exl3(weights.packed(name, *spec)?),
            input: spec.input,
            output: spec.output,
        })
    }

    fn apply(
        &self,
        gpu: &Gpu,
        x: &Plane,
        out: &mut Plane,
        scratch: &mut ProjectionScratch,
        rows: usize,
    ) -> Result<()> {
        let mut input = x;
        let output_major = match &self.w {
            LinearWeights::Exl3(weight) => {
                if scratch.fixed_exl3 {
                    if weight.try_fixed(gpu, x, out, rows)? {
                        return Ok(());
                    }
                } else {
                    if rows == 1
                        && scratch.decode_mul1
                        && let Some(partial) = &mut scratch.partial
                        && weight.try_decode(gpu, x, out, partial)?
                    {
                        return Ok(());
                    }
                    if scratch.batched_mul1 && (2..=8).contains(&rows) && weight.supports_direct() {
                        // No dense expansion is live while the packed kernel runs.
                        let mut partial = unsafe {
                            scratch
                                .dense
                                .transmute_mut::<f32>(weight.score_workspace(rows))
                        }
                        .context("missing batched EXL3 projection workspace")?;
                        return weight.project_mul1(gpu, x, out, &mut partial, rows);
                    }
                }
                weight.reconstruct(gpu, &mut scratch.dense, 0..self.output)?;
                false
            }
            LinearWeights::GgufTensor(weight) => {
                let work = scratch
                    .gguf_int8
                    .as_mut()
                    .context("missing Q8 tensor workspace")?;
                return weight.apply(gpu, x, out, work, rows);
            }
            LinearWeights::Gguf(weight) => {
                weight.dequant(gpu, &mut scratch.dense)?;
                if let Some(rounded) = &mut scratch.gguf_round {
                    weight.emulate_q8_1(gpu, x, rounded, rows)?;
                    input = rounded;
                }
                true
            }
        };
        gpu.gemm(
            input,
            &scratch.dense,
            out,
            (rows, self.input, self.output),
            true,
            output_major,
        )
    }
}

struct Full {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
}

struct Recurrent {
    qkv: Linear,
    z: Linear,
    o: Linear,
    a: Plane,
    b: Plane,
    coefficients: qwen_gdn::Weights,
}

enum Attention {
    Full(Box<Full>),
    Recurrent(Box<Recurrent>),
}

enum VisitState {
    Full(Q8),
    FullQ6(Q6),
    Contiguous(qwen_attention::ContiguousKv),
    Recurrent {
        state: qwen_gdn::State,
        rewind: Option<qwen_gdn::RewindRows>,
    },
}

struct Layer {
    input: Plane,
    post: Plane,
    attention: Attention,
    gate: Linear,
    up: Linear,
    down: Linear,
    routing: Option<sensenova::LayerRouting>,
}

impl Layer {
    #[expect(clippy::too_many_arguments)]
    fn forward(
        &self,
        gpu: &Gpu,
        cfg: &TextConfig,
        s: &mut Scratch,
        positions: &CudaSlice<i32>,
        mrope_positions: Option<&CudaSlice<i32>>,
        plan: &[Sequence],
        state: &mut VisitState,
    ) -> Result<()> {
        let rows = positions.len();
        let h = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        if let Some(routing) = &self.routing {
            let mhc = s.mhc.as_mut().context("missing mHC workspace")?;
            routing.attention(gpu, mhc, &mut s.x, rows)?;
        }
        gpu.norm(&s.x, &self.input, &mut s.normalized, rows, eps, true)?;
        match (&self.attention, state) {
            (Attention::Full(l), VisitState::Contiguous(cache)) => {
                let [job] = plan else {
                    anyhow::bail!("contiguous attention expects one sequence");
                };
                ensure!(job.rows == (0..rows), "invalid contiguous prefill rows");
                let b = &mut s.attention;
                l.q.apply(gpu, &s.normalized, &mut b.q, &mut s.linear, rows)?;
                l.k.apply(gpu, &s.normalized, &mut b.k, &mut s.linear, rows)?;
                l.v.apply(gpu, &s.normalized, &mut b.v, &mut s.linear, rows)?;
                b.prepare(gpu, cfg, &l.q_norm, &l.k_norm, positions, mrope_positions)?;
                cache.prefill(gpu, cfg, b, job.pos, rows)?;
                b.gate(gpu, cfg, rows)?;
                l.o.apply(gpu, &b.gated, &mut s.hidden, &mut s.linear, rows)?;
            }
            (Attention::Full(l), VisitState::Full(cache)) => {
                let b = &mut s.attention;
                l.q.apply(gpu, &s.normalized, &mut b.q, &mut s.linear, rows)?;
                l.k.apply(gpu, &s.normalized, &mut b.k, &mut s.linear, rows)?;
                l.v.apply(gpu, &s.normalized, &mut b.v, &mut s.linear, rows)?;
                b.prepare(gpu, cfg, &l.q_norm, &l.k_norm, positions, mrope_positions)?;
                for job in plan {
                    if s.linear.flash_prefill
                        && s.paged.try_flash_prefill(
                            gpu,
                            cache,
                            &b.q_ready,
                            &b.k_ready,
                            &b.v_ready,
                            &mut b.attended,
                            job.rows.clone(),
                            job.pos,
                            cfg.num_attention_heads,
                            &job.pages,
                            &mut s.linear.dense,
                        )?
                    {
                        continue;
                    }
                    s.paged.forward_paged(
                        gpu,
                        cache,
                        &b.q_ready,
                        &b.k_ready,
                        &b.v_ready,
                        &mut b.attended,
                        job.rows.clone(),
                        job.pos,
                        cfg.num_attention_heads,
                        &job.pages,
                    )?;
                }
                b.gate(gpu, cfg, rows)?;
                l.o.apply(gpu, &b.gated, &mut s.hidden, &mut s.linear, rows)?;
            }
            (Attention::Full(l), VisitState::FullQ6(cache)) => {
                let b = &mut s.attention;
                l.q.apply(gpu, &s.normalized, &mut b.q, &mut s.linear, rows)?;
                l.k.apply(gpu, &s.normalized, &mut b.k, &mut s.linear, rows)?;
                l.v.apply(gpu, &s.normalized, &mut b.v, &mut s.linear, rows)?;
                b.prepare_format(
                    gpu,
                    cfg,
                    &l.q_norm,
                    &l.k_norm,
                    positions,
                    mrope_positions,
                    true,
                )?;
                for job in plan {
                    s.paged.forward_paged_q6(
                        gpu,
                        cache,
                        &b.q_ready,
                        &b.k_ready,
                        &b.v_ready,
                        &mut b.attended,
                        job.rows.clone(),
                        job.pos,
                        &job.pages,
                    )?;
                }
                b.gate_format(gpu, cfg, rows, true)?;
                l.o.apply(gpu, &b.gated, &mut s.hidden, &mut s.linear, rows)?;
            }
            (Attention::Recurrent(l), VisitState::Recurrent { state, rewind }) => {
                let b = &mut s.attention;
                l.qkv
                    .apply(gpu, &s.normalized, &mut b.q, &mut s.linear, rows)?;
                l.z.apply(gpu, &s.normalized, &mut b.attended, &mut s.linear, rows)?;
                let a = (rows, h, cfg.linear_num_value_heads);
                gpu.gemm(&s.normalized, &l.a, &mut s.a, a, true, true)?;
                gpu.gemm(&s.normalized, &l.b, &mut s.b, a, true, true)?;
                for job in plan {
                    if job.pos == 0 {
                        state.reset(gpu, job.slot)?;
                    }
                    let inputs = Inputs {
                        qkv: &b.q,
                        z: &b.attended,
                        a: &s.a,
                        b: &s.b,
                    };
                    if let Some(checkpoint) = job.checkpoint {
                        s.recurrent.forward_rewind(
                            gpu,
                            &l.coefficients,
                            state,
                            job.slot,
                            job.rows.clone(),
                            inputs,
                            &mut b.gated,
                            checkpoint,
                            rewind.as_mut(),
                        )?;
                    } else {
                        s.recurrent.forward(
                            gpu,
                            &l.coefficients,
                            state,
                            job.slot,
                            job.rows.clone(),
                            inputs,
                            &mut b.gated,
                            None,
                        )?;
                    }
                }
                l.o.apply(gpu, &b.gated, &mut s.hidden, &mut s.linear, rows)?;
            }
            _ => anyhow::bail!("hybrid attention and visit state do not match"),
        }
        if let Some(routing) = &self.routing {
            let mhc = s.mhc.as_mut().context("missing mHC workspace")?;
            routing.mlp(gpu, mhc, &mut s.x, &s.hidden, rows)?;
        } else {
            gpu.elementwise(&mut s.x, &s.hidden, h * rows, false, true)?;
        }
        gpu.norm(&s.x, &self.post, &mut s.normalized, rows, eps, true)?;
        // Attention is finished; reuse its two projection planes for SwiGLU.
        let b = &mut s.attention;
        self.gate
            .apply(gpu, &s.normalized, &mut b.q, &mut s.linear, rows)?;
        self.up
            .apply(gpu, &s.normalized, &mut b.attended, &mut s.linear, rows)?;
        gpu.elementwise(
            &mut b.q,
            &b.attended,
            rows * cfg.intermediate_size,
            true,
            true,
        )?;
        self.down
            .apply(gpu, &b.q, &mut s.hidden, &mut s.linear, rows)?;
        if let Some(routing) = &self.routing {
            let mhc = s.mhc.as_mut().context("missing mHC workspace")?;
            routing.finish(gpu, mhc, &mut s.x, &s.hidden, rows)?;
        } else {
            gpu.elementwise(&mut s.x, &s.hidden, h * rows, false, true)?;
        }
        Ok(())
    }
}

struct ProjectionScratch {
    dense: Plane,
    gguf_round: Option<Plane>,
    gguf_int8: Option<CudaSlice<u8>>,
    partial: Option<CudaSlice<f32>>,
    decode_mul1: bool,
    batched_mul1: bool,
    fixed_exl3: bool,
    flash_prefill: bool,
    bf16_head: Option<sensenova::Bf16Head>,
}

struct Scratch {
    x: Plane,
    normalized: Plane,
    hidden: Plane,
    linear: ProjectionScratch,
    selected: Plane,
    selected_norm: Plane,
    logits: CudaSlice<f32>,
    attention: qwen_attention::Buffers,
    paged: AttentionScratch,
    recurrent: qwen_gdn::Scratch,
    a: CudaSlice<f32>,
    b: CudaSlice<f32>,
    mhc: Option<sensenova::MhcScratch>,
}

#[derive(Clone)]
struct Sequence {
    rows: Range<usize>,
    pos: usize,
    slot: usize,
    pages: Rc<PageTable>,
    checkpoint: Option<usize>,
}

#[derive(Default)]
struct BatchPlan {
    ids: Vec<i32>,
    positions: Vec<i32>,
    jobs: Vec<Sequence>,
}

enum Head {
    Tied,
    Dense(Plane),
    Packed(PackedLinear),
    Bf16(Plane),
}

enum Embedding {
    Dense(Plane),
    Q8(sensenova::Q8Embedding),
}

impl Embedding {
    fn gather(&self, gpu: &Gpu, ids: &[i32], out: &mut Plane, width: usize) -> Result<()> {
        match self {
            Self::Dense(x) => gpu.gather(ids, x, out, width),
            Self::Q8(x) => x.gather(gpu, ids, out),
        }
    }
}

struct Decoder<'a> {
    gpu: &'a Gpu,
    cfg: &'a TextConfig,
    embedding: &'a Embedding,
    norm: &'a Plane,
    head: &'a Head,
}

impl Decoder<'_> {
    fn score_normalized(
        &self,
        rows: usize,
        state: &Plane,
        logits: &mut CudaSlice<f32>,
        linear: &mut ProjectionScratch,
    ) -> Result<()> {
        let (weight, transpose) = match self.head {
            Head::Tied => {
                let Embedding::Dense(weights) = self.embedding else {
                    anyhow::bail!("tied head needs dense embeddings");
                };
                (weights, true)
            }
            Head::Dense(weight) => (weight, false),
            Head::Bf16(weight) => {
                return linear
                    .bf16_head
                    .as_mut()
                    .context("missing BF16 head buffers")?
                    .score(self.gpu, rows, state, weight, logits);
            }
            Head::Packed(weight) => {
                // Projection and scoring use the same aligned buffer on one stream.
                let mut partial = unsafe {
                    linear
                        .dense
                        .transmute_mut::<f32>(weight.score_workspace(rows))
                }
                .context("missing packed logit workspace")?;
                return weight.score_mul1(self.gpu, state, logits, &mut partial, rows);
            }
        };
        self.gpu.gemm(
            state,
            weight,
            logits,
            (rows, self.cfg.hidden_size, self.cfg.vocab_size),
            true,
            transpose,
        )
    }

    fn score_at(&self, s: &mut Scratch, indices: &[i32]) -> Result<()> {
        let n = indices.len();
        let h = self.cfg.hidden_size;
        self.gpu.gather(indices, &s.x, &mut s.selected, h)?;
        self.gpu.norm(
            &s.selected,
            self.norm,
            &mut s.selected_norm,
            n,
            self.cfg.rms_norm_eps,
            true,
        )?;
        self.score_normalized(n, &s.selected_norm, &mut s.logits, &mut s.linear)
    }
}

pub struct Runner {
    cfg: TextConfig,
    gpu: Gpu,
    context: usize,
    slots: usize,
    rows: usize,
    active: BTreeMap<RequestId, usize>,
    snapshots: BTreeMap<SnapshotKey, usize>,
    page_tables: Vec<ResidentPageTable>,
    layers: Vec<Layer>,
    visits: Vec<(usize, VisitState)>,
    embedding: Embedding,
    norm: Plane,
    head: Head,
    scratch: Scratch,
    draft: Option<mtp::Mtp>,
    mixed_draft: bool,
    checkpoint_rewind: bool,
    vision: Option<vision::Encoder>,
    host_vision_merge: Option<usize>,
    vision_limit: usize,
    images: BTreeMap<RequestId, Vec<vision::StoredImage>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CacheMode {
    Q8,
    Q6,
}

pub struct Settings {
    pub context: usize,
    pub pool: usize,
    pub slots: usize,
    pub rows: usize,
    pub vram_limit: Option<u64>,
    pub mul1_decode: bool,
    pub mul1_batched: bool,
    pub draft_depth: usize,
    pub checkpoint_rewind: bool,
    pub packed_head: bool,
    pub flash_prefill: bool,
    pub vision: Option<ampweave_core::qwen_hybrid::vision::Layout>,
}

impl Runner {
    pub fn load(gpu: Gpu, pack: TextPack, settings: Settings) -> Result<Self> {
        Self::load_with_cache(gpu, pack, settings, CacheMode::Q8)
    }

    pub fn load_with_cache(
        gpu: Gpu,
        pack: TextPack,
        settings: Settings,
        cache_mode: CacheMode,
    ) -> Result<Self> {
        let Settings {
            context,
            pool,
            slots,
            rows,
            vram_limit,
            mul1_decode,
            mul1_batched,
            draft_depth,
            checkpoint_rewind,
            packed_head,
            flash_prefill,
            vision,
        } = settings;
        let cfg = &pack.config;
        let h = cfg.hidden_size;
        let shape = qwen_gdn::Shape::from(cfg);
        let (recurrent_half, recurrent_float) = shape.workspace_elements(rows);
        let widths = qwen_attention::Widths::shared(cfg, draft_depth > 0);
        let q_heads = cfg.num_attention_heads;
        let kv_heads = cfg.num_key_value_heads;
        let d = cfg.head_dim;
        let prefix_rings = InklingPrefixPolicy::Exact.rings();
        let sense = pack.architecture == Architecture::SenseNova;
        ensure!(
            !sense || (draft_depth == 0 && !packed_head),
            "SenseNova text uses its BF16 head and target-only decode"
        );
        ensure!(
            cache_mode == CacheMode::Q8
                || (sense
                    && !flash_prefill
                    && (q_heads, kv_heads, d) == (Q6::QUERY_HEADS, Q6::KV_HEADS, Q6::HEAD_DIM)),
            "Q6 KV requires SenseNova with 16 query heads, four KV heads, width 256 and no Q8 prefill flag"
        );
        ensure!(vision.is_none() || sense, "unsupported hybrid vision model");
        ensure!(draft_depth <= 3, "Qwen MTP depth must be at most three");
        ensure!(
            !checkpoint_rewind || draft_depth > 0,
            "rewind requires Qwen MTP"
        );
        let draft_layout = (draft_depth > 0).then(|| pack.inspect_mtp()).transpose()?;
        ensure!(
            (1..=8).contains(&slots)
                && (slots..=4096).contains(&rows)
                && (1..=cfg.max_position_embeddings).contains(&context)
                && context <= pool
                && pool.is_multiple_of(PAGE)
                && pool / PAGE <= u16::MAX as usize
                && q_heads / kv_heads <= 8
                && cfg.rope_parameters.rope_theta <= f32::MAX as f64,
            "invalid Qwen hybrid runtime geometry"
        );
        let score_rows = slots * (draft_depth + 1);
        let state_slots = slots + prefix_rings + slots * draft_depth.min(1);
        let rewind_steps = if checkpoint_rewind {
            draft_depth.saturating_sub(1)
        } else {
            0
        };
        let rewind_bytes = qwen_gdn::RewindRows::bytes(shape, slots, rewind_steps) as u64
            * pack
                .execution
                .visits()
                .iter()
                .filter(|&&layer| cfg.layer_types[layer] == LayerKind::LinearAttention)
                .count() as u64;
        let dense_elements = pack
            .projections
            .iter()
            .filter(|(name, _)| name.as_str() != "lm_head")
            .chain(
                draft_layout
                    .iter()
                    .flat_map(|draft| draft.projections.iter()),
            )
            .map(|(_, linear)| linear.input * linear.output)
            .max()
            .context("missing Qwen layers")?;
        let head_spec = pack.projections.get("lm_head").copied();
        if packed_head {
            ensure!(
                head_spec.is_some_and(PackedLinear::supports_mul1),
                "packed Qwen head needs a supported EXL3 Mul1 vocabulary projection"
            );
        }
        let head_elements = if cfg.tie_word_embeddings || packed_head || sense {
            0
        } else {
            h * cfg.vocab_size
        };
        let packed_head_bytes = head_spec.map_or(0, |spec| {
            2 * (spec.words().expect("validated EXL3 head") + spec.input + spec.output) as u64
        });
        let weights = pack.text_weight_bytes + 2 * head_elements as u64
            - if head_elements > 0 {
                packed_head_bytes
            } else {
                0
            };
        let partial_elements = if mul1_decode { dense_elements / 128 } else { 0 };
        let packed_head_elements = head_spec.filter(|_| packed_head).map_or(0, |spec| {
            2 * PackedLinear::logit_workspace(spec, score_rows)
        });
        let projection_elements = dense_elements.max(packed_head_elements);
        let kv_bytes_per_token = match cache_mode {
            CacheMode::Q8 => pack.execution.q8_bytes_per_token(cfg),
            CacheMode::Q6 => pack.execution.attention_visits() * Q6::BYTES_PER_TOKEN,
        };
        let global = kv_bytes_per_token as u64 * pool as u64;
        let states = (pack.execution.recurrent_bytes_per_slot(cfg) as u64) * state_slots as u64;
        let half_workspace = projection_elements
            + rows * 3 * h
            + recurrent_half
            + widths.elements(cfg, rows)
            + 2 * score_rows * h;
        let float_workspace = score_rows * cfg.vocab_size
            + 512 * q_heads * (d + 2)
            + rows * (2 * cfg.linear_num_value_heads)
            + recurrent_float
            + partial_elements;
        let pending = 2 * rows * cfg.kv_width() * 34 / 32;
        let draft_bytes = draft_layout.as_ref().map_or(0, |draft| {
            draft.weight_bytes
                + (2 * pool * cfg.kv_width() * 34 / 32) as u64
                + (2 * h * (rows + 2 * slots + prefix_rings) + 4 * score_rows * 65) as u64
        });
        let mhc_bytes = pack
            .execution
            .mhc()
            .map_or(0, |m| sensenova::MhcScratch::bytes(m, rows, h));
        let head_bytes = if sense {
            sensenova::Bf16Head::bytes(score_rows, h, cfg.vocab_size)
        } else {
            0
        };
        let steady_bytes = weights
            + global
            + states
            + rewind_bytes
            + draft_bytes
            + vision
                .as_ref()
                .filter(|v| !v.host_encoder)
                .map_or(0, |v| v.weight_bytes)
            + (2 * half_workspace + 4 * float_workspace + pending + mhc_bytes + head_bytes) as u64
            + (slots * context.div_ceil(PAGE) * size_of::<u32>()) as u64;
        // The packed and dense heads overlap only before other layers are loaded.
        let materialize_bytes =
            packed_head_bytes + (2 * (head_elements + h * (1 + cfg.vocab_size))) as u64;
        // While streaming, the packed head and other weights may coexist
        // until all shards pass verification. KV pages are allocated later.
        let streaming_bytes = if pack.is_streaming() {
            pack.text_weight_bytes
                + draft_layout.as_ref().map_or(0, |draft| draft.weight_bytes)
                + 2 * head_elements as u64
        } else {
            0
        };
        let needed = steady_bytes.max(materialize_bytes).max(streaming_bytes) + (64 << 20);
        let (free, _) = gpu.memory()?;
        let cap = vram_limit.unwrap_or(u64::MAX).min(free as u64);
        ensure!(
            needed <= cap,
            "Qwen hybrid VRAM budget shortfall: required {needed} bytes, usable {cap} bytes"
        );
        let mut weights = loader::Weights::read(&gpu, &pack, draft_layout.as_ref())?;
        let embedding = if pack.packed_embedding {
            Embedding::Q8(sensenova::Q8Embedding::load(&gpu, &pack)?)
        } else {
            Embedding::Dense(weights.half(loader::EMBEDDING, 0.0)?)
        };
        let norm = weights.half(&format!("{TEXT}.norm.weight"), 1.0)?;
        let head = if cfg.tie_word_embeddings {
            Head::Tied
        } else if sense {
            Head::Bf16(gpu.upload(&pack.weights.read_u16("lm_head.weight")?)?)
        } else {
            let layout = head_spec.context("missing Qwen vocabulary projection")?;
            let packed = weights.packed("lm_head", layout)?;
            if packed_head {
                Head::Packed(packed)
            } else {
                let mut head = gpu.zeros(head_elements)?;
                packed.reconstruct(&gpu, &mut head, 0..cfg.vocab_size)?;
                gpu.synchronize()?;
                Head::Dense(head)
            }
        };
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for (index, kind) in cfg.layer_types.iter().enumerate() {
            let prefix = format!("{TEXT}.layers.{index}");
            let name = |suffix| format!("{prefix}.{suffix}");
            let linear = |weights: &mut loader::Weights<'_>, suffix| {
                Linear::load(weights, &pack.projections, &name(suffix))
            };
            let attention = match kind {
                LayerKind::FullAttention => Attention::Full(Box::new(Full {
                    q: linear(&mut weights, "self_attn.q_proj")?,
                    k: linear(&mut weights, "self_attn.k_proj")?,
                    v: linear(&mut weights, "self_attn.v_proj")?,
                    o: linear(&mut weights, "self_attn.o_proj")?,
                    q_norm: weights.fp32(&name("self_attn.q_norm.weight"))?,
                    k_norm: weights.fp32(&name("self_attn.k_norm.weight"))?,
                })),
                LayerKind::LinearAttention => {
                    let conv = weights
                        .floats(&name("linear_attn.conv1d.weight"))?
                        .into_iter()
                        .map(|x| bf16::from_f32(x).to_bits())
                        .collect::<Vec<_>>();
                    Attention::Recurrent(Box::new(Recurrent {
                        qkv: linear(&mut weights, "linear_attn.in_proj_qkv")?,
                        z: linear(&mut weights, "linear_attn.in_proj_z")?,
                        o: linear(&mut weights, "linear_attn.out_proj")?,
                        a: weights.half(&name("linear_attn.in_proj_a.weight"), 0.0)?,
                        b: weights.half(&name("linear_attn.in_proj_b.weight"), 0.0)?,
                        coefficients: qwen_gdn::Weights::upload(
                            &gpu,
                            shape,
                            &conv,
                            &weights.floats(&name("linear_attn.A_log"))?,
                            &weights.floats(&name("linear_attn.dt_bias"))?,
                            &weights.floats(&name("linear_attn.norm.weight"))?,
                            cfg.rms_norm_eps,
                        )?,
                    }))
                }
            };
            layers.push(Layer {
                attention,
                input: weights.half(&name("input_layernorm.weight"), 1.0)?,
                post: weights.half(&name("post_attention_layernorm.weight"), 1.0)?,
                gate: linear(&mut weights, "mlp.gate_proj")?,
                up: linear(&mut weights, "mlp.up_proj")?,
                down: linear(&mut weights, "mlp.down_proj")?,
                routing: sensenova::LayerRouting::load(&gpu, &pack, index)?,
            });
        }
        let visits = pack
            .execution
            .visits()
            .iter()
            .map(|&physical| {
                let state = match cfg.layer_types[physical] {
                    LayerKind::FullAttention if cache_mode == CacheMode::Q6 => {
                        VisitState::FullQ6(Q6::new(&gpu, pool)?)
                    }
                    LayerKind::FullAttention => {
                        VisitState::Full(Q8::with_head_dim(&gpu, kv_heads, d, pool)?)
                    }
                    LayerKind::LinearAttention => VisitState::Recurrent {
                        state: qwen_gdn::State::new(&gpu, shape, state_slots)?,
                        rewind: (rewind_steps > 0)
                            .then(|| qwen_gdn::RewindRows::new(&gpu, shape, slots, rewind_steps))
                            .transpose()?,
                    },
                };
                Ok((physical, state))
            })
            .collect::<Result<_>>()?;
        let mut attention = qwen_attention::Buffers::new(&gpu, cfg, rows, widths)?;
        if vision.is_some() {
            attention.enable_mrope(&gpu, cfg)?;
        }
        let scratch = Scratch {
            x: gpu.zeros(rows * h)?,
            normalized: gpu.zeros(rows * h)?,
            hidden: gpu.zeros(rows * h)?,
            linear: ProjectionScratch {
                dense: gpu.zeros(projection_elements)?,
                gguf_round: None,
                gguf_int8: None,
                partial: (partial_elements > 0)
                    .then(|| gpu.zeros(partial_elements))
                    .transpose()?,
                decode_mul1: mul1_decode,
                batched_mul1: mul1_batched,
                fixed_exl3: false,
                flash_prefill,
                bf16_head: sense
                    .then(|| sensenova::Bf16Head::new(&gpu, score_rows, h, cfg.vocab_size))
                    .transpose()?,
            },
            attention,
            paged: AttentionScratch::with_head_dim(&gpu, q_heads, kv_heads, d, rows)?,
            recurrent: qwen_gdn::Scratch::new(&gpu, shape, rows)?,
            a: gpu.zeros(rows * cfg.linear_num_value_heads)?,
            b: gpu.zeros(rows * cfg.linear_num_value_heads)?,
            selected: gpu.zeros(score_rows * h)?,
            selected_norm: gpu.zeros(score_rows * h)?,
            logits: gpu.zeros(score_rows * cfg.vocab_size)?,
            mhc: pack
                .execution
                .mhc()
                .copied()
                .map(|settings| sensenova::MhcScratch::new(&gpu, settings, rows, h))
                .transpose()?,
        };
        let draft = draft_layout
            .as_ref()
            .map(|layout| {
                mtp::Mtp::load(
                    &gpu,
                    &pack,
                    layout,
                    &mut weights,
                    pool,
                    rows,
                    slots,
                    prefix_rings,
                    draft_depth,
                )
            })
            .transpose()?;
        weights.finish()?;
        let host_vision_merge = vision
            .as_ref()
            .filter(|v| v.host_encoder)
            .map(|v| v.config.spatial_merge_size);
        let vision = vision
            .filter(|v| !v.host_encoder)
            .map(|v| vision::Encoder::load(&gpu, &pack.weights, v))
            .transpose()?;
        let page_tables = (0..slots)
            .map(|_| ResidentPageTable::new(&gpu, context.div_ceil(PAGE), pool))
            .collect::<Result<Vec<_>>>()?;
        gpu.synchronize()?;
        Ok(Self {
            cfg: pack.config,
            gpu,
            context,
            slots,
            rows,
            layers,
            visits,
            embedding,
            norm,
            head,
            scratch,
            draft,
            mixed_draft: false,
            checkpoint_rewind,
            vision,
            host_vision_merge,
            vision_limit: usize::try_from(cap - needed)?,
            images: BTreeMap::new(),
            active: BTreeMap::new(),
            snapshots: BTreeMap::new(),
            page_tables,
        })
    }

    pub fn schedule(
        &mut self,
        live: &[RequestId],
        restore: &[(RequestId, SnapshotKey)],
        retained: &[SnapshotKey],
    ) -> Result<()> {
        self.active.retain(|id, _| live.contains(id));
        self.images.retain(|id, _| live.contains(id));
        for &id in live {
            if self.active.contains_key(&id) {
                continue;
            }
            let slot = (0..self.slots)
                .find(|i| !self.active.values().any(|x| x == i))
                .context("no Qwen recurrent slot")?;
            self.active.insert(id, slot);
        }
        for &(id, prefix) in restore {
            let from = *self
                .snapshots
                .get(&prefix)
                .context("missing Qwen prefix state")?;
            let to = *self.active.get(&id).context("missing Qwen request state")?;
            self.copy_state(from, to)?;
        }
        self.snapshots.retain(|id, _| retained.contains(id));
        Ok(())
    }

    fn copy_recurrent(&mut self, from: usize, to: usize) -> Result<()> {
        self.restore_recurrent(from, to, 0)
    }

    fn restore_recurrent(&mut self, from: usize, to: usize, accepted: usize) -> Result<()> {
        for (physical, visit) in &mut self.visits {
            if let VisitState::Recurrent { state, rewind } = visit {
                state.copy_slot(&self.gpu, from, to)?;
                if accepted > 0 {
                    let Attention::Recurrent(layer) = &self.layers[*physical].attention else {
                        anyhow::bail!("hybrid attention and visit state do not match");
                    };
                    rewind
                        .as_ref()
                        .context("missing Qwen rewind inputs")?
                        .advance(
                            &self.gpu,
                            &mut self.scratch.recurrent,
                            &layer.coefficients,
                            state,
                            to,
                            accepted,
                        )?;
                }
            }
        }
        Ok(())
    }

    fn copy_state(&mut self, from: usize, to: usize) -> Result<()> {
        self.copy_recurrent(from, to)?;
        if let Some(draft) = &mut self.draft {
            draft.copy_carry(&self.gpu, from, to)?;
        }
        Ok(())
    }

    pub fn snapshot(&mut self, key: SnapshotKey) -> Result<()> {
        ensure!(
            key.tokens > 0 && key.tokens <= self.context && key.tokens.is_multiple_of(PAGE),
            "Qwen prefix is not on a full page"
        );
        let from = *self
            .active
            .get(&key.request)
            .context("missing Qwen snapshot request")?;
        let to = (self.slots..self.slots + InklingPrefixPolicy::Exact.rings())
            .find(|i| !self.snapshots.values().any(|x| x == i))
            .context("no free Qwen prefix state")?;
        self.copy_state(from, to)?;
        self.snapshots.insert(key, to);
        Ok(())
    }

    pub fn warmup(&mut self) -> Result<()> {
        self.schedule(&[0], &[], &[])?;
        self.forward(&Batch {
            epoch: 0,
            items: vec![Work {
                id: 0,
                start_pos: 0,
                tokens: vec![self.cfg.eos_token_id],
                pages: vec![0].into(),
                logits: true,
                prefill: true,
                save_state: false,
            }],
        })?;
        self.schedule(&[], &[], &[])
    }

    pub fn uses_image_positions(&self) -> bool {
        self.vision.is_some() || self.host_vision_merge.is_some()
    }

    pub fn prepare_images(&mut self, id: RequestId, images: Vec<ImageInput>) -> Result<()> {
        if images.is_empty() {
            return Ok(());
        }
        let mut available = self.vision_limit.saturating_sub(
            self.images
                .values()
                .flatten()
                .filter_map(|img| img.values.as_ref())
                .map(|buf| 2 * buf.len())
                .sum(),
        );
        let mut previous_end = 0;
        let mut stored = Vec::with_capacity(images.len());
        for input in images {
            ensure!(
                input.first_token >= previous_end
                    && input
                        .first_token
                        .checked_add(input.tokens)
                        .is_some_and(|p| p <= self.context),
                "invalid hybrid image span"
            );
            previous_end = input.first_token + input.tokens;
            let result = match (self.vision.as_ref(), self.host_vision_merge) {
                (Some(encoder), _) => encoder.store(&self.gpu, input, available),
                (_, Some(merge)) => vision::StoredImage::from_host(
                    &self.gpu,
                    input,
                    merge,
                    self.cfg.hidden_size,
                    available.min(self.gpu.memory()?.0),
                ),
                _ => return Err(ImageRejection::Unsupported.into()),
            };
            let image = match result {
                Err(error)
                    if error
                        .downcast_ref::<cudarc::driver::DriverError>()
                        .is_some_and(|e| {
                            e.0 == cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY
                        }) =>
                {
                    self.gpu.synchronize()?;
                    return Err(ImageRejection::DeviceMemory.into());
                }
                result => result?,
            };
            if let Some(buf) = &image.values {
                available = available.saturating_sub(2 * buf.len());
            }
            stored.push(image);
        }
        self.images.insert(id, stored);
        Ok(())
    }

    fn prepare(&mut self, batch: &Batch) -> Result<BatchPlan> {
        let mut plan = BatchPlan::default();
        for work in &batch.items {
            let end = work
                .start_pos
                .checked_add(work.tokens.len())
                .context("Qwen position overflow")?;
            ensure!(
                !work.tokens.is_empty() && end <= self.context,
                "invalid Qwen sequence span"
            );
            let slot = *self
                .active
                .get(&work.id)
                .context("missing Qwen active slot")?;
            let start = plan.ids.len();
            for &token in &work.tokens {
                plan.ids.push(i32::try_from(token)?);
            }
            plan.positions
                .extend((work.start_pos..end).map(|pos| pos as i32));
            plan.jobs.push(Sequence {
                rows: start..plan.ids.len(),
                pos: work.start_pos,
                slot,
                pages: self.page_tables[slot].stage(&self.gpu, &work.pages)?,
                checkpoint: None,
            });
        }
        ensure!(
            (1..=self.rows).contains(&plan.ids.len()) && plan.jobs.len() <= self.slots,
            "invalid Qwen forward batch"
        );
        Ok(plan)
    }

    fn trunk(&mut self, plan: &BatchPlan, batch: Option<&Batch>) -> Result<()> {
        let gpu = &self.gpu;
        let s = &mut self.scratch;
        let hidden = self.cfg.hidden_size;
        self.embedding.gather(gpu, &plan.ids, &mut s.x, hidden)?;
        let positions = gpu.upload(&plan.positions)?;
        let mrope = if let Some(batch) = batch.filter(|batch| {
            batch
                .items
                .iter()
                .any(|work| self.images.contains_key(&work.id))
        }) {
            let mut coords = Vec::with_capacity(3 * plan.ids.len());
            for (work, job) in batch.items.iter().zip(&plan.jobs) {
                let images = self.images.get(&work.id).map_or(&[][..], Vec::as_slice);
                let end = job.pos + job.rows.len();
                for pos in job.pos..end {
                    coords.extend(ImageSpan::positions(images.iter().map(|i| i.span), pos));
                }
                if work.prefill {
                    for image in images {
                        let start = image.span.first;
                        let lo = start.max(job.pos);
                        let hi = (start + image.span.rows * image.span.cols).min(end);
                        if lo >= hi {
                            continue;
                        }
                        let data = image
                            .values
                            .as_ref()
                            .context("missing uncached image embedding")?;
                        let from = (lo - start) * hidden;
                        let to = (job.rows.start + lo - job.pos) * hidden;
                        let count = (hi - lo) * hidden;
                        gpu.stream.memcpy_dtod(
                            &data.slice(from..from + count),
                            &mut s.x.slice_mut(to..to + count),
                        )?;
                    }
                }
            }
            Some(gpu.upload(&coords)?)
        } else {
            None
        };
        for (physical, visit) in &mut self.visits {
            self.layers[*physical].forward(
                gpu,
                &self.cfg,
                s,
                &positions,
                mrope.as_ref(),
                &plan.jobs,
                visit,
            )?;
        }
        Ok(())
    }

    fn parts(&mut self) -> (Decoder<'_>, &mut Scratch, Option<&mut mtp::Mtp>) {
        (
            Decoder {
                gpu: &self.gpu,
                cfg: &self.cfg,
                embedding: &self.embedding,
                norm: &self.norm,
                head: &self.head,
            },
            &mut self.scratch,
            self.draft.as_mut(),
        )
    }

    pub fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
        let plan = self.prepare(batch)?;
        self.trunk(&plan, Some(batch))?;
        let scored = batch
            .items
            .iter()
            .zip(&plan.jobs)
            .filter(|(w, _)| w.logits)
            .map(|(w, job)| (w.id, (job.rows.end - 1) as i32))
            .collect::<Vec<_>>();
        let (dec, scratch, draft) = self.parts();
        let vocab = dec.cfg.vocab_size;
        let all = if scored.is_empty() {
            Vec::new()
        } else {
            dec.score_at(
                scratch,
                &scored.iter().map(|(_, row)| *row).collect::<Vec<_>>(),
            )?;
            dec.gpu
                .download_prefix(&scratch.logits, scored.len() * vocab)?
        };
        if let Some(draft) = draft {
            draft.teach(&dec, scratch, &plan, None)?;
        }
        dec.gpu.synchronize()?;
        Ok(scored
            .into_iter()
            .map(|(id, _)| id)
            .zip(all.chunks_exact(vocab).map(<[_]>::to_vec))
            .collect())
    }

    pub fn draft_depth(&self) -> usize {
        self.draft.as_ref().map_or(0, |draft| draft.depth)
    }

    pub fn enable_mixed_draft(&mut self, enabled: bool) -> Result<()> {
        self.gpu.set_packed_fp16(enabled)?;
        self.gpu.set_stable_fp16_matmul(enabled);
        self.scratch.paged.set_fixed_paged_decode(enabled);
        self.scratch.linear.fixed_exl3 = enabled;
        self.mixed_draft = enabled;
        Ok(())
    }

    pub fn mixed_draft(&self) -> bool {
        self.mixed_draft
    }

    /// Switch the projection for a same-load diagnostic comparison.
    #[doc(hidden)]
    pub fn set_batched_mul1(&mut self, enabled: bool) {
        self.scratch.linear.batched_mul1 = enabled;
    }

    pub fn score_draft(
        &mut self,
        batch: &Batch,
        limits: &[usize],
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        self.score_draft_mixed(batch, true, limits)
    }

    pub fn score_draft_mixed(
        &mut self,
        batch: &Batch,
        greedy_only: bool,
        limits: &[usize],
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        let depth = self.draft_depth();
        ensure!(
            limits.is_empty()
                || (limits.len() == batch.items.len() && limits.iter().all(|&n| n <= depth)),
            "invalid Qwen draft limits"
        );
        let pending_rows = batch.items.iter().map(|w| w.tokens.len()).sum::<usize>();
        let mut remaining = self.rows.saturating_sub(pending_rows);
        let requested: usize = limits.iter().sum();
        let clipped;
        let limits = if remaining < requested {
            // Give each lane one row before adding deeper proposals.
            let mut capped = vec![0; limits.len()];
            let first = (batch.epoch % limits.len() as u64) as usize;
            'depth: for step in 0..depth {
                for i in (first..limits.len()).chain(0..first) {
                    if remaining == 0 {
                        break 'depth;
                    }
                    if limits[i] > step {
                        capped[i] += 1;
                        remaining -= 1;
                    }
                }
            }
            clipped = capped;
            &clipped
        } else {
            limits
        };
        if limits.iter().all(|&depth| depth == 0) {
            return Ok(self
                .forward(batch)?
                .into_iter()
                .map(|(id, row)| (id, GenerationRow::Single(ScoreRow::Logits(row))))
                .collect());
        }
        let plan = self.prepare(batch)?;
        let proposals = {
            let (dec, scratch, draft) = self.parts();
            draft
                .context("MTP not loaded")?
                .propose(&dec, scratch, batch, &plan, limits)?
        };
        let backup = self.slots + InklingPrefixPolicy::Exact.rings();
        let mut verify = Batch {
            epoch: batch.epoch,
            items: batch.items.clone(),
        };
        for ((work, job), tail) in verify.items.iter_mut().zip(&plan.jobs).zip(&proposals) {
            if tail.is_empty() {
                continue;
            }
            if !self.checkpoint_rewind {
                self.copy_recurrent(job.slot, backup + job.slot)?;
            }
            work.tokens.extend(tail);
        }
        let mut verification = self.prepare(&verify)?;
        if self.checkpoint_rewind {
            for (job, tail) in verification.jobs.iter_mut().zip(&proposals) {
                if !tail.is_empty() {
                    job.checkpoint = Some(backup + job.slot);
                }
            }
        }
        self.trunk(&verification, Some(&verify))?;
        let mut replay = Batch {
            epoch: batch.epoch,
            items: Vec::new(),
        };
        let mut restore = Vec::new();
        let mut out = Vec::with_capacity(batch.items.len());
        {
            let (dec, scratch, draft) = self.parts();
            let draft = draft.context("MTP not loaded")?;
            let mut selected = Vec::new();
            let spans = verify
                .items
                .iter()
                .zip(&verification.jobs)
                .zip(&proposals)
                .map(|((work, job), tail)| {
                    work.logits.then(|| {
                        let start = selected.len();
                        selected.extend(
                            (job.rows.end - 1 - tail.len()..job.rows.end).map(|row| row as i32),
                        );
                        start..selected.len()
                    })
                })
                .collect::<Vec<_>>();
            dec.score_at(scratch, &selected)?;
            #[cfg(test)]
            draft_fault_test::inject(
                dec.gpu,
                &mut scratch.logits,
                dec.cfg.vocab_size,
                draft_fault_test::Pick::Target,
                |lane| spans.get(lane)?.as_ref().map(|r| r.start),
            )?;
            let winner = draft.pick(&dec, &scratch.logits, selected.len())?;
            let mut keep = Vec::with_capacity(batch.items.len());
            for (((work, job), tail), score) in verify
                .items
                .iter()
                .zip(&mut verification.jobs)
                .zip(&proposals)
                .zip(spans)
            {
                let Some(score) = score else {
                    keep.push(true);
                    continue;
                };
                let (row, used) =
                    if !greedy_only && tail.is_empty() && winner[score.start].is_some() {
                        let vocab = dec.cfg.vocab_size;
                        let values = dec.gpu.download_view(
                            &scratch.logits.slice(score.start * vocab..score.end * vocab),
                        )?;
                        (GenerationRow::Single(ScoreRow::Logits(values)), 1)
                    } else {
                        GenerationRow::verify_greedy(tail, &winner[score])?
                    };
                out.push((work.id, row));
                if used == 0 {
                    keep.push(false);
                    continue;
                }
                let n = used - 1;
                let rejected = n < tail.len();
                keep.push(!rejected || job.checkpoint.is_some());
                if rejected && let Some(first) = job.checkpoint {
                    restore.push((first, job.slot, n));
                    job.rows.end = job.rows.start + 1 + n;
                } else if rejected {
                    let mut work = work.clone();
                    work.tokens.truncate(1 + n);
                    restore.push((backup + job.slot, job.slot, 0));
                    replay.items.push(work);
                }
            }
            draft.teach(&dec, scratch, &verification, Some(&keep))?;
        }
        for (from, slot, accepted) in restore {
            self.restore_recurrent(from, slot, accepted)?;
        }
        if !replay.items.is_empty() {
            // Full attention will overwrite the uncommitted suffix in private
            // pages. Recurrent state needs an exact restore before replay.
            let replay_plan = self.prepare(&replay)?;
            self.trunk(&replay_plan, Some(&replay))?;
            let (dec, scratch, draft) = self.parts();
            draft
                .context("MTP not loaded")?
                .teach(&dec, scratch, &replay_plan, None)?;
        }
        self.gpu.synchronize()?;
        Ok(out)
    }
}
