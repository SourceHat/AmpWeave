//! A Flash Next decoder block over FP32 residual streams.
use super::{qsa, residual, tail_graph};
use crate::native::{
    Const, Gpu, Ptr,
    glm5::{
        linear::{Matrix, Projections, floats, half_words},
        moe,
    },
    inkling_q8::{AttentionScratch, Encoding, Q8, QSA_HALF_WINDOW_ROWS},
    qwen_attention, qwen_gdn, status,
};
use ampweave_core::{
    flash_next::{DecoderLayout, prefix::MAX_STATE_SLOTS},
    model::{Dtype, WeightArchive},
    qwen_hybrid::{LayerKind, TEXT},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::{collections::HashSet, sync::Arc};

unsafe extern "C" {
    fn ampweave_prefetch_qwen4_attention_inputs(
        stream: Ptr,
        input: Const,
        wq: Const,
        wk: Const,
        wv: Const,
        q: Ptr,
        k: Ptr,
        v: Ptr,
        rows: i32,
    ) -> i32;
    fn ampweave_qwen4_cache_inputs(
        stream: Ptr,
        input: Const,
        wk: Const,
        wv: Const,
        k: Ptr,
        v: Ptr,
        rows: i32,
    ) -> i32;
    fn ampweave_qwen4_recurrent_inputs(
        stream: Ptr,
        input: Const,
        wq: Const,
        wz: Const,
        wa: Const,
        wb: Const,
        qkv: Ptr,
        z: Ptr,
        a: Ptr,
        b: Ptr,
        rows: i32,
    ) -> i32;
    fn ampweave_prefetch_qkv_z(
        stream: Ptr,
        input: Const,
        weight_qkv: Const,
        weight_z: Const,
        out_qkv: Ptr,
        out_z: Ptr,
        rows: i32,
    ) -> i32;
    fn ampweave_gdn_pair_projection(
        stream: Ptr,
        input: Const,
        weight_a: Const,
        weight_b: Const,
        out_a: Ptr,
        out_b: Ptr,
        rows: i32,
    ) -> i32;
    fn ampweave_gdn_pair_projection_sm80(
        stream: Ptr,
        input: Const,
        weight_a: Const,
        weight_b: Const,
        out_a: Ptr,
        out_b: Ptr,
        rows: i32,
    ) -> i32;
}

type Half = CudaSlice<u16>;
type Float = CudaSlice<f32>;

pub(super) struct CheckedBatch<'batch, 'pages> {
    spans: &'batch [qsa::Span<'pages>],
    rows: usize,
}

impl<'batch, 'pages> CheckedBatch<'batch, 'pages> {
    pub(super) fn new(
        spans: &'batch [qsa::Span<'pages>],
        rows: usize,
        context: usize,
    ) -> Result<Self> {
        let (mut cursor, mut slots) = (0, HashSet::with_capacity(spans.len()));
        for job in spans {
            ensure!(
                job.rows.start == cursor
                    && !job.rows.is_empty()
                    && job.rows.end <= rows
                    && job
                        .position
                        .checked_add(job.rows.len())
                        .is_some_and(|p| p <= context)
                    && slots.insert(job.slot),
                "invalid Flash Next batch spans"
            );
            cursor = job.rows.end;
        }
        ensure!(cursor == rows, "incomplete Flash Next batch spans");
        Ok(Self { spans, rows })
    }
}

pub enum Boundary<'a> {
    Half(&'a Half, usize),
    Float(&'a Float, usize),
    Experts(&'a moe::Workspace),
}

struct Recurrent {
    qkv: Matrix,
    resident_qkv: Option<Half>,
    resident_output: Option<Half>,
    z: Matrix,
    output: Matrix,
    a: Half,
    b: Half,
    coeff: qwen_gdn::Weights,
}

struct Full {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    output: Matrix,
    q_norm: Float,
    k_norm: Float,
    indexer: qsa::Indexer,
}

enum Attention {
    Full(Box<Full>),
    Recurrent(Box<Recurrent>),
}

pub(super) struct DraftRewind {
    pub slot: usize,
    pub checkpoint: usize,
    pub committed: usize,
    pub accepted: usize,
}

pub struct Layer {
    layout: Arc<DecoderLayout>,
    attention: Attention,
    mixed_attention: residual::Mixer,
    mixed_ffn: residual::Mixer,
    experts: moe::RoutedMlp,
}

pub struct Workspace {
    tail_graphs: Option<tail_graph::Cache>,
    input_graphs: Option<tail_graph::Cache>,
    rows: usize,
    input: Half,
    update: Float,
    attention_mix: residual::Workspace,
    mlp_mix: residual::Workspace,
    experts: moe::Workspace,
    attention: AttentionWorkspace,
}

impl Workspace {
    pub(super) fn decode_graph_budget(layers: usize) -> u64 {
        // The measured driver use was about 200 KiB per expert graph.
        (layers as u64).saturating_mul((tail_graph::MAX_ROWS as u64) << 18)
    }

    pub(super) fn configure_decode_graphs(&mut self, min_free: u64, layers: usize) {
        self.tail_graphs = Some(tail_graph::Cache::new(min_free));
        // Allow for the larger expert-graph gain before spending space on input graphs.
        let tail_room = Self::decode_graph_budget(layers);
        self.input_graphs = Some(tail_graph::Cache::new(min_free.saturating_add(tail_room)));
    }

    pub(super) fn expert_ids(&self, gpu: &Gpu, row: usize) -> Result<Vec<i32>> {
        self.experts.inspect_row(gpu, row)
    }
}

#[expect(clippy::large_enum_variant)]
enum AttentionWorkspace {
    Full {
        projections: Projections,
        buffers: qwen_attention::Buffers,
        kv: AttentionScratch,
        index: qsa::Workspace,
    },
    Recurrent {
        projections: Projections,
        qkv: Half,
        z: Half,
        gated: Half,
        a: Float,
        b: Float,
        scan: qwen_gdn::Scratch,
    },
}

pub struct State(LayerState);

enum LayerState {
    Full {
        kv: Q8,
        index: qsa::Cache,
    },
    Recurrent {
        delta: qwen_gdn::State,
        ends: Vec<Option<usize>>,
        rewind: Option<qwen_gdn::RewindRows>,
    },
}

#[derive(Clone, Copy)]
enum Pass<'a> {
    Full,
    Trunk,
    CacheOnly,
    Verify(&'a [Option<usize>]),
}

impl Layer {
    pub fn load(
        gpu: &Gpu,
        archive: &WeightArchive,
        layout: Arc<DecoderLayout>,
        index: usize,
    ) -> Result<Self> {
        let text = &layout.text;
        let kind = *text
            .layer_types
            .get(index)
            .context("Flash Next layer outside trunk")?;
        let prefix = format!("{TEXT}.layers.{index}");
        Self::load_at(
            gpu,
            archive,
            layout,
            &prefix,
            kind,
            moe::DraftExpertPrecision::Original,
        )
    }

    pub(super) fn load_draft(
        gpu: &Gpu,
        archive: &WeightArchive,
        layout: Arc<DecoderLayout>,
        precision: moe::DraftExpertPrecision,
    ) -> Result<Self> {
        ensure!(
            layout.text.mtp_num_hidden_layers == 1,
            "expected one Flash Next draft layer"
        );
        Self::load_at(
            gpu,
            archive,
            layout,
            "mtp.layers.0",
            LayerKind::FullAttention,
            precision,
        )
    }

    fn load_at(
        gpu: &Gpu,
        archive: &WeightArchive,
        layout: Arc<DecoderLayout>,
        prefix: &str,
        kind: LayerKind,
        precision: moe::DraftExpertPrecision,
    ) -> Result<Self> {
        let text = &layout.text;
        let h = text.hidden_size;
        let attention = match kind {
            LayerKind::FullAttention => {
                let prefix = format!("{prefix}.self_attn");
                let matrix = |name, input, output| {
                    Matrix::load(gpu, archive, &format!("{prefix}.{name}"), input, output)
                };
                let norm = |name| {
                    gpu.upload(&floats(
                        archive,
                        &format!("{prefix}.{name}.weight"),
                        &[text.head_dim],
                    )?)
                };
                let qw = text.q_width();
                let kvw = text.kv_width();
                Attention::Full(Box::new(Full {
                    q: matrix("q_proj", h, 2 * qw)?,
                    k: matrix("k_proj", h, kvw)?,
                    v: matrix("v_proj", h, kvw)?,
                    output: matrix("o_proj", qw, h)?,
                    q_norm: norm("q_norm")?,
                    k_norm: norm("k_norm")?,
                    indexer: qsa::Indexer::load(
                        gpu,
                        archive,
                        &format!("{prefix}.indexer"),
                        layout.index,
                    )?,
                }))
            }
            LayerKind::LinearAttention => {
                let prefix = format!("{prefix}.linear_attn");
                let matrix = |name, input, output| {
                    Matrix::load(gpu, archive, &format!("{prefix}.{name}"), input, output)
                };
                let float = |name, width| floats(archive, &format!("{prefix}.{name}"), &[width]);
                let ab = |k| {
                    gpu.upload(&half_words(
                        archive,
                        &format!("{prefix}.in_proj_{k}.weight"),
                        &[text.linear_num_value_heads, h],
                    )?)
                };
                let conv = format!("{prefix}.conv1d.weight");
                let qkv = text.conv_width();
                let v = text.linear_v_width();
                archive.require(&conv, Dtype::Bf16, &[qkv, 1, text.linear_conv_kernel_dim])?;
                Attention::Recurrent(Box::new(Recurrent {
                    qkv: matrix("in_proj_qkv", h, qkv)?,
                    resident_qkv: None,
                    resident_output: None,
                    z: matrix("in_proj_z", h, v)?,
                    output: matrix("out_proj", v, h)?,
                    a: ab("a")?,
                    b: ab("b")?,
                    coeff: qwen_gdn::Weights::upload(
                        gpu,
                        text.into(),
                        &archive.read_u16(&conv)?,
                        &float("A_log", text.linear_num_value_heads)?,
                        &float("dt_bias", text.linear_num_value_heads)?,
                        &float("norm.weight", text.linear_value_head_dim)?,
                        text.rms_norm_eps,
                    )?
                    .with_sigmoid_output(),
                }))
            }
        };
        let mix = |name| {
            residual::Mixer::load(
                gpu,
                archive,
                &format!("{prefix}.{name}_hyper_connection"),
                (h, layout.streams, text.rms_norm_eps),
                true,
            )
        };
        Ok(Self {
            attention,
            mixed_attention: mix("attn")?,
            mixed_ffn: mix("mlp")?,
            experts: moe::RoutedMlp::load_flash_next_precision(
                gpu,
                archive,
                &format!("{prefix}.mlp"),
                layout.experts,
                precision,
            )?,
            layout,
        })
    }

    pub(super) fn cache_recurrent_qkv(&mut self, gpu: &Gpu) -> Result<u64> {
        let Attention::Recurrent(l) = &mut self.attention else {
            return Ok(0);
        };
        ensure!(
            l.resident_qkv.is_none(),
            "recurrent QKV is already resident"
        );
        let weights = l.qkv.reconstruct_fp16_basis(gpu)?;
        let bytes = (weights.len() * std::mem::size_of::<u16>()) as u64;
        l.resident_qkv = Some(weights);
        Ok(bytes)
    }

    pub(super) fn cache_recurrent_output(&mut self, gpu: &Gpu) -> Result<u64> {
        let Attention::Recurrent(l) = &mut self.attention else {
            return Ok(0);
        };
        ensure!(
            l.resident_output.is_none(),
            "recurrent output projection is already resident"
        );
        let weights = l.output.reconstruct_fp16_basis(gpu)?;
        let bytes = (weights.len() * std::mem::size_of::<u16>()) as u64;
        l.resident_output = Some(weights);
        Ok(bytes)
    }

    pub(super) fn select_draft_int8(&mut self, on: bool) -> Result<()> {
        self.experts.select_draft_int8(on)
    }

    pub fn state(&self, gpu: &Gpu, pool: usize, slots: usize, rewind: usize) -> Result<State> {
        self.state_with_encoding(gpu, pool, slots, rewind, Encoding::Direct)
    }

    pub fn state_with_encoding(
        &self,
        gpu: &Gpu,
        pool: usize,
        slots: usize,
        rewind: usize,
        encoding: Encoding,
    ) -> Result<State> {
        self.state_for_pipeline(gpu, pool, slots, rewind, encoding, None)
    }

    pub(super) fn state_for_pipeline(
        &self,
        gpu: &Gpu,
        pool: usize,
        slots: usize,
        rewind: usize,
        encoding: Encoding,
        draft: Option<(usize, usize)>,
    ) -> Result<State> {
        let text = &self.layout.text;
        Ok(State(match &self.attention {
            Attention::Full(layer) => LayerState::Full {
                kv: Q8::with_encoding(
                    gpu,
                    text.num_key_value_heads,
                    text.head_dim,
                    pool,
                    encoding,
                )?,
                index: layer.indexer.cache(gpu, pool, slots, rewind)?,
            },
            Attention::Recurrent(_) => {
                let (live, depth) = draft.unwrap_or_default();
                LayerState::Recurrent {
                    delta: qwen_gdn::State::new(gpu, text.into(), slots + live)?,
                    ends: vec![None; slots],
                    rewind: (depth > 1)
                        .then(|| qwen_gdn::RewindRows::new(gpu, text.into(), live, depth - 1))
                        .transpose()?,
                }
            }
        }))
    }

    pub fn workspace(&self, gpu: &Gpu, rows: usize, vision: bool) -> Result<Workspace> {
        self.workspace_for(gpu, rows, vision, rows)
    }

    pub(super) fn workspace_for(
        &self,
        gpu: &Gpu,
        rows: usize,
        vision: bool,
        expert_rows: usize,
    ) -> Result<Workspace> {
        let t = &self.layout.text;
        ensure!(
            (1..=4096).contains(&rows) && (1..=rows).contains(&expert_rows),
            "invalid Flash Next batch size"
        );
        let attention = match &self.attention {
            Attention::Full(l) => {
                let mut buffers = qwen_attention::Buffers::new(
                    gpu,
                    t,
                    rows,
                    qwen_attention::Widths::shared(t, false),
                )?;
                if vision {
                    buffers.enable_mrope(gpu, t)?;
                }
                AttentionWorkspace::Full {
                    projections: Projections::new(gpu, &[&l.q, &l.k, &l.v, &l.output], rows, true)?,
                    buffers,
                    kv: AttentionScratch::with_head_dim(
                        gpu,
                        t.num_attention_heads,
                        t.num_key_value_heads,
                        t.head_dim,
                        rows,
                    )?,
                    index: l.indexer.workspace(gpu, rows)?,
                }
            }
            Attention::Recurrent(l) => AttentionWorkspace::Recurrent {
                projections: Projections::new(gpu, &[&l.qkv, &l.z, &l.output], rows, true)?,
                qkv: gpu.zeros(rows * t.conv_width())?,
                z: gpu.zeros(rows * t.linear_v_width())?,
                gated: gpu.zeros(rows * t.linear_v_width())?,
                a: gpu.zeros(rows * t.linear_num_value_heads)?,
                b: gpu.zeros(rows * t.linear_num_value_heads)?,
                scan: qwen_gdn::Scratch::with_prompt_gates(
                    gpu,
                    t.into(),
                    rows,
                    self.layout.is_qwen4_moe(),
                )?,
            },
        };
        Ok(Workspace {
            tail_graphs: None,
            input_graphs: None,
            rows,
            attention,
            input: gpu.zeros(rows * t.hidden_size)?,
            update: gpu.zeros(rows * t.hidden_size)?,
            attention_mix: self.mixed_attention.workspace(gpu, rows)?,
            mlp_mix: self.mixed_ffn.workspace(gpu, expert_rows)?,
            experts: self.experts.workspace(gpu, expert_rows)?,
        })
    }

    #[expect(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        gpu: &Gpu,
        work: &mut Workspace,
        state: &mut State,
        streams: &mut Float,
        positions: &CudaSlice<i32>,
        mrope: Option<&CudaSlice<i32>>,
        batch: &[qsa::Span],
    ) -> Result<()> {
        self.forward_observed(
            gpu,
            work,
            state,
            streams,
            positions,
            mrope,
            batch,
            |_, _| Ok(()),
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub fn forward_observed(
        &self,
        gpu: &Gpu,
        work: &mut Workspace,
        state: &mut State,
        streams: &mut Float,
        positions: &CudaSlice<i32>,
        mrope: Option<&CudaSlice<i32>>,
        batch: &[qsa::Span],
        observe: impl FnMut(&'static str, Boundary<'_>) -> Result<()>,
    ) -> Result<()> {
        let batch = CheckedBatch::new(
            batch,
            positions.len(),
            self.layout.text.max_position_embeddings,
        )?;
        self.run(
            gpu,
            work,
            state,
            streams,
            positions,
            mrope,
            &batch,
            Pass::Full,
            None,
            false,
            observe,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_trunk(
        &self,
        gpu: &Gpu,
        work: &mut Workspace,
        state: &mut State,
        streams: &mut Float,
        positions: &CudaSlice<i32>,
        mrope: Option<&CudaSlice<i32>>,
        batch: &CheckedBatch<'_, '_>,
        checkpoints: &[Option<usize>],
        qsa_scratch: Option<&mut Float>,
        replay_tail: bool,
    ) -> Result<()> {
        ensure!(
            checkpoints.is_empty() || batch.spans.len() == checkpoints.len(),
            "invalid Flash Next checkpoint batch"
        );
        let pass = if checkpoints.is_empty() {
            Pass::Trunk
        } else {
            Pass::Verify(checkpoints)
        };
        self.run(
            gpu,
            work,
            state,
            streams,
            positions,
            mrope,
            batch,
            pass,
            qsa_scratch,
            replay_tail,
            |_, _| Ok(()),
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub(super) fn cache_only(
        &self,
        gpu: &Gpu,
        work: &mut Workspace,
        state: &mut State,
        streams: &mut Float,
        positions: &CudaSlice<i32>,
        mrope: Option<&CudaSlice<i32>>,
        batch: &[qsa::Span],
    ) -> Result<()> {
        ensure!(
            matches!(self.attention, Attention::Full(_)),
            "Flash Next cache-only write requires full attention"
        );
        let batch = CheckedBatch::new(
            batch,
            positions.len(),
            self.layout.text.max_position_embeddings,
        )?;
        self.run(
            gpu,
            work,
            state,
            streams,
            positions,
            mrope,
            &batch,
            Pass::CacheOnly,
            None,
            false,
            |_, _| Ok(()),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        gpu: &Gpu,
        work: &mut Workspace,
        state: &mut State,
        streams: &mut Float,
        positions: &CudaSlice<i32>,
        mrope: Option<&CudaSlice<i32>>,
        batch: &CheckedBatch<'_, '_>,
        pass: Pass<'_>,
        mut qsa_scratch: Option<&mut Float>,
        replay_tail: bool,
        mut observe: impl FnMut(&'static str, Boundary<'_>) -> Result<()>,
    ) -> Result<()> {
        let t = &self.layout.text;
        let rows = batch.rows;
        let batch = batch.spans;
        ensure!(
            rows > 0
                && rows == positions.len()
                && rows <= work.rows
                && rows <= streams.len() / (t.hidden_size * self.layout.streams),
            "invalid Flash Next stream buffer"
        );
        let words = rows * t.hidden_size;
        let cache_only = matches!(pass, Pass::CacheOnly);
        let scope = (replay_tail
            && work.tail_graphs.is_some()
            && gpu.use_sm80_qwen4_prefetch
            && gpu.stable_fp16_matmul
            && rows <= tail_graph::MAX_ROWS
            && batch.iter().all(|lane| {
                lane.position > 0 && (matches!(pass, Pass::Verify(_)) || lane.rows.len() == 1)
            }))
        .then(|| tail_graph::Scope::new(gpu, streams));
        let layer_key = self as *const Self as usize;
        {
            let mut prepare = || -> Result<()> {
                self.mixed_attention
                    .mix(gpu, &mut work.attention_mix, streams, &mut work.input, rows)?
                    .context("missing Flash Next attention injection gate")?;
                observe("attention_input", Boundary::Half(&work.input, words))?;
                match (&self.attention, &mut work.attention) {
                    (
                        Attention::Full(l),
                        AttentionWorkspace::Full {
                            projections: p,
                            buffers: b,
                            ..
                        },
                    ) => {
                        if gpu.use_sm80_qwen4_prefetch
                            && gpu.use_fp16_thin
                            && gpu.stable_fp16_matmul
                            && !(gpu.use_fp16_partitions && gpu.partitioned_fp16.is_some())
                            && rows <= 32
                            && (t.hidden_size, t.q_width(), t.kv_width()) == (2048, 4096, 512)
                            && let (Some(wq), Some(wk), Some(wv)) = (
                                l.q.dense_weights(),
                                l.k.dense_weights(),
                                l.v.dense_weights(),
                            )
                        {
                            let input = gpu.read(&work.input);
                            let (wk, wv) = (gpu.read(wk), gpu.read(wv));
                            let (k, v) = (gpu.write(&mut b.k), gpu.write(&mut b.v));
                            status(
                                unsafe {
                                    if cache_only {
                                        ampweave_qwen4_cache_inputs(
                                            gpu.raw(),
                                            input,
                                            wk,
                                            wv,
                                            k,
                                            v,
                                            rows as i32,
                                        )
                                    } else {
                                        ampweave_prefetch_qwen4_attention_inputs(
                                            gpu.raw(),
                                            input,
                                            gpu.read(wq),
                                            wk,
                                            wv,
                                            gpu.write(&mut b.q),
                                            k,
                                            v,
                                            rows as i32,
                                        )
                                    }
                                },
                                "Qwen4 full attention input projections",
                            )?;
                        } else {
                            if !cache_only {
                                l.q.half(gpu, p, &work.input, &mut b.q, rows)?;
                            }
                            l.k.half(gpu, p, &work.input, &mut b.k, rows)?;
                            l.v.half(gpu, p, &work.input, &mut b.v, rows)?;
                        }
                    }
                    (
                        Attention::Recurrent(l),
                        AttentionWorkspace::Recurrent {
                            projections: p,
                            qkv,
                            z,
                            a,
                            b,
                            ..
                        },
                    ) => {
                        let ab = (rows, t.hidden_size, t.linear_num_value_heads);
                        let paired_gates = self.layout.is_qwen4_moe()
                            && gpu.stable_fp16_matmul
                            && (ab.1, ab.2) == (2048, 32);
                        let short = gpu.use_sm80_qwen4_prefetch
                            && gpu.stable_fp16_matmul
                            && rows <= 32
                            && (t.hidden_size, t.conv_width(), t.linear_v_width())
                                == (2048, 8192, 4096);
                        let pair = if short {
                            l.qkv.dense_weights().zip(l.z.dense_weights())
                        } else {
                            None
                        };
                        if paired_gates && let Some((wq, wz)) = pair {
                            status(
                                unsafe {
                                    ampweave_qwen4_recurrent_inputs(
                                        gpu.raw(),
                                        gpu.read(&work.input),
                                        gpu.read(wq),
                                        gpu.read(wz),
                                        gpu.read(&l.a),
                                        gpu.read(&l.b),
                                        gpu.write(qkv),
                                        gpu.write(z),
                                        gpu.write(a),
                                        gpu.write(b),
                                        rows as i32,
                                    )
                                },
                                "Qwen4 recurrent input projections",
                            )?;
                        } else {
                            if let Some((wq, wz)) = pair {
                                status(
                                    unsafe {
                                        ampweave_prefetch_qkv_z(
                                            gpu.raw(),
                                            gpu.read(&work.input),
                                            gpu.read(wq),
                                            gpu.read(wz),
                                            gpu.write(qkv),
                                            gpu.write(z),
                                            rows as i32,
                                        )
                                    },
                                    "Qwen4 paired recurrent input projections",
                                )?;
                            } else {
                                if let Some(weights) = l.resident_qkv.as_ref() {
                                    gpu.gemm(
                                        &work.input,
                                        weights,
                                        qkv,
                                        (rows, t.hidden_size, t.conv_width()),
                                        true,
                                        false,
                                    )?;
                                } else {
                                    l.qkv.half(gpu, p, &work.input, qkv, rows)?;
                                }
                                l.z.half(gpu, p, &work.input, z, rows)?;
                            }
                            if paired_gates {
                                let project = if gpu.use_sm80_qwen4_prefetch {
                                    ampweave_gdn_pair_projection_sm80
                                } else {
                                    ampweave_gdn_pair_projection
                                };
                                status(
                                    unsafe {
                                        project(
                                            gpu.raw(),
                                            gpu.read(&work.input),
                                            gpu.read(&l.a),
                                            gpu.read(&l.b),
                                            gpu.write(a),
                                            gpu.write(b),
                                            rows as i32,
                                        )
                                    },
                                    "Qwen4 paired recurrent projections",
                                )?;
                            } else {
                                gpu.gemm(&work.input, &l.a, a, ab, true, true)?;
                                gpu.gemm(&work.input, &l.b, b, ab, true, true)?;
                            }
                        }
                    }
                    _ => anyhow::bail!("Flash Next attention workspace differs"),
                }
                Ok(())
            };
            let reused = match (&mut work.input_graphs, scope) {
                (Some(cache), Some(scope)) => {
                    cache.replay(gpu, scope, (layer_key, rows), &mut prepare)?
                }
                _ => false,
            };
            if !reused {
                prepare()?;
            }
        }
        let gate = self
            .mixed_attention
            .injection(&work.attention_mix, rows)
            .context("missing Flash Next attention injection gate")?;
        match (&self.attention, &mut work.attention, &mut state.0) {
            (
                Attention::Full(l),
                AttentionWorkspace::Full {
                    projections: p,
                    buffers: b,
                    kv,
                    index,
                },
                LayerState::Full {
                    kv: cache,
                    index: pools,
                },
            ) => {
                let fp16 = cache.encoding() == Encoding::Rotated;
                if cache_only {
                    b.prepare_cache_format(gpu, t, &l.k_norm, positions, mrope, fp16)?;
                } else {
                    b.prepare_format(gpu, t, &l.q_norm, &l.k_norm, positions, mrope, fp16)?;
                    observe(
                        "query_gate_projection",
                        Boundary::Half(&b.q, rows * 2 * t.q_width()),
                    )?;
                    observe(
                        "prepared_query",
                        Boundary::Half(&b.q_ready, rows * t.q_width()),
                    )?;
                }
                observe(
                    "prepared_key",
                    Boundary::Half(&b.k_ready, rows * t.kv_width()),
                )?;
                observe(
                    "prepared_value",
                    Boundary::Half(&b.v_ready, rows * t.kv_width()),
                )?;
                let score_queries = !cache_only
                    && batch
                        .iter()
                        .any(|span| l.indexer.needs_queries(span.position + span.rows.len()));
                l.indexer
                    .project_for(gpu, index, &work.input, rows, score_queries)?;
                let index_batched = matches!(pass, Pass::Trunk | Pass::Verify(_))
                    && l.indexer.try_append_short(gpu, index, pools, batch)?;
                for span in batch {
                    if !index_batched {
                        l.indexer.append(gpu, index, pools, span)?;
                    }
                    kv.append_paged(
                        gpu,
                        cache,
                        &b.k_ready,
                        &b.v_ready,
                        span.rows.clone(),
                        span.position,
                        span.pages,
                    )?;
                    if cache_only {
                        continue;
                    }
                    // The expert kernels run after attention and overwrite their scratch.
                    let (window, mut reduction, mut pool_scratch) =
                        if span.position >= 2 * QSA_HALF_WINDOW_ROWS {
                            (None, None, Some(work.experts.staging()))
                        } else {
                            let (window, reduction) = kv.prepare_qsa_prefill(
                                gpu,
                                cache,
                                span,
                                t.num_attention_heads,
                                work.experts.staging(),
                            )?;
                            (window, reduction, None)
                        };
                    let width = reduction.as_ref().map_or(qsa::SLAB, |r| r.rows());
                    let group = l.indexer.selection_rows(gpu);
                    for start in (0..span.rows.len()).step_by(group) {
                        let end = (start + group).min(span.rows.len());
                        // The attention output projection writes this buffer after selection.
                        let spare = qsa_scratch.as_deref_mut().or_else(|| {
                            (gpu.use_paged_qsa && gpu.use_wide_qsa).then_some(&mut work.update)
                        });
                        // Ranking and pool preparation run in order on the same stream.
                        // The winners live separately, so pool preparation can reuse the buffer.
                        let expert_scratch =
                            if gpu.use_sm80_qwen4_prefetch && end - start > qsa::SLAB {
                                pool_scratch.as_deref_mut()
                            } else {
                                None
                            };
                        let selected = l.indexer.select_with_rank_scratch(
                            gpu,
                            index,
                            pools,
                            span,
                            start..end,
                            spare,
                            expert_scratch,
                        )?;
                        if let Some(scratch) = pool_scratch.as_deref_mut()
                            && kv.attend_reused_pools(
                                gpu,
                                cache,
                                &b.q_ready,
                                &mut b.attended,
                                t.num_attention_heads,
                                &selected,
                                scratch,
                            )?
                        {
                            continue;
                        }
                        for slab in selected.slabs(width) {
                            kv.attend_selected(
                                gpu,
                                cache,
                                &b.q_ready,
                                &mut b.attended,
                                t.num_attention_heads,
                                &slab,
                                window.as_ref(),
                                reduction.as_mut(),
                            )?;
                        }
                    }
                }
                if cache_only {
                    return Ok(());
                }
                observe("attended", Boundary::Half(&b.attended, rows * t.q_width()))?;
                b.gate_format(gpu, t, rows, fp16)?;
                observe(
                    "gated_attention",
                    Boundary::Half(&b.gated, rows * t.q_width()),
                )?;
                l.output.float(gpu, p, &b.gated, &mut work.update, rows)?;
            }
            (
                Attention::Recurrent(l),
                AttentionWorkspace::Recurrent {
                    projections: p,
                    qkv,
                    z,
                    gated,
                    a,
                    b,
                    scan,
                },
                LayerState::Recurrent {
                    delta,
                    ends,
                    rewind,
                },
            ) => {
                let inputs = qwen_gdn::Inputs { qkv, z, a, b };
                let fast_recurrent = self.layout.is_qwen4_moe() && gpu.use_qwen4_fast_recurrent;
                let grouped = fast_recurrent
                    && (2..=MAX_STATE_SLOTS).contains(
                        &batch
                            .iter()
                            .filter(|job| job.rows.len() <= qwen_gdn::SHORT_ROWS)
                            .count(),
                    );
                let mut short = [qwen_gdn::ShortLane::default(); MAX_STATE_SLOTS];
                let mut short_count = 0;
                for (i, job) in batch.iter().enumerate() {
                    let end = ends
                        .get_mut(job.slot)
                        .context("invalid Flash Next state slot")?;
                    if job.position == 0 {
                        delta.reset(gpu, job.slot)?;
                    } else {
                        ensure!(
                            *end == Some(job.position),
                            "missing Flash Next recurrent state"
                        );
                    }
                    let checkpoint = match pass {
                        Pass::Verify(checkpoints) => checkpoints[i],
                        _ => None,
                    };
                    if grouped && job.rows.len() <= qwen_gdn::SHORT_ROWS {
                        short[short_count] = qwen_gdn::ShortLane {
                            slot: job.slot,
                            first: job.rows.start,
                            count: job.rows.len(),
                            checkpoint,
                        };
                        short_count += 1;
                        continue;
                    }
                    if let Some(save) = checkpoint {
                        scan.forward_rewind(
                            gpu,
                            &l.coeff,
                            delta,
                            job.slot,
                            job.rows.clone(),
                            inputs,
                            gated,
                            save,
                            rewind.as_mut(),
                        )?;
                    } else if fast_recurrent && job.rows.len() >= 64 {
                        scan.forward_prefill(
                            gpu,
                            &l.coeff,
                            delta,
                            job.slot,
                            job.rows.clone(),
                            inputs,
                            gated,
                        )?;
                    } else {
                        scan.forward(
                            gpu,
                            &l.coeff,
                            delta,
                            job.slot,
                            job.rows.clone(),
                            inputs,
                            gated,
                            None,
                        )?;
                    }
                    *end = Some(job.position + job.rows.len());
                }
                if grouped {
                    for lanes in qwen_gdn::short_groups(&short[..short_count]) {
                        scan.forward_short_batch(
                            gpu,
                            &l.coeff,
                            delta,
                            inputs,
                            gated,
                            lanes,
                            rewind.as_mut(),
                        )?;
                    }
                    for job in batch {
                        ends[job.slot] = Some(job.position + job.rows.len());
                    }
                }
                if let Some(weights) = l.resident_output.as_ref() {
                    gpu.gemm(
                        gated,
                        weights,
                        &mut work.update,
                        (rows, t.linear_v_width(), t.hidden_size),
                        true,
                        false,
                    )?;
                } else {
                    l.output.float(gpu, p, gated, &mut work.update, rows)?;
                }
            }
            _ => anyhow::bail!("Flash Next layer state and workspace differ"),
        }
        observe("attention_update", Boundary::Float(&work.update, words))?;
        let mut eager = || -> Result<()> {
            let gate = self
                .mixed_ffn
                .mix_after_add(
                    gpu,
                    &mut work.mlp_mix,
                    streams,
                    &mut work.input,
                    (gate, &work.update),
                    |updated| {
                        observe(
                            "attention_residual",
                            Boundary::Float(updated, words * self.layout.streams),
                        )
                    },
                )?
                .context("missing Flash Next MLP injection gate")?;
            observe("expert_input", Boundary::Half(&work.input, words))?;
            self.experts
                .forward(gpu, &mut work.experts, &work.input, &mut work.update, rows)?;
            observe("expert_routes", Boundary::Experts(&work.experts))?;
            observe("expert_update", Boundary::Float(&work.update, words))?;
            gate.add(gpu, streams, &work.update)
        };
        if let (Some(cache), Some(scope)) = (&mut work.tail_graphs, scope)
            && cache.replay(gpu, scope, (layer_key, rows), &mut eager)?
        {
            return Ok(());
        }
        eager()
    }

    /// The checkpoint follows the known input. Replay only accepted proposals.
    pub(super) fn rewind_verification(
        &self,
        gpu: &Gpu,
        work: &mut Workspace,
        state: &mut State,
        rejected: &[DraftRewind],
    ) -> Result<()> {
        if let (
            Attention::Recurrent(l),
            AttentionWorkspace::Recurrent { scan, .. },
            LayerState::Recurrent {
                delta,
                ends,
                rewind,
            },
        ) = (&self.attention, &mut work.attention, &mut state.0)
        {
            let fast = self.layout.is_qwen4_moe() && gpu.use_qwen4_fast_recurrent;
            let short_replay = |count| (1..=qwen_gdn::SHORT_ROWS).contains(&count);
            let replay_count = rejected.iter().filter(|r| short_replay(r.accepted)).count();
            let grouped = fast && (2..=MAX_STATE_SLOTS).contains(&replay_count);
            let mut lanes = [(0, 0); MAX_STATE_SLOTS];
            let mut count = 0;
            for r in rejected {
                let end = ends
                    .get_mut(r.slot)
                    .context("invalid Flash Next rewind slot")?;
                ensure!(
                    end.is_some_and(|end| end > r.committed),
                    "Flash Next verification did not advance"
                );
                if fast {
                    // The next verification overwrites the discarded state in the scratch slot.
                    delta.swap_slots(r.slot, r.checkpoint)?;
                } else {
                    delta.copy_slot(gpu, r.checkpoint, r.slot)?;
                }
                if r.accepted != 0 {
                    if grouped && short_replay(r.accepted) {
                        lanes[count] = (r.slot, r.accepted);
                        count += 1;
                    } else {
                        rewind
                            .as_ref()
                            .context("missing Flash Next replay inputs")?
                            .advance(gpu, scan, &l.coeff, delta, r.slot, r.accepted)?;
                    }
                }
                *end = Some(r.committed);
            }
            if grouped {
                let rewind = rewind
                    .as_ref()
                    .context("missing Flash Next replay inputs")?;
                for group in qwen_gdn::short_groups(&lanes[..count]) {
                    rewind.advance_batch(gpu, scan, &l.coeff, delta, group)?;
                }
            }
        }
        Ok(())
    }
}

impl State {
    pub fn copy_recurrent_slot(&mut self, gpu: &Gpu, from: usize, to: usize) -> Result<()> {
        if let LayerState::Recurrent { delta, ends, .. } = &mut self.0 {
            let at = ends
                .get(from)
                .copied()
                .flatten()
                .context("missing Flash Next snapshot")?;
            ensure!(to < ends.len(), "invalid Flash Next snapshot slot");
            delta.copy_slot(gpu, from, to)?;
            ends[to] = Some(at);
        }
        Ok(())
    }
}
