//! One complete GLM5 transformer layer.
use super::{
    super::{Const, Gpu, Ptr, qwen_gdn::State, status},
    linear::{Matrix, Projections, floats, normalize},
    moe::{self, RoutedMlp},
    recurrent::{self, Sequence},
    residual::{Mixer, Scratch},
    sparse,
};
use ampweave_core::{
    glm5::{Attention, Checkpoint, TEXT},
    model::WeightArchive,
};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;

unsafe extern "C" {
    fn ampweave_qwen4_shared_swiglu(
        stream: Ptr,
        input: Const,
        gate: Const,
        up: Const,
        output: Ptr,
        spare: Ptr,
        rows: i32,
    ) -> i32;
    fn ampweave_glm5_swiglu(
        stream: Ptr,
        gate: Ptr,
        up: Const,
        rows: i32,
        width: i32,
        cap: f32,
    ) -> i32;
}

pub(super) enum Observed<'a> {
    Half(&'a CudaSlice<u16>),
    Float(&'a CudaSlice<f32>),
}

pub(crate) struct FeedForward {
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    width: usize,
    cap: f32,
}

pub(crate) struct FfnScratch {
    projections: Projections,
    gate: CudaSlice<u16>,
    up: CudaSlice<u16>,
}

impl FeedForward {
    pub(in crate::native) fn retain_bases(&mut self, gpu: &Gpu, room: &mut usize) -> Result<()> {
        for matrix in [&mut self.gate, &mut self.up, &mut self.down] {
            matrix.retain_basis(gpu, room)?;
        }
        Ok(())
    }

    pub fn load(gpu: &Gpu, pack: &Checkpoint, prefix: &str, width: usize) -> Result<Self> {
        Self::load_weights(
            gpu,
            &pack.weights,
            prefix,
            pack.text.hidden_size,
            width,
            pack.text.swiglu_limit,
        )
    }

    pub(crate) fn load_weights(
        gpu: &Gpu,
        weights: &WeightArchive,
        prefix: &str,
        hidden: usize,
        width: usize,
        cap: f32,
    ) -> Result<Self> {
        Self::load_named(
            gpu,
            weights,
            prefix,
            ["gate_proj", "up_proj", "down_proj"],
            (hidden, width),
            cap,
        )
    }

    pub(crate) fn load_named(
        gpu: &Gpu,
        weights: &WeightArchive,
        prefix: &str,
        keys: [&str; 3],
        (hidden, width): (usize, usize),
        cap: f32,
    ) -> Result<Self> {
        let load = |name, input, output| {
            Matrix::load(gpu, weights, &format!("{prefix}.{name}"), input, output)
        };
        Ok(Self {
            gate: load(keys[0], hidden, width)?,
            up: load(keys[1], hidden, width)?,
            down: load(keys[2], width, hidden)?,
            width,
            cap,
        })
    }

    pub fn workspace(&self, gpu: &Gpu, rows: usize, direct: bool) -> Result<FfnScratch> {
        Ok(FfnScratch {
            projections: Projections::new(gpu, &[&self.gate, &self.up, &self.down], rows, direct)?,
            gate: gpu.zeros(rows * self.width)?,
            up: gpu.zeros(rows * self.width)?,
        })
    }

    pub fn projection_need(&self, rows: usize, direct: bool) -> (usize, usize) {
        Projections::need(&[&self.gate, &self.up, &self.down], rows, direct)
    }

    pub(super) fn shared_parts(
        &self,
        gpu: &Gpu,
        scratch: &mut FfnScratch,
    ) -> Option<([Const; 3], [Ptr; 2])> {
        if self.width != 512 || self.cap != 0.0 {
            return None;
        }
        let weights = [
            self.gate.dense_weights()?,
            self.up.dense_weights()?,
            self.down.dense_weights()?,
        ];
        if weights.iter().any(|w| w.len() != 512 * 2048) {
            return None;
        }
        Some((
            weights.map(|w| gpu.read(w)),
            [gpu.write(&mut scratch.gate), gpu.write(&mut scratch.up)],
        ))
    }

    pub fn forward(
        &self,
        gpu: &Gpu,
        w: &mut FfnScratch,
        x: &CudaSlice<u16>,
        y: &mut CudaSlice<f32>,
        rows: usize,
    ) -> Result<()> {
        if gpu.use_sm80_qwen4_prefetch
            && gpu.use_fp16_thin
            && gpu.stable_fp16_matmul
            && !gpu.use_fp16_partitions
            && self.width == 512
            && self.cap == 0.0
            && (1..=64).contains(&rows)
            && x.len() >= rows * 2048
            && w.gate.len().min(w.up.len()) >= rows * self.width
            && let (Some(gate), Some(up)) = (self.gate.dense_weights(), self.up.dense_weights())
            && gate.len() == 2048 * 512
            && up.len() == 2048 * 512
        {
            status(
                unsafe {
                    ampweave_qwen4_shared_swiglu(
                        gpu.raw(),
                        gpu.read(x),
                        gpu.read(gate),
                        gpu.read(up),
                        gpu.write(&mut w.gate),
                        gpu.write(&mut w.up),
                        rows as i32,
                    )
                },
                "Qwen4 shared expert SwiGLU",
            )?;
        } else {
            self.gate
                .half(gpu, &mut w.projections, x, &mut w.gate, rows)?;
            self.up.half(gpu, &mut w.projections, x, &mut w.up, rows)?;
            status(
                unsafe {
                    ampweave_glm5_swiglu(
                        gpu.raw(),
                        gpu.write(&mut w.gate),
                        gpu.read(&w.up),
                        rows as i32,
                        self.width as i32,
                        self.cap,
                    )
                },
                "GLM5 clamped SwiGLU",
            )?;
        }
        self.down.float(gpu, &mut w.projections, &w.gate, y, rows)
    }
}

struct Site {
    mixer: Mixer,
    norm: CudaSlice<f32>,
}

impl Site {
    fn load(gpu: &Gpu, pack: &Checkpoint, layer: usize, attention: bool) -> Result<Self> {
        let norm = if attention {
            "input_layernorm"
        } else {
            "post_attention_layernorm"
        };
        Ok(Self {
            mixer: Mixer::load(gpu, pack, layer, attention)?,
            norm: gpu.upload(&floats(
                &pack.weights,
                &format!("{TEXT}{layer}.{norm}.weight"),
                &[pack.text.hidden_size],
            )?)?,
        })
    }
}

enum AttentionBlock {
    Recurrent(Box<recurrent::Block>),
    Sparse(Box<sparse::Block>),
}

#[expect(clippy::large_enum_variant)]
enum FeedForwardBlock {
    Dense(FeedForward),
    Routed(Box<RoutedMlp>),
}

#[expect(clippy::large_enum_variant)]
pub enum LayerState {
    Recurrent(State),
    Sparse(sparse::Cache),
}

#[derive(Clone, Copy)]
pub enum Plan<'a> {
    Recurrent(&'a [Sequence]),
    Sparse(&'a sparse::Batch),
}

impl Plan<'_> {
    fn rows(self) -> usize {
        match self {
            Self::Recurrent(segments) => segments.last().map_or(0, |s| s.rows.end),
            Self::Sparse(batch) => batch.rows(),
        }
    }
}

pub struct Layer {
    attention: AttentionBlock,
    attn: Site,
    mlp: FeedForwardBlock,
    ffn: Site,
    hidden: usize,
    streams: usize,
    eps: f32,
}

enum AttentionScratch {
    Recurrent(Box<recurrent::Workspace>),
    Sparse(Box<sparse::Workspace>),
}

#[expect(clippy::large_enum_variant)]
enum MlpScratch {
    Dense(FfnScratch),
    Routed(moe::Workspace),
}

pub struct Workspace {
    attention: AttentionScratch,
    mlp: MlpScratch,
    mixer: Scratch,
    collapsed: CudaSlice<u16>,
    normalized: CudaSlice<u16>,
    branch: CudaSlice<f32>,
    rows: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct WorkspaceKey {
    attention: (bool, (usize, usize)),
    experts: (bool, (usize, usize)),
}

impl Layer {
    pub fn load(gpu: &Gpu, pack: &Checkpoint, layer: usize) -> Result<Self> {
        let cfg = &pack.text;
        let attention = match cfg.layer_types.get(layer) {
            Some(Attention::LinearAttention) => {
                AttentionBlock::Recurrent(Box::new(recurrent::Block::load(gpu, pack, layer)?))
            }
            Some(Attention::DeepseekSparseAttention) => {
                AttentionBlock::Sparse(Box::new(sparse::Block::load(gpu, pack, layer)?))
            }
            None => anyhow::bail!("GLM5 layer index is outside the trunk"),
        };
        let mlp = if cfg.is_dense(layer) {
            FeedForwardBlock::Dense(FeedForward::load(
                gpu,
                pack,
                &format!("{TEXT}{layer}.mlp"),
                cfg.intermediate_size,
            )?)
        } else {
            FeedForwardBlock::Routed(Box::new(RoutedMlp::load(gpu, pack, layer)?))
        };
        Ok(Self {
            attention,
            mlp,
            attn: Site::load(gpu, pack, layer, true)?,
            ffn: Site::load(gpu, pack, layer, false)?,
            hidden: pack.text.hidden_size,
            streams: pack.text.hc_mult,
            eps: pack.text.rms_norm_eps,
        })
    }

    pub fn state(
        &self,
        gpu: &Gpu,
        slots: usize,
        capacity: usize,
        precision: sparse::Precision,
    ) -> Result<LayerState> {
        match &self.attention {
            AttentionBlock::Recurrent(attn) => Ok(LayerState::Recurrent(attn.state(gpu, slots)?)),
            AttentionBlock::Sparse(attn) => Ok(LayerState::Sparse(
                attn.cache(gpu, capacity, slots, precision)?,
            )),
        }
    }

    pub(super) fn workspace_key(&self, rows: usize, direct: bool) -> WorkspaceKey {
        WorkspaceKey {
            attention: match &self.attention {
                AttentionBlock::Recurrent(block) => (false, block.projection_need(rows, direct)),
                AttentionBlock::Sparse(block) => (true, block.projection_need(rows, direct)),
            },
            experts: match &self.mlp {
                FeedForwardBlock::Dense(block) => (false, block.projection_need(rows, direct)),
                FeedForwardBlock::Routed(block) => (true, block.projection_need(rows)),
            },
        }
    }

    pub fn workspace(&self, gpu: &Gpu, rows: usize, direct: bool) -> Result<Workspace> {
        ensure!(
            (1..=4096).contains(&rows),
            "invalid GLM5 layer workspace rows"
        );
        let count = rows * self.hidden;
        Ok(Workspace {
            attention: match &self.attention {
                AttentionBlock::Recurrent(attn) => {
                    AttentionScratch::Recurrent(Box::new(attn.workspace(gpu, rows, direct)?))
                }
                AttentionBlock::Sparse(attn) => {
                    AttentionScratch::Sparse(Box::new(attn.workspace(gpu, rows, direct)?))
                }
            },
            mlp: match &self.mlp {
                FeedForwardBlock::Dense(dense) => {
                    MlpScratch::Dense(dense.workspace(gpu, rows, direct)?)
                }
                FeedForwardBlock::Routed(routed) => {
                    MlpScratch::Routed(routed.workspace(gpu, rows)?)
                }
            },
            mixer: self.attn.mixer.workspace(gpu, rows)?,
            collapsed: gpu.zeros(count)?,
            normalized: gpu.zeros(count)?,
            branch: gpu.zeros(count)?,
            rows,
        })
    }

    pub fn forward(
        &self,
        gpu: &Gpu,
        w: &mut Workspace,
        state: &mut LayerState,
        streams: &mut CudaSlice<f32>,
        plan: Plan<'_>,
    ) -> Result<()> {
        self.forward_observed(gpu, w, state, streams, plan, |_, _, _| Ok(()))
    }

    pub(super) fn forward_observed(
        &self,
        gpu: &Gpu,
        w: &mut Workspace,
        state: &mut LayerState,
        streams: &mut CudaSlice<f32>,
        plan: Plan<'_>,
        mut observe: impl FnMut(&'static str, usize, Observed<'_>) -> Result<()>,
    ) -> Result<()> {
        let rows = plan.rows();
        ensure!(
            (1..=w.rows).contains(&rows) && rows <= streams.len() / (self.streams * self.hidden),
            "invalid GLM5 layer input or workspace"
        );
        for (site, attention) in [(&self.attn, true), (&self.ffn, false)] {
            site.mixer
                .mix(gpu, &mut w.mixer, streams, &mut w.collapsed, rows)?;
            observe(
                if attention {
                    "attention_input"
                } else {
                    "mlp_input"
                },
                self.hidden,
                Observed::Half(&w.collapsed),
            )?;
            normalize(
                gpu,
                &w.collapsed,
                &site.norm,
                None,
                &mut w.normalized,
                rows,
                self.eps,
            )?;
            observe(
                if attention {
                    "attention_norm"
                } else {
                    "mlp_norm"
                },
                self.hidden,
                Observed::Half(&w.normalized),
            )?;
            if attention {
                match (&self.attention, &mut w.attention, &mut *state, plan) {
                    (
                        AttentionBlock::Recurrent(attn),
                        AttentionScratch::Recurrent(scratch),
                        LayerState::Recurrent(state),
                        Plan::Recurrent(segments),
                    ) => attn.forward_observed(
                        gpu,
                        scratch,
                        state,
                        &w.normalized,
                        &mut w.branch,
                        segments,
                        &mut observe,
                    )?,
                    (
                        AttentionBlock::Sparse(attn),
                        AttentionScratch::Sparse(scratch),
                        LayerState::Sparse(state),
                        Plan::Sparse(batch),
                    ) => attn.forward_observed(
                        gpu,
                        scratch,
                        state,
                        &w.normalized,
                        &mut w.branch,
                        batch,
                        &mut observe,
                    )?,
                    _ => anyhow::bail!("GLM5 layer attention, plan and state must match"),
                }
            } else {
                match (&self.mlp, &mut w.mlp) {
                    (FeedForwardBlock::Dense(mlp), MlpScratch::Dense(scratch)) => {
                        mlp.forward(gpu, scratch, &w.normalized, &mut w.branch, rows)?
                    }
                    (FeedForwardBlock::Routed(mlp), MlpScratch::Routed(scratch)) => {
                        mlp.forward(gpu, scratch, &w.normalized, &mut w.branch, rows)?
                    }
                    _ => anyhow::bail!("GLM5 layer and feed-forward workspace must match"),
                }
            }
            observe(
                if attention { "attention" } else { "mlp" },
                self.hidden,
                Observed::Float(&w.branch),
            )?;
            site.mixer
                .apply(gpu, &mut w.mixer, streams, &w.branch, rows)?;
            observe(
                if attention {
                    "attention_residual"
                } else {
                    "output"
                },
                self.hidden * self.streams,
                Observed::Float(streams),
            )?;
        }
        Ok(())
    }

    /// The GLM5 output head consumes the arithmetic mean of the FP32 streams.
    pub fn collapse(
        &self,
        gpu: &Gpu,
        streams: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
    ) -> Result<()> {
        self.ffn.mixer.collapse(gpu, streams, out, rows)
    }
}
