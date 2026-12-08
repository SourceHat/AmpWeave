//! Stateful KDA attention, from input projections through the output projection.
use super::{
    super::{
        Gpu,
        qwen_gdn::{self, Kda, KdaInputs, Scratch, Shape, State},
    },
    layer::Observed,
    linear::{Matrix, Projections, floats},
};
use ampweave_core::glm5::{Attention, Checkpoint, TEXT};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;
use std::ops::Range;

pub struct Block {
    qkv: Matrix,
    beta: Matrix,
    forget_in: Matrix,
    forget_out: Matrix,
    gate_in: Matrix,
    gate_out: Matrix,
    projection: Matrix,
    weights: qwen_gdn::Weights,
    shape: Shape,
    hidden: usize,
}

pub struct Workspace {
    projection: Projections,
    recurrent: Scratch,
    qkv: CudaSlice<u16>,
    low_rank: CudaSlice<u16>,
    attended: CudaSlice<u16>,
    beta: CudaSlice<f32>,
    forget: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    rows: usize,
}

/// Rows belonging to exactly one recurrent stream in the packed forward batch.
#[derive(Clone, Debug)]
pub struct Sequence {
    pub rows: Range<usize>,
    pub slot: usize,
    pub reset: bool,
    /// When verifying a draft, save every prefix state except the final one here.
    pub checkpoints: Option<usize>,
}

impl Block {
    pub fn load(gpu: &Gpu, pack: &Checkpoint, layer: usize) -> Result<Self> {
        let cfg = &pack.text;
        ensure!(
            cfg.layer_types.get(layer) == Some(&Attention::LinearAttention),
            "GLM5 layer is not recurrent"
        );
        let a = &pack.weights;
        let key = |suffix: &str| format!("{TEXT}{layer}.self_attn.{suffix}");
        let settings = &cfg.linear_attn_config;
        let h = settings.num_heads;
        let d = settings.head_dim;
        let taps = settings.short_conv_kernel_size;
        let n = h * d;
        let k = cfg.hidden_size;
        let shape = Shape {
            key_heads: h,
            value_heads: h,
            key_dim: d,
            value_dim: d,
            conv_taps: taps,
        };
        let names = ["q_proj", "k_proj", "v_proj"];
        let has_fused = a.tensors.contains_key(&key("qkv_proj.trellis"))
            || a.tensors.contains_key(&key("qkv_proj.weight"));
        let has_split = names
            .iter()
            .any(|s| a.tensors.contains_key(&key(&format!("{s}.weight"))));
        ensure!(
            has_fused != has_split,
            "ambiguous or missing GLM5 QKV projection"
        );
        let matrix = |suffix, input, output| Matrix::load(gpu, a, &key(suffix), input, output);
        let qkv = if has_fused {
            matrix("qkv_proj", k, 3 * n)?
        } else {
            Matrix::split_dense(gpu, a, &names.map(key), k, n)?
        };
        let conv = if a.tensors.contains_key(&key("conv1d.weight")) {
            floats(a, &key("conv1d.weight"), &[3 * n, 1, taps])?
        } else {
            let mut all = Vec::new();
            for x in ["q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"] {
                all.extend(floats(a, &key(x), &[n, 1, taps])?);
            }
            all
        };
        ensure!(
            [
                "conv1d.bias",
                "q_conv1d.bias",
                "k_conv1d.bias",
                "v_conv1d.bias"
            ]
            .iter()
            .all(|s| !a.tensors.contains_key(&key(*s))),
            "unsupported GLM5 convolution bias"
        );
        let weights = qwen_gdn::Weights::upload_kda(
            gpu,
            shape,
            &conv,
            &floats(a, &key("A_log"), &[h])?,
            &floats(a, &key("dt_bias"), &[n])?,
            &floats(a, &key("o_norm.weight"), &[d])?,
            cfg.rms_norm_eps,
            Kda {
                lower_bound: settings.gate_lower_bound,
                beta_scale: 1.,
            },
        )?;
        Ok(Self {
            qkv,
            weights,
            shape,
            hidden: k,
            beta: matrix("b_proj", k, h)?,
            forget_in: matrix("f_a_proj", k, d)?,
            forget_out: matrix("f_b_proj", d, n)?,
            gate_in: matrix("g_a_proj", k, d)?,
            gate_out: matrix("g_b_proj", d, n)?,
            projection: matrix("o_proj", n, k)?,
        })
    }

    pub fn state(&self, gpu: &Gpu, slots: usize) -> Result<State> {
        State::new(gpu, self.shape, slots)
    }

    fn matrices(&self) -> [&Matrix; 7] {
        [
            &self.qkv,
            &self.beta,
            &self.forget_in,
            &self.forget_out,
            &self.gate_in,
            &self.gate_out,
            &self.projection,
        ]
    }

    pub(super) fn projection_need(&self, rows: usize, direct: bool) -> (usize, usize) {
        Projections::need(&self.matrices(), rows, direct)
    }

    pub fn workspace(&self, gpu: &Gpu, rows: usize, packed_decode: bool) -> Result<Workspace> {
        let h = self.shape.key_heads;
        let d = self.shape.key_dim;
        let n = h * d;
        let recurrent = Scratch::new(gpu, self.shape, rows)?;
        Ok(Workspace {
            projection: Projections::new(gpu, &self.matrices(), rows, packed_decode)?,
            recurrent,
            qkv: gpu.zeros(rows * 3 * n)?,
            low_rank: gpu.zeros(rows * d)?,
            attended: gpu.zeros(rows * n)?,
            beta: gpu.zeros(rows * h)?,
            forget: gpu.zeros(rows * n)?,
            gate: gpu.zeros(rows * n)?,
            rows,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        gpu: &Gpu,
        w: &mut Workspace,
        state: &mut State,
        x: &CudaSlice<u16>,
        y: &mut CudaSlice<f32>,
        plan: &[Sequence],
    ) -> Result<()> {
        self.forward_observed(gpu, w, state, x, y, plan, |_, _, _| Ok(()))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_observed(
        &self,
        gpu: &Gpu,
        w: &mut Workspace,
        state: &mut State,
        x: &CudaSlice<u16>,
        y: &mut CudaSlice<f32>,
        plan: &[Sequence],
        mut observe: impl FnMut(&'static str, usize, Observed<'_>) -> Result<()>,
    ) -> Result<()> {
        let rows = validate_plan(plan, state, w.rows)?;
        ensure!(
            rows <= x.len().min(y.len()) / self.hidden,
            "short GLM5 block buffers"
        );
        let p = &mut w.projection;
        let h = self.shape.key_heads;
        let d = self.shape.key_dim;
        let n = h * d;
        self.qkv.half(gpu, p, x, &mut w.qkv, rows)?;
        observe("kda_qkv", 3 * n, Observed::Half(&w.qkv))?;
        self.beta.float(gpu, p, x, &mut w.beta, rows)?;
        observe("kda_beta", h, Observed::Float(&w.beta))?;
        self.forget_in.half(gpu, p, x, &mut w.low_rank, rows)?;
        observe("kda_forget_in", d, Observed::Half(&w.low_rank))?;
        self.forget_out
            .float(gpu, p, &w.low_rank, &mut w.forget, rows)?;
        observe("kda_forget", n, Observed::Float(&w.forget))?;
        self.gate_in.half(gpu, p, x, &mut w.low_rank, rows)?;
        observe("kda_gate_in", d, Observed::Half(&w.low_rank))?;
        self.gate_out
            .float(gpu, p, &w.low_rank, &mut w.gate, rows)?;
        observe("kda_gate", n, Observed::Float(&w.gate))?;
        for seq in plan {
            if seq.reset {
                state.reset(gpu, seq.slot)?;
            }
            w.recurrent.forward_kda(
                gpu,
                &self.weights,
                state,
                seq.slot,
                seq.rows.clone(),
                KdaInputs {
                    qkv: &w.qkv,
                    output_gate: &w.gate,
                    forget: &mut w.forget,
                    beta: &w.beta,
                },
                &mut w.attended,
                seq.checkpoints,
            )?;
        }
        observe("kda_readout", n, Observed::Half(&w.attended))?;
        self.projection.float(gpu, p, &w.attended, y, rows)
    }
}

fn validate_plan(plan: &[Sequence], state: &State, max_rows: usize) -> Result<usize> {
    let mut used = [false; 128];
    let mut rows = 0;
    for seq in plan {
        ensure!(
            seq.rows.start == rows && !seq.rows.is_empty() && seq.rows.end <= max_rows,
            "GLM5 sequence rows must partition the batch"
        );
        ensure!(
            seq.slot < state.capacity() && !used[seq.slot],
            "GLM5 sequence aliases a recurrent slot"
        );
        used[seq.slot] = true;
        if let Some(first) = seq.checkpoints {
            let n = seq.rows.len();
            ensure!((2..=4).contains(&n), "invalid GLM5 draft history length");
            let last = first
                .checked_add(n - 1)
                .filter(|&e| e <= state.capacity())
                .ok_or_else(|| anyhow::anyhow!("GLM5 draft history exceeds recurrent state"))?;
            for taken in &mut used[first..last] {
                ensure!(!*taken, "GLM5 draft history aliases a live or saved slot");
                *taken = true;
            }
        }
        rows = seq.rows.end;
    }
    ensure!(rows > 0, "empty GLM5 recurrent batch");
    Ok(rows)
}
