//! The BF16 projections and router around HY4's packed latent experts.
use super::{DenseMlp, DenseWorkspace};
use crate::native::{
    Gpu,
    glm5::{linear::floats, moe::ampweave_sigmoid_expert_route},
    status,
};
use ampweave_core::{
    hy4::{Mlp, Text},
    model::{Dtype, WeightArchive},
};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;

type Half = CudaSlice<u16>;

pub struct LatentMlp {
    hidden: usize,
    latent: usize,
    intermediate: usize,
    experts: usize,
    top: usize,
    scale: f32,
    eps: f32,
    router: Half,
    bias: CudaSlice<f32>,
    enter: Half,
    exit: Half,
    shared: DenseMlp,
    norm: Half,
}

pub struct LatentWorkspace {
    capacity: usize,
    widths: [usize; 5],
    logits: CudaSlice<f32>,
    indices: CudaSlice<i32>,
    scores: CudaSlice<f32>,
    hidden: Half,
    combined: Half,
    routed: Half,
    shared: DenseWorkspace,
    output: Half,
}

pub struct RoutedTokens<'a> {
    pub rows: usize,
    pub top: usize,
    pub input: &'a Half,
    pub indices: &'a CudaSlice<i32>,
    pub scores: &'a CudaSlice<f32>,
}

impl LatentMlp {
    pub fn load(g: &Gpu, weights: &WeightArchive, text: &Text, layer: usize) -> Result<Self> {
        ensure!(
            text.mlp_layer_types.get(layer) == Some(&Mlp::Sparse),
            "HY4 latent experts require a sparse layer"
        );
        let (h, l, m, e, top) = (
            text.hidden_size,
            text.routed_expert_hidden_size,
            text.moe_intermediate_size,
            text.n_routed_experts,
            text.num_experts_per_tok,
        );
        ensure!(
            [h, l, m].into_iter().all(|n| (1..=32768).contains(&n))
                && (1..=512).contains(&e)
                && (1..=e.min(16)).contains(&top)
                && text.routed_scaling_factor.is_finite()
                && text.routed_scaling_factor > 0.
                && text.rms_norm_eps.is_finite()
                && text.rms_norm_eps > 0.,
            "invalid HY4 latent expert geometry"
        );
        let prefix = format!("model.layers.{layer}.mlp");
        let bf16 = |name, shape: &[usize]| {
            let key = format!("{prefix}.{name}.weight");
            weights.require(&key, Dtype::Bf16, shape)?;
            g.upload(&weights.read_u16(&key)?)
        };
        let bias = format!("{prefix}.gate.e_score_correction_bias");
        weights.require(&bias, Dtype::F32, &[e])?;
        let values = floats(weights, &bias, &[e])?;
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "invalid HY4 expert bias"
        );
        Ok(Self {
            hidden: h,
            latent: l,
            intermediate: m,
            experts: e,
            top,
            scale: text.routed_scaling_factor,
            eps: text.rms_norm_eps,
            router: bf16("gate", &[e, h])?,
            bias: g.upload(&values)?,
            enter: bf16("routed_expert_down_proj", &[l, h])?,
            exit: bf16("routed_expert_up_proj", &[h, l])?,
            shared: DenseMlp::load_weights(
                g,
                weights,
                &format!("{prefix}.shared_experts"),
                h,
                m,
                None,
            )?,
            norm: bf16("combine_output_norm", &[h])?,
        })
    }

    fn widths(&self) -> [usize; 5] {
        [
            self.hidden,
            self.latent,
            self.intermediate,
            self.experts,
            self.top,
        ]
    }

    pub fn workspace(&self, g: &Gpu, capacity: usize) -> Result<LatentWorkspace> {
        ensure!((1..=4096).contains(&capacity), "invalid HY4 FFN workspace");
        let widths @ [h, l, _, e, top] = self.widths();
        Ok(LatentWorkspace {
            capacity,
            widths,
            logits: unsafe { g.overwritten(capacity * e)? },
            indices: unsafe { g.overwritten(capacity * top)? },
            scores: unsafe { g.overwritten(capacity * top)? },
            hidden: unsafe { g.overwritten(capacity * l)? },
            combined: g.zeros(capacity * l)?,
            routed: unsafe { g.overwritten(capacity * h)? },
            shared: self.shared.workspace(g, capacity)?,
            output: unsafe { g.overwritten(capacity * h)? },
        })
    }

    /// The expert worker accumulates the selected latent rows in BF16.
    /// Router, shared expert and output norm retain the full hidden width.
    pub fn forward<'a>(
        &self,
        g: &Gpu,
        w: &'a mut LatentWorkspace,
        input: &Half,
        rows: usize,
        experts: impl FnOnce(RoutedTokens<'_>, &mut Half) -> Result<()>,
    ) -> Result<&'a Half> {
        self.forward_lanes(g, w, input, rows, &[], experts)
    }

    pub(super) fn forward_lanes<'a>(
        &self,
        g: &Gpu,
        w: &'a mut LatentWorkspace,
        input: &Half,
        rows: usize,
        lanes: &[usize],
        experts: impl FnOnce(RoutedTokens<'_>, &mut Half) -> Result<()>,
    ) -> Result<&'a Half> {
        let [h, l, _, e, top] = self.widths();
        ensure!(
            w.widths == self.widths()
                && (1..=w.capacity).contains(&rows)
                && rows <= input.len() / h,
            "HY4 FFN batch exceeds workspace"
        );
        g.gemm_bf16_lanes(input, &self.router, &mut w.logits, (rows, h, e), lanes)?;
        status(
            unsafe {
                ampweave_sigmoid_expert_route(
                    g.raw(),
                    g.read(&w.logits),
                    g.read(&self.bias),
                    g.write(&mut w.indices),
                    g.write(&mut w.scores),
                    rows as i32,
                    e as i32,
                    top as i32,
                    self.scale,
                )
            },
            "HY4 sigmoid expert routing",
        )?;
        g.gemm_bf16_lanes(input, &self.enter, &mut w.hidden, (rows, h, l), lanes)?;
        g.stream
            .memset_zeros(&mut w.combined.slice_mut(..rows * l))?;
        experts(
            RoutedTokens {
                rows,
                top,
                input: &w.hidden,
                indices: &w.indices,
                scores: &w.scores,
            },
            &mut w.combined,
        )?;
        g.gemm_bf16_lanes(&w.combined, &self.exit, &mut w.routed, (rows, l, h), lanes)?;
        let shared = self
            .shared
            .forward_lanes(g, &mut w.shared, input, rows, lanes)?;
        g.elementwise(&mut w.routed, shared, rows * h, false, false)?;
        g.norm(&w.routed, &self.norm, &mut w.output, rows, self.eps, false)?;
        Ok(&w.output)
    }
}
