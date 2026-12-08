//! Run the original BF16 DFly2 experts with device-resident route tables.
use super::Bf;
use crate::native::{
    Const, Gpu, Ptr,
    glm5::{linear::floats, moe::ampweave_sigmoid_expert_route},
    inkling::loader::Stager,
    status,
};
use ampweave_core::{hy4::Draft, model::Dtype};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;

#[repr(C)]
struct Experts {
    input: Const,
    gate_up: Const,
    down: Const,
    ids: Const,
    weights: Const,
    gate_values: Ptr,
    activated: Ptr,
    routed: Ptr,
    output: Ptr,
    matrices: Ptr,
    inputs: Ptr,
    outputs: Ptr,
    rows: i32,
    latent: i32,
    middle: i32,
    experts: i32,
    routes: i32,
    clamp: f32,
}

unsafe extern "C" {
    fn ampweave_hy4_draft_float(stream: Ptr, src: Const, out: Ptr, n: usize) -> i32;
    fn ampweave_hy4_draft_experts(stream: Ptr, blas: Ptr, call: *const Experts) -> i32;
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Shape {
    hidden: usize,
    latent: usize,
    middle: usize,
    experts: usize,
    routes: usize,
}

pub struct BlockMlp {
    shape: Shape,
    block: usize,
    eps: f32,
    scale: f32,
    clamp: f32,
    norms: [Bf; 2],
    router: CudaSlice<f32>,
    bias: CudaSlice<f32>,
    reduce: Bf,
    expand: Bf,
    gate_up: Bf,
    down: Bf,
    shared: super::super::DenseMlp,
}

pub struct MlpWorkspace {
    shape: Shape,
    rows: usize,
    middle: Bf,
    routed: Bf,
    merged: Bf,
    selected: CudaSlice<i32>,
    scores: CudaSlice<f32>,
    router_input: CudaSlice<f32>,
    router_logits: CudaSlice<f32>,
    pointers: [CudaSlice<usize>; 3],
    gate_up: Bf,
    activation: Bf,
    x: Bf,
    out: Bf,
    shared: super::super::DenseWorkspace,
}

impl BlockMlp {
    pub fn load(g: &Gpu, draft: &Draft, layer: usize) -> Result<Self> {
        let c = &draft.config;
        ensure!(layer < c.num_hidden_layers, "invalid HY4 draft MLP layer");
        let shape = Shape {
            hidden: c.hidden_size,
            latent: c.routed_expert_hidden_size,
            middle: c.moe_intermediate_size,
            experts: c.num_experts,
            routes: c.num_experts_per_tok,
        };
        let Shape {
            hidden: h,
            latent: l,
            middle: m,
            experts: e,
            ..
        } = shape;
        let a = &draft.weights;
        let root = format!("model.layers.{layer}");
        let mlp = format!("{root}.mlp");
        let mut stager = Stager::new(g)?;
        let mut bf = |key: &str, shape: &[usize]| {
            a.require(key, Dtype::Bf16, shape)?;
            stager.upload(
                &mut a.open_tensor(key)?,
                a.tensor(key)?.byte_len().try_into()?,
                |_| Ok(()),
            )
        };
        let f32 = |key: &str, shape: &[usize]| -> Result<_> {
            a.require(key, Dtype::F32, shape)?;
            let values = floats(a, key, shape)?;
            ensure!(
                values.iter().all(|x| x.is_finite()),
                "invalid HY4 draft FP32 weight"
            );
            g.upload(&values)
        };
        Ok(Self {
            shape,
            block: c.block_size,
            scale: c.router_scaling_factor,
            clamp: c.swiglu_limit,
            eps: c.rms_norm_eps,
            norms: [
                bf(&format!("{root}.post_attention_layernorm.weight"), &[h])?,
                bf(&format!("{mlp}.combine_output_norm.weight"), &[h])?,
            ],
            router: f32(&format!("{mlp}.gate.weight"), &[e, h])?,
            bias: f32(&format!("{mlp}.expert_bias"), &[e])?,
            reduce: bf(&format!("{mlp}.routed_expert_down_proj.weight"), &[l, h])?,
            expand: bf(&format!("{mlp}.routed_expert_up_proj.weight"), &[h, l])?,
            gate_up: bf(&format!("{mlp}.experts.gate_up_proj"), &[e, 2 * m, l])?,
            down: bf(&format!("{mlp}.experts.down_proj"), &[e, l, m])?,
            shared: super::super::DenseMlp::load_weights(
                g,
                a,
                &format!("{mlp}.shared_experts"),
                h,
                m,
                None,
            )?,
        })
    }

    pub fn workspace(&self, g: &Gpu, requests: usize) -> Result<MlpWorkspace> {
        ensure!(
            (1..=64).contains(&requests),
            "invalid HY4 draft expert concurrency"
        );
        let rows = requests * self.block;
        let Shape {
            hidden: h,
            latent: l,
            middle: m,
            experts: e,
            routes: top,
        } = self.shape;
        let pairs = rows * top;
        Ok(unsafe {
            MlpWorkspace {
                shape: self.shape,
                rows,
                middle: g.overwritten(rows * l)?,
                routed: g.overwritten(pairs * l)?,
                merged: g.overwritten(rows * l)?,
                selected: g.overwritten(pairs)?,
                scores: g.overwritten(pairs)?,
                router_input: g.overwritten(rows * h)?,
                router_logits: g.overwritten(rows * e)?,
                pointers: [
                    g.overwritten(pairs)?,
                    g.overwritten(pairs)?,
                    g.overwritten(pairs)?,
                ],
                gate_up: g.overwritten(pairs * 2 * m)?,
                activation: g.overwritten(pairs * m)?,
                x: g.overwritten(rows * h)?,
                out: g.overwritten(rows * h)?,
                shared: self.shared.workspace(g, rows)?,
            }
        })
    }

    pub fn forward(
        &self,
        g: &Gpu,
        w: &mut MlpWorkspace,
        hiddens: &mut Bf,
        rows: usize,
    ) -> Result<()> {
        let Shape {
            hidden: h,
            latent: l,
            middle: m,
            experts: e,
            routes: top,
        } = self.shape;
        ensure!(
            w.shape == self.shape && (1..=w.rows).contains(&rows) && rows <= hiddens.len() / h,
            "invalid HY4 draft expert batch"
        );
        g.norm(hiddens, &self.norms[0], &mut w.x, rows, self.eps, false)?;
        status(
            unsafe {
                ampweave_hy4_draft_float(
                    g.raw(),
                    g.read(&w.x),
                    g.write(&mut w.router_input),
                    rows * h,
                )
            },
            "HY4 draft router input",
        )?;
        g.gemm_f32(
            &w.router_input,
            &self.router,
            &mut w.router_logits,
            (rows, h, e),
            true,
        )?;
        status(
            unsafe {
                ampweave_sigmoid_expert_route(
                    g.raw(),
                    g.read(&w.router_logits),
                    g.read(&self.bias),
                    g.write(&mut w.selected),
                    g.write(&mut w.scores),
                    rows as i32,
                    e as i32,
                    top as i32,
                    self.scale,
                )
            },
            "HY4 draft sigmoid routing",
        )?;
        g.gemm(&w.x, &self.reduce, &mut w.middle, (rows, h, l), false, true)?;
        let [a, b, c] = &mut w.pointers;
        let call = Experts {
            input: g.read(&w.middle),
            gate_up: g.read(&self.gate_up),
            down: g.read(&self.down),
            ids: g.read(&w.selected),
            weights: g.read(&w.scores),
            gate_values: g.write(&mut w.gate_up),
            activated: g.write(&mut w.activation),
            routed: g.write(&mut w.routed),
            output: g.write(&mut w.merged),
            matrices: g.write(a),
            inputs: g.write(b),
            outputs: g.write(c),
            rows: rows as i32,
            latent: l as i32,
            middle: m as i32,
            experts: e as i32,
            routes: top as i32,
            clamp: self.clamp,
        };
        status(
            unsafe { ampweave_hy4_draft_experts(g.raw(), g.blas, &call) },
            "HY4 draft BF16 experts",
        )?;
        g.gemm(
            &w.merged,
            &self.expand,
            &mut w.out,
            (rows, l, h),
            false,
            true,
        )?;
        let shared = self.shared.forward(g, &mut w.shared, &w.x, rows)?;
        g.elementwise(&mut w.out, shared, rows * h, false, false)?;
        g.norm(&w.out, &self.norms[1], &mut w.x, rows, self.eps, false)?;
        g.elementwise(hiddens, &w.x, rows * h, false, false)
    }
}
