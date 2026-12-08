//! B6 correction combines independent target and private-block attention reads.
use super::{
    AttentionWorkspace, Bf, Call, DraftRecall, Geometry, KEY, LATENT, Q8Cache, ROTARY, Shape,
    ampweave_hy4_draft_keys, ampweave_hy4_draft_selection, rotary_table,
};
use crate::native::{Const, Gpu, Ptr, glm5::linear::floats, inkling::loader::Stager, status};
use ampweave_core::{hy4::Draft, model::Dtype};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;

const SLOTS: usize = 16;

#[repr(C)]
struct Correction {
    slots: Const,
    gate: Const,
    sink: Const,
    relative: Const,
    bias: Const,
    weighted: Ptr,
    keys: i32,
    step: i32,
}

unsafe extern "C" {
    fn ampweave_hy4_correct_attention(
        stream: Ptr,
        blas: Ptr,
        call: *const Call,
        shape: *const Geometry,
        c: *const Correction,
    ) -> i32;
}

pub struct Corrector {
    shape: Shape,
    middle: usize,
    context: usize,
    max_keys: usize,
    block: usize,
    eps: f32,
    hidden_norm: Bf,
    embed_norm: Bf,
    gate: Bf,
    up: Bf,
    down: Bf,
    q: Bf,
    q_norm: Bf,
    q_b: Bf,
    k: Bf,
    k_norm: Bf,
    kv_b: Bf,
    out: Bf,
    block_gate: Bf,
    sinks: [CudaSlice<f32>; 2],
    relative: CudaSlice<f32>,
    bias: CudaSlice<f32>,
    rotary: CudaSlice<u32>,
}

pub struct CorrectionWorkspace {
    attention: AttentionWorkspace,
    private: Bf,
    private_row: Bf,
    cached: CudaSlice<i32>,
    block_slots: CudaSlice<i32>,
    weighted: CudaSlice<f32>,
    block_gate: Bf,
    hidden_norm: Bf,
    embed_norm: Bf,
    features: Bf,
    gate: Bf,
    up: Bf,
    delta: Bf,
    lanes: usize,
    step: usize,
}

impl Corrector {
    pub fn load(g: &Gpu, draft: &Draft) -> Result<Self> {
        let c = &draft.config;
        let s = Shape {
            hidden: c.hidden_size,
            q_rank: c.q_lora_rank,
            heads: c.num_attention_heads,
            nope: c.qk_nope_head_dim,
            value: c.v_head_dim,
        };
        let Shape {
            hidden: h,
            q_rank: q,
            heads: n,
            nope,
            value,
        } = s;
        let mid = c.hidden_correction_intermediate_size;
        let base = "model.hidden_correction.";
        let a = &draft.weights;
        let mut stager = Stager::new(g)?;
        let mut bf = |name: &str, shape: &[usize]| {
            let key = format!("{base}{name}");
            a.require(&key, Dtype::Bf16, shape)?;
            stager.upload(
                &mut a.open_tensor(&key)?,
                a.tensor(&key)?.byte_len().try_into()?,
                |_| Ok(()),
            )
        };
        let f32 = |name: &str, shape: &[usize]| -> Result<_> {
            let key = format!("{base}attention.{name}");
            a.require(&key, Dtype::F32, shape)?;
            let weights = floats(a, &key, shape)?;
            ensure!(
                weights.iter().all(|x| x.is_finite()),
                "invalid HY4 draft correction weights"
            );
            g.upload(&weights)
        };
        Ok(Self {
            shape: s,
            middle: mid,
            context: c.max_position_embeddings,
            max_keys: c.target_index_topk,
            block: c.block_size,
            eps: c.rms_norm_eps,
            hidden_norm: bf("hidden_norm.weight", &[h])?,
            embed_norm: bf("embed_norm.weight", &[h])?,
            gate: bf("gate_proj.weight", &[mid, 2 * h])?,
            up: bf("up_proj.weight", &[mid, 2 * h])?,
            down: bf("down_proj.weight", &[h, mid])?,
            q: bf("attention.q_in.weight", &[q, 2 * h])?,
            q_norm: bf("attention.q_a_layernorm.weight", &[q])?,
            q_b: bf("attention.q_b_proj.weight", &[n * (nope + ROTARY), q])?,
            k: bf("attention.kv_in.weight", &[KEY, 2 * h])?,
            k_norm: bf("attention.kv_a_layernorm.weight", &[LATENT])?,
            kv_b: bf("attention.kv_b_proj.weight", &[n * (nope + value), LATENT])?,
            out: bf("attention.o_proj.weight", &[h, n * value])?,
            block_gate: bf("attention.block_gate.weight", &[n, 2 * h])?,
            sinks: [f32("learnable_sink_param", &[n])?, f32("block_sink", &[n])?],
            relative: f32("block_rel_bias", &[n, SLOTS])?,
            bias: f32("block_gate_bias", &[n, SLOTS])?,
            rotary: g.upload(&rotary_table(
                c.rope_parameters.rope_theta as f32,
                c.rope_parameters.mrope_section,
            ))?,
        })
    }

    pub fn workspace(&self, g: &Gpu, capacity: usize) -> Result<CorrectionWorkspace> {
        let s = self.shape;
        let attention = AttentionWorkspace::new(g, s, capacity, self.max_keys)?;
        let tile = attention.tile;
        let keys = attention.keys;
        Ok(unsafe {
            CorrectionWorkspace {
                attention,
                private: g.overwritten(capacity * self.block * KEY)?,
                private_row: g.overwritten(capacity * KEY)?,
                cached: g.overwritten(capacity * keys)?,
                block_slots: g.overwritten(capacity * SLOTS)?,
                weighted: g.overwritten(tile * s.heads * LATENT)?,
                block_gate: g.overwritten(capacity * s.heads)?,
                hidden_norm: g.overwritten(capacity * s.hidden)?,
                embed_norm: g.overwritten(capacity * s.hidden)?,
                features: g.overwritten(capacity * 2 * s.hidden)?,
                gate: g.overwritten(capacity * self.middle)?,
                up: g.overwritten(capacity * self.middle)?,
                delta: g.overwritten(capacity * s.hidden)?,
                lanes: 0,
                step: 0,
            }
        })
    }

    pub fn begin(&self, w: &mut CorrectionWorkspace, lanes: usize) -> Result<()> {
        ensure!(
            (1..=w.attention.rows).contains(&lanes),
            "invalid HY4 correction lanes"
        );
        w.lanes = lanes;
        w.step = 0;
        Ok(())
    }

    /// Slot zero supplies the first private key. Later calls update the draft
    /// hidden row using that lane's committed cache and earlier private keys.
    pub fn step(
        &self,
        g: &Gpu,
        w: &mut CorrectionWorkspace,
        hidden: &mut Bf,
        previous: &Bf,
        cache: &Q8Cache,
        context: &[(&DraftRecall, [u32; 3])],
    ) -> Result<()> {
        let n = w.lanes;
        let step = w.step;
        let s = self.shape;
        let h = s.hidden;
        ensure!(
            (1..=w.attention.rows).contains(&n)
                && n == context.len()
                && w.attention.s == s
                && step < self.block
                && self.block <= SLOTS
                && n <= hidden.len().min(previous.len()) / h
                && cache.data.context().cu_ctx() == g.ctx.cu_ctx()
                && context.iter().all(|(r, p)| {
                    r.capacity == cache.slots
                        && (1..=self.max_keys).contains(&r.slots.len())
                        && r.slots.context().cu_ctx() == g.ctx.cu_ctx()
                        && p.iter().all(|&pos| (pos as usize) < self.context)
                }),
            "invalid HY4 correction step"
        );
        g.norm(
            hidden,
            &self.hidden_norm,
            &mut w.hidden_norm,
            n,
            self.eps,
            false,
        )?;
        g.norm(
            previous,
            &self.embed_norm,
            &mut w.embed_norm,
            n,
            self.eps,
            false,
        )?;
        g.join_f16(&w.hidden_norm, &w.embed_norm, &mut w.features, n, h)?;
        let a = &mut w.attention;
        g.gemm(
            &w.features,
            &self.k,
            &mut a.kv,
            (n, 2 * h, KEY),
            false,
            true,
        )?;
        let positions = g.upload(
            &context
                .iter()
                .flat_map(|(_, p)| p.iter().copied())
                .collect::<Vec<_>>(),
        )?;
        status(
            unsafe {
                ampweave_hy4_draft_keys(
                    g.raw(),
                    g.read(&a.kv),
                    g.read(&self.k_norm),
                    g.read(&positions),
                    g.read(&self.rotary),
                    g.write(&mut a.phase),
                    g.write(&mut w.private_row),
                    n as i32,
                    self.eps,
                )
            },
            "HY4 private correction keys",
        )?;
        let width = n * KEY;
        g.stream.memcpy_dtod(
            &w.private_row.slice(..width),
            &mut w.private.slice_mut(step * width..(step + 1) * width),
        )?;
        w.step += 1;
        if step == 0 {
            return Ok(());
        }
        g.gemm(
            &w.features,
            &self.q,
            &mut a.q_a,
            (n, 2 * h, s.q_rank),
            false,
            true,
        )?;
        g.norm(&a.q_a, &self.q_norm, &mut a.q_resid, n, self.eps, false)?;
        g.gemm(
            &a.q_resid,
            &self.q_b,
            &mut a.q,
            (n, s.q_rank, s.heads * (s.nope + ROTARY)),
            false,
            true,
        )?;
        g.gemm(
            &w.features,
            &self.block_gate,
            &mut w.block_gate,
            (n, 2 * h, s.heads),
            false,
            true,
        )?;
        let keys = context
            .iter()
            .map(|(r, _)| r.slots.len())
            .max()
            .unwrap()
            .next_multiple_of(16);
        ensure!(keys <= a.keys, "HY4 correction recall exceeds scratch");
        for (i, (recall, _)) in context.iter().enumerate() {
            status(
                unsafe {
                    ampweave_hy4_draft_selection(
                        g.raw(),
                        g.read(&recall.slots),
                        recall.slots.len() as i32,
                        g.write(&mut w.cached),
                        keys as i32,
                        i as i32,
                        1,
                        0,
                    )
                },
                "HY4 correction committed recall",
            )?;
        }
        let block = (0..n)
            .flat_map(|i| {
                (0..SLOTS).map(move |j| {
                    if j <= step {
                        -2 - (i + j * n) as i32
                    } else {
                        -1
                    }
                })
            })
            .collect::<Vec<_>>();
        g.stream
            .memcpy_htod(&block, &mut w.block_slots.slice_mut(..block.len()))?;
        let shape = a.geometry(n, keys);
        let call = a.call(
            g,
            cache,
            &w.cached,
            (&self.kv_b, &self.sinks[0]),
            Some(&w.private),
        );
        let correction = Correction {
            slots: g.read(&w.block_slots),
            gate: g.read(&w.block_gate),
            sink: g.read(&self.sinks[1]),
            relative: g.read(&self.relative),
            bias: g.read(&self.bias),
            weighted: g.write(&mut w.weighted),
            keys: SLOTS as i32,
            step: step as i32,
        };
        status(
            unsafe { ampweave_hy4_correct_attention(g.raw(), g.blas, &call, &shape, &correction) },
            "HY4 draft correction attention",
        )?;
        // Attention writes head-major rows while the output projection takes row-major values.
        let value = s.heads * s.value;
        super::copy_headwise(g, &a.headwise, &mut a.gate, n, s.heads, s.value)?;
        g.gemm(&a.gate, &self.out, &mut a.out, (n, value, h), false, true)?;
        g.gemm(
            &w.features,
            &self.gate,
            &mut w.gate,
            (n, 2 * h, self.middle),
            false,
            true,
        )?;
        g.gemm(
            &w.features,
            &self.up,
            &mut w.up,
            (n, 2 * h, self.middle),
            false,
            true,
        )?;
        g.elementwise(&mut w.gate, &w.up, n * self.middle, true, false)?;
        g.gemm(
            &w.gate,
            &self.down,
            &mut w.delta,
            (n, self.middle, h),
            false,
            true,
        )?;
        g.elementwise(&mut w.delta, &a.out, n * h, false, false)?;
        g.elementwise(hidden, &w.delta, n * h, false, false)
    }
}
