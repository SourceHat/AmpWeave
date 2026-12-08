use super::{
    Attention, Batch, BatchPlan, Decoder, Full, Gpu, Layer, Linear, Plane, Q8, Scratch, Sequence,
    TextPack, VisitState, loader::Weights,
};
use crate::native::inkling_ops::join_planes;
use ampweave_core::qwen_hybrid::MtpLayout;
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;
use std::ops::Range;

pub(super) struct Mtp {
    pub depth: usize,
    fc: Linear,
    layer: Layer,
    visit: VisitState,
    embed_norm: Plane,
    hidden_norm: Plane,
    norm: Plane,
    shifted: Plane,
    carry: Vec<Plane>,
    branch: Vec<Plane>,
    scores: CudaSlice<f32>,
    indices: CudaSlice<i32>,
    winners: CudaSlice<i32>,
}

impl Mtp {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        gpu: &Gpu,
        pack: &TextPack,
        layout: &MtpLayout,
        weights: &mut Weights<'_>,
        pool: usize,
        rows: usize,
        slots: usize,
        rings: usize,
        depth: usize,
    ) -> Result<Self> {
        let cfg = &pack.config;
        let h = cfg.hidden_size;
        let proj =
            |weights: &mut Weights<'_>, name| Linear::load(weights, &layout.projections, name);
        let selected = slots * (depth + 1);
        Ok(Self {
            depth,
            fc: proj(weights, "mtp.fc")?,
            layer: Layer {
                input: weights.half("mtp.layers.0.input_layernorm.weight", 1.0)?,
                post: weights.half("mtp.layers.0.post_attention_layernorm.weight", 1.0)?,
                attention: Attention::Full(Box::new(Full {
                    q: proj(weights, "mtp.layers.0.self_attn.q_proj")?,
                    k: proj(weights, "mtp.layers.0.self_attn.k_proj")?,
                    v: proj(weights, "mtp.layers.0.self_attn.v_proj")?,
                    o: proj(weights, "mtp.layers.0.self_attn.o_proj")?,
                    q_norm: weights.fp32("mtp.layers.0.self_attn.q_norm.weight")?,
                    k_norm: weights.fp32("mtp.layers.0.self_attn.k_norm.weight")?,
                })),
                gate: proj(weights, "mtp.layers.0.mlp.gate_proj")?,
                up: proj(weights, "mtp.layers.0.mlp.up_proj")?,
                down: proj(weights, "mtp.layers.0.mlp.down_proj")?,
                routing: None,
            },
            visit: VisitState::Full(Q8::with_head_dim(
                gpu,
                cfg.num_key_value_heads,
                cfg.head_dim,
                pool,
            )?),
            embed_norm: weights.half("mtp.pre_fc_norm_embedding.weight", 1.0)?,
            hidden_norm: weights.half("mtp.pre_fc_norm_hidden.weight", 1.0)?,
            norm: weights.half("mtp.norm.weight", 1.0)?,
            shifted: gpu.zeros(rows * h)?,
            carry: (0..slots + rings)
                .map(|_| gpu.zeros(h))
                .collect::<Result<_>>()?,
            branch: (0..slots).map(|_| gpu.zeros(h)).collect::<Result<_>>()?,
            scores: gpu.zeros(32 * selected)?,
            indices: gpu.zeros(32 * selected)?,
            winners: gpu.zeros(selected)?,
        })
    }

    pub fn copy_carry(&mut self, gpu: &Gpu, from: usize, to: usize) -> Result<()> {
        if from != to {
            let (low, high) = self.carry.split_at_mut(from.max(to));
            if from < to {
                gpu.copy(&low[from], &mut high[0])?;
            } else {
                gpu.copy(&high[0], &mut low[to])?;
            }
        }
        Ok(())
    }

    fn project_input(
        &mut self,
        dec: &Decoder<'_>,
        s: &mut Scratch,
        plan: &BatchPlan,
    ) -> Result<()> {
        let g = dec.gpu;
        let cfg = dec.cfg;
        let h = cfg.hidden_size;
        let n = plan.ids.len();
        dec.embedding.gather(g, &plan.ids, &mut s.normalized, h)?;
        g.norm(
            &s.normalized,
            &self.embed_norm,
            &mut s.hidden,
            n,
            cfg.rms_norm_eps,
            true,
        )?;
        g.norm(
            &self.shifted,
            &self.hidden_norm,
            &mut s.normalized,
            n,
            cfg.rms_norm_eps,
            true,
        )?;
        join_planes(g, &s.hidden, &s.normalized, &mut s.attention.q, n, h)?;
        self.fc.apply(g, &s.attention.q, &mut s.x, &mut s.linear, n)
    }

    fn cache_inputs(&mut self, d: &Decoder<'_>, s: &mut Scratch, plan: &BatchPlan) -> Result<()> {
        self.project_input(d, s, plan)?;
        let g = d.gpu;
        let cfg = d.cfg;
        let positions = g.upload(&plan.positions)?;
        let rows = positions.len();
        g.norm(
            &s.x,
            &self.layer.input,
            &mut s.normalized,
            rows,
            cfg.rms_norm_eps,
            true,
        )?;
        let (Attention::Full(layer), VisitState::Full(cache)) =
            (&self.layer.attention, &mut self.visit)
        else {
            anyhow::bail!("MTP needs full attention");
        };
        let b = &mut s.attention;
        layer
            .k
            .apply(g, &s.normalized, &mut b.k, &mut s.linear, rows)?;
        layer
            .v
            .apply(g, &s.normalized, &mut b.v, &mut s.linear, rows)?;
        b.prepare_cache(g, cfg, &layer.k_norm, &positions)?;
        for job in &plan.jobs {
            s.paged.append_paged(
                g,
                cache,
                &b.k_ready,
                &b.v_ready,
                job.rows.clone(),
                job.pos,
                &job.pages,
            )?;
        }
        Ok(())
    }

    fn run(&mut self, d: &Decoder<'_>, s: &mut Scratch, plan: &BatchPlan) -> Result<()> {
        self.project_input(d, s, plan)?;
        let positions = d.gpu.upload(&plan.positions)?;
        self.layer.forward(
            d.gpu,
            d.cfg,
            s,
            &positions,
            None,
            &plan.jobs,
            &mut self.visit,
        )
    }

    pub fn pick(
        &mut self,
        d: &Decoder<'_>,
        logits: &CudaSlice<f32>,
        n: usize,
    ) -> Result<Vec<Option<u32>>> {
        d.gpu.argmax(
            logits,
            &mut self.scores,
            &mut self.indices,
            &mut self.winners,
            (n, d.cfg.vocab_size),
        )
    }

    /// Populate the draft KV at committed positions using the real target state
    /// from the preceding token. The first row uses the zero carry at BOS.
    pub fn teach(
        &mut self,
        d: &Decoder<'_>,
        s: &mut Scratch,
        source: &BatchPlan,
        keep: Option<&[bool]>,
    ) -> Result<()> {
        if keep.is_some_and(|mask| mask.iter().all(|x| !x)) {
            return Ok(());
        }
        let g = d.gpu;
        let h = d.cfg.hidden_size;
        g.norm(
            &s.x,
            d.norm,
            &mut s.hidden,
            source.ids.len(),
            d.cfg.rms_norm_eps,
            true,
        )?;
        let mut plan = BatchPlan::default();
        for (i, job) in source.jobs.iter().enumerate() {
            if keep.is_some_and(|mask| !mask[i]) {
                continue;
            }
            let start = plan.ids.len();
            plan.ids.extend_from_slice(&source.ids[job.rows.clone()]);
            plan.positions
                .extend_from_slice(&source.positions[job.rows.clone()]);
            plan.jobs.push(Sequence {
                rows: start..plan.ids.len(),
                ..job.clone()
            });
            if job.pos == 0 {
                g.stream
                    .memset_zeros(&mut self.shifted.slice_mut(start * h..(start + 1) * h))?;
            } else {
                copy_rows(g, &self.carry[job.slot], 0..h, &mut self.shifted, start * h)?;
            }
            let last = job.rows.end - 1;
            if job.rows.start < last {
                copy_rows(
                    g,
                    &s.hidden,
                    job.rows.start * h..last * h,
                    &mut self.shifted,
                    (start + 1) * h,
                )?;
            }
            copy_rows(
                g,
                &s.hidden,
                last * h..(last + 1) * h,
                &mut self.carry[job.slot],
                0,
            )?;
        }
        self.cache_inputs(d, s, &plan)
    }

    pub fn propose(
        &mut self,
        d: &Decoder<'_>,
        s: &mut Scratch,
        batch: &Batch,
        ready: &BatchPlan,
        limits: &[usize],
    ) -> Result<Vec<Vec<u32>>> {
        let g = d.gpu;
        let h = d.cfg.hidden_size;
        ensure!(
            limits.len() == batch.items.len() && limits.iter().all(|&n| n <= self.depth),
            "invalid MTP proposal bounds"
        );
        let mut out = vec![Vec::new(); limits.len()];
        for step in 0..limits.iter().copied().max().unwrap_or(0) {
            let mut plan = BatchPlan::default();
            let mut mapping = Vec::new();
            for (i, &limit) in limits.iter().enumerate() {
                if step >= limit || out[i].len() != step {
                    continue;
                }
                let work = &batch.items[i];
                let job = &ready.jobs[i];
                ensure!(
                    !work.prefill && work.tokens.len() == 1,
                    "MTP needs one committed input token"
                );
                let row = plan.ids.len();
                let token = out[i].last().copied().unwrap_or(work.tokens[0]);
                plan.ids.push(token.try_into()?);
                plan.positions.push((job.pos + step).try_into()?);
                plan.jobs.push(Sequence {
                    rows: row..row + 1,
                    pos: job.pos + step,
                    ..job.clone()
                });
                mapping.push(i);
                let hidden = if step == 0 {
                    &self.carry[job.slot]
                } else {
                    &self.branch[job.slot]
                };
                copy_rows(g, hidden, 0..h, &mut self.shifted, row * h)?;
            }
            let n = plan.ids.len();
            if n == 0 {
                break;
            }
            self.run(d, s, &plan)?;
            g.norm(
                &s.x,
                &self.norm,
                &mut s.normalized,
                n,
                d.cfg.rms_norm_eps,
                true,
            )?;
            d.score_normalized(n, &s.normalized, &mut s.logits, &mut s.linear)?;
            #[cfg(test)]
            super::draft_fault_test::inject(
                g,
                &mut s.logits,
                d.cfg.vocab_size,
                super::draft_fault_test::Pick::Draft(step),
                |lane| mapping.iter().position(|&source| source == lane),
            )?;
            let winners = self.pick(d, &s.logits, n)?;
            for (row, (&index, next)) in mapping.iter().zip(winners).enumerate() {
                let Some(next) = next else { continue };
                out[index].push(next);
                let slot = ready.jobs[index].slot;
                copy_rows(
                    g,
                    &s.normalized,
                    row * h..(row + 1) * h,
                    &mut self.branch[slot],
                    0,
                )?;
            }
        }
        Ok(out)
    }
}

fn copy_rows(
    g: &Gpu,
    src: &Plane,
    slice: Range<usize>,
    dst: &mut Plane,
    start: usize,
) -> Result<()> {
    let count = slice.len();
    g.stream
        .memcpy_dtod(&src.slice(slice), &mut dst.slice_mut(start..start + count))?;
    Ok(())
}
