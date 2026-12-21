//! DeepSeek DSpark draws a block from sliding target context and a Markov head.
use super::layer::Branch;
use super::{
    CacheWrite, Gpu, Input, LatentPages, Layer, LayerWorkspace, Output, ResidualBatch,
    ResidualNorm, SparseKey,
    projection::{Cast, PackedWorkspace, cast},
};
use crate::native::{Const, Ptr, glm5::linear::Matrix, status};
use ampweave_core::{
    deepseek::{
        AttentionLayout, DraftLayout, DraftRequest, ExpertLayout, Fp8MlaPages, ResidualLayout,
        Rotary, WindowPlan, WindowSequence, WindowShape,
    },
    model::{Dtype, WeightArchive},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use half::{bf16, f16};
use std::{collections::BTreeSet, path::Path};

type Plane = CudaSlice<u16>;

unsafe extern "C" {
    fn ampweave_deepseek_draft_norm(
        stream: Ptr,
        x: Ptr,
        gamma: Const,
        scales: Const,
        rows: i32,
        width: i32,
        eps: f32,
    ) -> i32;

    fn ampweave_deepseek_rms_bf16(
        stream: Ptr,
        x: Ptr,
        gamma: Const,
        rows: i32,
        width: i32,
        eps: f32,
    ) -> i32;
}

pub(super) fn norm(g: &Gpu, x: &mut Plane, gamma: &Plane, rows: usize, eps: f32) -> Result<()> {
    ensure!(
        rows.checked_mul(gamma.len()) == Some(x.len()),
        "invalid DeepSeek normalization span"
    );
    status(
        unsafe {
            ampweave_deepseek_rms_bf16(
                g.raw(),
                g.write(x),
                g.read(gamma),
                rows.try_into()?,
                gamma.len().try_into()?,
                eps,
            )
        },
        "DeepSeek BF16 RMSNorm",
    )
}

pub(super) fn context_norm(
    g: &Gpu,
    x: &mut Plane,
    gamma: &Plane,
    scales: &CudaSlice<f32>,
    rows: usize,
    eps: f32,
) -> Result<()> {
    ensure!(
        rows <= scales.len() && rows.checked_mul(gamma.len()) == Some(x.len()),
        "invalid DSpark normalization span"
    );
    status(
        unsafe {
            ampweave_deepseek_draft_norm(
                g.raw(),
                g.write(x),
                g.read(gamma),
                g.read(scales),
                rows.try_into()?,
                gamma.len().try_into()?,
                eps,
            )
        },
        "DSpark projected context RMSNorm",
    )
}

pub struct Draft {
    layout: DraftLayout,
    layers: Vec<Layer>,
    rotary: Rotary,
    combine: Matrix,
    combine_norm: Plane,
    epsilon: f32,
    final_norm: ResidualNorm,
    transition_embed: Plane,
    transition_head: Plane,
}

pub struct Workspace {
    requests: usize,
    layer: LayerWorkspace,
    combine: PackedWorkspace,
    context_scales: CudaSlice<f32>,
    keys: Vec<LatentPages>,
    window: WindowShape,
    next: Vec<usize>,
    previous: Plane,
    step: Plane,
    bias: Plane,
    logits: CudaSlice<f32>,
    part: CudaSlice<f32>,
    indices: CudaSlice<i32>,
    winners: CudaSlice<i32>,
    last_rows: Vec<i32>,
}

/// A lease on the projected context. Reusing it only changes the anchor and
/// the temporary proposal rows; the context cannot mix with another batch.
pub struct PreparedContext<'a> {
    draft: &'a Draft,
    work: &'a mut Workspace,
    window: WindowPlan,
    writes: Vec<Option<CacheWrite>>,
    selection: Vec<Vec<SparseKey>>,
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub enum Sample {
    Context,
    Layer(usize),
    Normalized,
    AttentionInput(usize),
    AttentionOutput(usize),
    ExpertInput(usize),
}

impl Draft {
    pub(super) fn retain_output_groups(&mut self, gpu: &Gpu, room: &mut usize) -> Result<()> {
        for layer in &mut self.layers {
            layer.retain_output_groups(gpu, room)?;
        }
        Ok(())
    }

    pub(super) fn retain_bases(&mut self, gpu: &Gpu, room: &mut usize) -> Result<()> {
        for layer in &mut self.layers {
            layer.retain_bases(gpu, room)?;
        }
        self.combine.retain_basis(gpu, room)
    }

    pub fn load(g: &Gpu, path: &Path, a: &WeightArchive) -> Result<Self> {
        let attention = AttentionLayout::open(path)?;
        let d = DraftLayout::inspect_with_attention(path, a, &attention)?;
        let experts = ExpertLayout::open(path)?;
        let residual = ResidualLayout::open(path)?;
        let rotary = Rotary::open(path)?;
        Self::load_prepared(g, a, d, &attention, experts, residual, rotary)
    }

    pub(super) fn load_prepared(
        g: &Gpu,
        a: &WeightArchive,
        d: DraftLayout,
        attention: &AttentionLayout,
        experts: ExpertLayout,
        residual: ResidualLayout,
        rotary: Rotary,
    ) -> Result<Self> {
        let experts = d.expert_layout(experts);
        let staging = g.staging_scope();
        let mut layers = Vec::with_capacity(d.layers);
        for i in 0..d.layers {
            layers.push(
                Layer::load_draft(g, a, attention, experts, residual, &rotary, i)
                    .with_context(|| format!("load DSpark layer {i}"))?,
            );
        }
        let last = format!("mtp.{}", d.layers - 1);
        let [embed, bias] = d.markov_weights(a)?;
        let mut words = a.read_u16(&bias)?;
        if a.tensor(&bias)?.dtype == Dtype::F16 {
            // The incumbent loads the F16 file into its model's BF16 head.
            words
                .iter_mut()
                .for_each(|v| *v = bf16::from_f32(f16::from_bits(*v).to_f32()).to_bits());
        }
        let draft = Self {
            combine: Matrix::load(g, a, "mtp.0.main_proj", d.context_width(), d.hidden)?,
            combine_norm: g.upload(&a.read_u16("mtp.0.main_norm.weight")?)?,
            epsilon: residual.norm_epsilon(),
            final_norm: ResidualNorm::load_named(g, a, residual, &format!("{last}.norm.weight"))?,
            transition_embed: g.upload(&a.read_u16(&embed)?)?,
            transition_head: g.upload(&words)?,
            layers,
            rotary,
            layout: d,
        };
        staging.finish()?;
        Ok(draft)
    }

    pub fn layout(&self) -> &DraftLayout {
        &self.layout
    }

    pub fn workspace(&self, g: &Gpu, requests: usize) -> Result<Workspace> {
        self.workspace_with_slots(g, requests, requests)
    }

    pub fn workspace_with_slots(
        &self,
        g: &Gpu,
        requests: usize,
        slots: usize,
    ) -> Result<Workspace> {
        let d = &self.layout;
        ensure!(
            (1..=8).contains(&requests) && requests <= slots && d.window * requests <= 4096,
            "invalid DSpark batch capacity"
        );
        let queries = requests * d.depth;
        let context = requests * d.window;
        let page = 32;
        let window = WindowShape::new(d.window, slots, queries, d.context)?;
        let pages = Fp8MlaPages::new(window.rows().div_ceil(page), page)?;
        Ok(Workspace {
            requests,
            layer: LayerWorkspace::with_attention_rows(
                g,
                &self.layers,
                queries,
                context.max(queries),
            )?,
            combine: PackedWorkspace::new(
                g,
                &[&self.combine],
                context,
                d.context_width(),
                d.hidden,
            )?,
            context_scales: unsafe { g.overwritten(context)? },
            keys: (0..d.layers)
                .map(|_| LatentPages::new(g, pages, &self.rotary, false))
                .collect::<Result<Vec<_>>>()?,
            window,
            next: vec![0; slots],
            previous: unsafe { g.overwritten(requests * d.rank)? },
            step: unsafe { g.overwritten(requests * d.vocab)? },
            bias: unsafe { g.overwritten(requests * d.vocab)? },
            logits: unsafe { g.overwritten(requests * d.vocab)? },
            part: unsafe { g.overwritten(requests * 32)? },
            indices: unsafe { g.overwritten(requests * 32)? },
            winners: unsafe { g.overwritten(requests)? },
            last_rows: Vec::with_capacity(requests),
        })
    }

    /// Context rows are request-major, from the last min(position, window)
    /// target tokens preceding each anchor, with selected target layers
    /// concatenated in the checkpoint's order.
    pub fn propose(
        &self,
        g: &Gpu,
        w: &mut Workspace,
        input: &Input,
        output: &Output,
        requests: &[DraftRequest],
        history: Option<&Plane>,
    ) -> Result<Vec<Vec<u32>>> {
        self.propose_observed(
            g,
            w,
            input,
            output,
            requests,
            history,
            |_, _| Ok(()),
            |_, _| Ok(()),
        )
    }

    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn propose_observed(
        &self,
        g: &Gpu,
        w: &mut Workspace,
        input: &Input,
        output: &Output,
        requests: &[DraftRequest],
        history: Option<&Plane>,
        mut observe: impl FnMut(Sample, &Plane) -> Result<()>,
        observe_scores: impl FnMut(Option<usize>, &CudaSlice<f32>) -> Result<()>,
    ) -> Result<Vec<Vec<u32>>> {
        let positions = requests.iter().map(|r| r.position).collect::<Vec<_>>();
        let ids = requests.iter().map(|r| r.anchor).collect::<Vec<_>>();
        self.prepare_observed(g, w, &positions, history, |row| {
            observe(Sample::Context, row)
        })?
        .propose_observed(g, input, output, &ids, observe, observe_scores)
    }

    pub fn prepare<'a>(
        &'a self,
        g: &Gpu,
        w: &'a mut Workspace,
        positions: &[usize],
        history: Option<&Plane>,
    ) -> Result<PreparedContext<'a>> {
        self.prepare_observed(g, w, positions, history, |_| Ok(()))
    }

    fn prepare_observed<'a>(
        &'a self,
        g: &Gpu,
        w: &'a mut Workspace,
        positions: &[usize],
        history: Option<&Plane>,
        observe: impl FnOnce(&Plane) -> Result<()>,
    ) -> Result<PreparedContext<'a>> {
        let d = &self.layout;
        let batch = positions.len();
        ensure!(
            (1..=w.requests).contains(&batch)
                && positions
                    .iter()
                    .all(|&p| p.checked_add(d.depth).is_some_and(|end| end <= d.context)),
            "invalid DSpark positions"
        );
        let context_rows = positions.iter().map(|&p| p.min(d.window)).sum::<usize>();
        ensure!(
            history.is_some() == (context_rows > 0)
                && history.map_or(0, Plane::len) == context_rows * d.context_width(),
            "DSpark context does not cover every visible target row"
        );
        let slots = positions.iter().copied().enumerate().collect::<Vec<_>>();
        if let Some(history) = history {
            let writes = slots
                .iter()
                .flat_map(|&(slot, end)| ring_writes(d.window, slot, 0, end))
                .collect::<Vec<_>>();
            self.project_context(g, w, history, &writes, observe)?;
        }
        for &(slot, end) in &slots {
            w.next[slot] = end;
        }
        self.prepare_cached(w, &slots)
    }

    /// Store only committed target rows, using the last window of each span.
    /// Features are packed in sequence order, omitting rows before that tail.
    pub fn commit(
        &self,
        g: &Gpu,
        w: &mut Workspace,
        spans: &[WindowSequence],
        features: &Plane,
    ) -> Result<()> {
        let width = w.window.width();
        ensure!(
            (1..=w.requests).contains(&spans.len()),
            "invalid DSpark commit batch"
        );
        let mut slots = BTreeSet::new();
        let mut writes = Vec::new();
        for &s in spans {
            let end = s
                .start
                .checked_add(s.rows)
                .context("DSpark commit overflow")?;
            ensure!(
                w.position(s.slot) == Some(s.start)
                    && s.rows > 0
                    && end <= w.window.context()
                    && slots.insert(s.slot),
                "DSpark commit is out of sequence"
            );
            writes.extend(ring_writes(width, s.slot, s.start, end));
        }
        self.project_context(g, w, features, &writes, |_| Ok(()))?;
        for &s in spans {
            w.next[s.slot] = s.start + s.rows;
        }
        Ok(())
    }

    pub fn prepare_cached<'a>(
        &'a self,
        w: &'a mut Workspace,
        slots: &[(usize, usize)],
    ) -> Result<PreparedContext<'a>> {
        ensure!(
            (1..=w.requests).contains(&slots.len())
                && slots.iter().all(|&(slot, at)| w.position(slot) == Some(at)),
            "invalid DSpark cached positions"
        );
        let seqs = slots
            .iter()
            .map(|&(slot, start)| WindowSequence {
                slot,
                start,
                rows: self.layout.depth,
            })
            .collect::<Vec<_>>();
        let window = WindowPlan::new(w.window, &seqs)?;
        let writes = window
            .positions()
            .iter()
            .enumerate()
            .map(|(row, &position)| {
                Some(CacheWrite {
                    slot: window.staging_slot(row).expect("in-bounds draft row"),
                    position: position as usize,
                })
            })
            .collect::<Vec<_>>();
        let selection = (0..seqs.len())
            .map(|i| {
                window
                    .visible_block(i)
                    .expect("in-bounds draft sequence")
                    .map(SparseKey::Window)
                    .collect()
            })
            .collect();
        Ok(PreparedContext {
            draft: self,
            work: w,
            window,
            writes,
            selection,
        })
    }

    fn project_context(
        &self,
        g: &Gpu,
        w: &mut Workspace,
        features: &Plane,
        writes: &[Option<CacheWrite>],
        observe: impl FnOnce(&Plane) -> Result<()>,
    ) -> Result<()> {
        let d = &self.layout;
        let rows = writes.len();
        ensure!(
            (1..=w.requests * d.window).contains(&rows)
                && features.len() == rows * d.context_width(),
            "invalid DSpark feature span"
        );
        w.combine
            .draft_input(g, features, &mut w.context_scales, rows, d.context_width())?;
        let mut x = w.combine.bf16(g, &self.combine, rows, d.hidden)?;
        context_norm(
            g,
            &mut x,
            &self.combine_norm,
            &w.context_scales,
            rows,
            self.epsilon,
        )?;
        observe(&x)?;
        for (layer, page) in self.layers.iter().zip(&mut w.keys) {
            let k = layer
                .attention()
                .project_context_key(g, &mut w.layer.attention, &x, rows)?;
            page.insert(g, &k, writes)?;
        }
        Ok(())
    }

    fn markov(
        &self,
        g: &Gpu,
        w: &mut Workspace,
        anchors: &[u32],
        base: &Plane,
    ) -> Result<Vec<Vec<u32>>> {
        let d = &self.layout;
        let n = anchors.len();
        let mut out = vec![Vec::with_capacity(d.depth); n];
        let mut prev = anchors.iter().map(|&id| id as i32).collect::<Vec<_>>();
        for step in 0..d.depth {
            w.last_rows.clear();
            w.last_rows
                .extend((0..n).map(|r| (r * d.depth + step) as i32));
            g.gather(&w.last_rows, base, &mut w.step, d.vocab)?;
            g.gather(&prev, &self.transition_embed, &mut w.previous, d.rank)?;
            g.gemm(
                &w.previous,
                &self.transition_head,
                &mut w.bias,
                (n, d.rank, d.vocab),
                false,
                true,
            )?;
            g.elementwise(&mut w.step, &w.bias, n * d.vocab, false, false)?;
            cast(g, &w.step, &mut w.logits, n * d.vocab, Cast::Bf16ToFloat)?;
            let winners = g.argmax(
                &w.logits,
                &mut w.part,
                &mut w.indices,
                &mut w.winners,
                (n, d.vocab),
            )?;
            for ((sequence, previous), winner) in out.iter_mut().zip(&mut prev).zip(winners) {
                if sequence.len() == step
                    && let Some(winner) = winner
                {
                    sequence.push(winner);
                    *previous = winner as i32;
                }
            }
        }
        Ok(out)
    }
}

fn ring_writes(
    width: usize,
    slot: usize,
    start: usize,
    end: usize,
) -> impl Iterator<Item = Option<CacheWrite>> {
    (start.max(end.saturating_sub(width))..end).map(move |position| {
        Some(CacheWrite {
            position,
            slot: slot * width + position % width,
        })
    })
}

impl Workspace {
    pub fn position(&self, slot: usize) -> Option<usize> {
        self.next.get(slot).copied()
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<()> {
        *self
            .next
            .get_mut(slot)
            .context("invalid DSpark reset slot")? = 0;
        Ok(())
    }

    pub fn fork_slot(&mut self, g: &Gpu, src: usize, dst: usize) -> Result<()> {
        ensure!(
            src != dst && dst < self.next.len(),
            "invalid DSpark fork destination"
        );
        let end = self.position(src).context("invalid DSpark fork source")?;
        let w = self.window.width();
        let copies = (end.saturating_sub(w)..end)
            .map(|p| (src * w + p % w, dst * w + p % w))
            .collect::<Vec<_>>();
        for layer in &mut self.keys {
            layer.copy_rows(g, &copies)?;
        }
        self.next[dst] = end;
        Ok(())
    }
}

impl PreparedContext<'_> {
    pub fn propose(
        &mut self,
        g: &Gpu,
        input: &Input,
        output: &Output,
        anchors: &[u32],
    ) -> Result<Vec<Vec<u32>>> {
        self.propose_observed(g, input, output, anchors, |_, _| Ok(()), |_, _| Ok(()))
    }

    #[doc(hidden)]
    pub fn propose_observed(
        &mut self,
        g: &Gpu,
        input: &Input,
        output: &Output,
        anchors: &[u32],
        observe: impl FnMut(Sample, &Plane) -> Result<()>,
        observe_scores: impl FnMut(Option<usize>, &CudaSlice<f32>) -> Result<()>,
    ) -> Result<Vec<Vec<u32>>> {
        let ids = self.block_ids(anchors)?;
        let hidden = input.forward(g, &ids)?;
        self.propose_embedded(g, output, anchors, hidden, observe, observe_scores)
    }

    pub(super) fn block_ids(&self, anchors: &[u32]) -> Result<Vec<u32>> {
        let d = &self.draft.layout;
        ensure!(
            anchors.len() == self.window.sequences().len()
                && anchors.iter().all(|&id| (id as usize) < d.vocab),
            "DSpark anchor count does not match the prepared context"
        );
        let query_rows = anchors.len() * d.depth;
        let mut ids = vec![d.noise; query_rows];
        for (i, &id) in anchors.iter().enumerate() {
            ids[i * d.depth] = id;
        }
        Ok(ids)
    }

    pub(super) fn propose_embedded(
        &mut self,
        g: &Gpu,
        output: &Output,
        anchors: &[u32],
        mut hidden: ResidualBatch,
        mut observe: impl FnMut(Sample, &Plane) -> Result<()>,
        mut observe_scores: impl FnMut(Option<usize>, &CudaSlice<f32>) -> Result<()>,
    ) -> Result<Vec<Vec<u32>>> {
        let d = &self.draft.layout;
        let w = &mut *self.work;
        let query_rows = self.window.positions().len();
        // Every query in one block sees the same context and all its draft rows.
        let keys = self
            .selection
            .iter()
            .flat_map(|s| std::iter::repeat_n(s.as_slice(), d.depth))
            .collect::<Vec<_>>();
        for (index, (layer, pages)) in self.draft.layers.iter().zip(&mut w.keys).enumerate() {
            layer.forward_observed(
                g,
                &mut w.layer,
                &mut hidden,
                None,
                |attention, scratch, x| {
                    let q = attention.project_input(g, scratch, &self.window, x)?;
                    pages.insert(g, q.normalized_key(), &self.writes)?;
                    attention.attend_draft(g, scratch, &q, pages, &keys)
                },
                |branch| match branch {
                    Branch::Attention { input, output } => {
                        observe(Sample::AttentionInput(index), input)?;
                        observe(Sample::AttentionOutput(index), output)
                    }
                    Branch::Experts { input, output } => {
                        observe(Sample::ExpertInput(index), input)?;
                        observe_scores(Some(index), output)
                    }
                },
            )?;
            observe(Sample::Layer(index), hidden.parts().0)?;
        }
        let mut normalized = unsafe { g.overwritten(query_rows * d.hidden)? };
        self.draft.final_norm.forward(g, &hidden, &mut normalized)?;
        observe(Sample::Normalized, &normalized)?;
        let base = output.score_normed(g, &normalized, query_rows)?;
        observe_scores(None, &base)?;
        let mut rounded = unsafe { g.overwritten(query_rows * d.vocab)? };
        cast(
            g,
            &base,
            &mut rounded,
            query_rows * d.vocab,
            Cast::FloatToBf16,
        )?;
        self.draft.markov(g, w, anchors, &rounded)
    }
}
