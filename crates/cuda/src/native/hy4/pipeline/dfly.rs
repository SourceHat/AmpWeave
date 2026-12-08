//! Run the original B6 layers on the owners of their target cache.
use super::{DraftAnchor, Embedding, Head, Rank, Stage, Transfers};
use crate::native::{
    Const, Gpu, Ptr,
    hy4::{
        DraftSpan,
        draft::{
            BlockAttention, BlockMlp, BlockWorkspace, CorrectionWorkspace, Corrector, MlpWorkspace,
        },
    },
    status,
};
use ampweave_core::{
    hy4::{Draft, DraftConfig},
    model::Dtype,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;

type Bf = CudaSlice<u16>;

unsafe extern "C" {
    fn ampweave_hy4_draft_seed(
        stream: Ptr,
        out: Ptr,
        delta: Const,
        gate: Const,
        rows: i32,
        hidden: i32,
        width: i32,
    ) -> i32;
}

#[derive(Clone, Copy)]
struct Placement {
    rank: usize,
    cache: usize,
    experts: usize,
}

fn placement(c: &DraftConfig, plan: &[Stage]) -> Result<Vec<Placement>> {
    c.target_kv_layers
        .iter()
        .enumerate()
        .map(|(i, &layer)| {
            let rank = plan
                .iter()
                .position(|p| p.layers.contains(&layer))
                .context("HY4 DFly2 cache owner is outside placement")?;
            let experts = if i + 1 < c.target_kv_layers.len() {
                0
            } else {
                rank
            };
            Ok(Placement {
                rank,
                cache: layer - plan[rank].layers.start,
                experts,
            })
        })
        .collect()
}

pub(super) fn links(c: &DraftConfig, plan: &[Stage]) -> Result<Vec<(usize, usize)>> {
    let last = plan.len() - 1;
    let mut out = vec![(last, 0), (0, last)];
    let mut previous = 0;
    for p in placement(c, plan)? {
        out.extend([(previous, p.rank), (p.rank, p.experts)]);
        previous = p.experts;
    }
    out.push((previous, last));
    Ok(out)
}

struct Block {
    p: Placement,
    attention: BlockAttention,
    attention_work: BlockWorkspace,
    mlp: BlockMlp,
    mlp_work: MlpWorkspace,
}

pub(super) struct Runtime {
    blocks: Vec<Block>,
    correction: Corrector,
    correction_work: CorrectionWorkspace,
    fusion: [Bf; 4],
    norm: Bf,
    hidden: usize,
    eps: f32,
    mask: u32,
    width: usize,
    capacity: usize,
}

impl Runtime {
    pub(super) fn load(
        ranks: &[Rank],
        plan: &[Stage],
        draft: &Draft,
        lanes: usize,
    ) -> Result<Self> {
        let places = placement(&draft.config, plan)?;
        ensure!(
            places.last().is_some_and(|p| p.rank + 1 == ranks.len()),
            "HY4 DFly2 correction requires the last indexed layer and vocabulary on one rank"
        );
        let first = &ranks[0].gpu;
        let last = &ranks.last().unwrap().gpu;
        let hidden = draft.config.hidden_size;
        let load = |g: &Gpu, name: &str, dims: &[usize]| {
            draft.weights.require(name, Dtype::Bf16, dims)?;
            g.upload(&draft.weights.read_u16(name)?)
        };
        first.ctx.bind_to_thread()?;
        let fusion = [
            load(first, "model.mtp_fusion.enorm.weight", &[hidden])?,
            load(first, "model.mtp_fusion.hnorm.weight", &[hidden])?,
            load(
                first,
                "model.mtp_fusion.eh_proj.weight",
                &[hidden, 2 * hidden],
            )?,
            load(first, "model.mtp_fusion.gate", &[hidden])?,
        ];
        let blocks = places
            .into_iter()
            .enumerate()
            .map(|(i, p)| {
                let g = &ranks[p.rank].gpu;
                g.ctx.bind_to_thread()?;
                let attention = BlockAttention::load(g, draft, i)?;
                let attention_work = attention.workspace(g, lanes)?;
                let g = &ranks[p.experts].gpu;
                g.ctx.bind_to_thread()?;
                let mlp = BlockMlp::load(g, draft, i)?;
                let mlp_work = mlp.workspace(g, lanes)?;
                Ok(Block {
                    p,
                    attention,
                    attention_work,
                    mlp,
                    mlp_work,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        last.ctx.bind_to_thread()?;
        let correction = Corrector::load(last, draft)?;
        let correction_work = correction.workspace(last, lanes)?;
        let norm = load(last, "model.norm.weight", &[hidden])?;
        Ok(Self {
            blocks,
            correction,
            correction_work,
            fusion,
            norm,
            hidden,
            eps: draft.config.rms_norm_eps,
            mask: draft.config.mask_token_id,
            width: draft.config.block_size,
            capacity: lanes,
        })
    }

    pub(super) fn depth(&self) -> usize {
        self.width - 1
    }

    fn seed(
        &self,
        g: &Gpu,
        embed: &Embedding,
        state: &Bf,
        tokens: &[u32],
        width: usize,
    ) -> Result<Bf> {
        let n = tokens.len();
        let h = self.hidden;
        let ids = tokens
            .iter()
            .flat_map(|&token| {
                std::iter::once(token).chain(std::iter::repeat_n(self.mask, width - 1))
            })
            .collect::<Vec<_>>();
        let mut rows = embed.words(g, &ids)?;
        let first = (0..n).map(|i| (i * width) as i32).collect::<Vec<_>>();
        let [en, hn, projection, gate] = &self.fusion;
        let (mut token, mut a, mut b, mut features, mut delta) = unsafe {
            (
                g.overwritten(n * h)?,
                g.overwritten(n * h)?,
                g.overwritten(n * h)?,
                g.overwritten(n * 2 * h)?,
                g.overwritten::<u16>(n * h)?,
            )
        };
        g.gather(&first, &rows, &mut token, h)?;
        g.norm(&token, en, &mut a, n, self.eps, false)?;
        g.norm(state, hn, &mut b, n, self.eps, false)?;
        g.join_f16(&a, &b, &mut features, n, h)?;
        g.gemm(
            &features,
            projection,
            &mut delta,
            (n, 2 * h, h),
            false,
            true,
        )?;
        status(
            unsafe {
                ampweave_hy4_draft_seed(
                    g.raw(),
                    g.write(&mut rows),
                    g.read(&delta),
                    g.read(gate),
                    n as i32,
                    h as i32,
                    width as i32,
                )
            },
            "seed HY4 DFly2 block",
        )?;
        Ok(rows)
    }

    pub(super) fn propose(
        &mut self,
        ranks: &[Rank],
        embed: &Embedding,
        head: &Head,
        transfers: &Transfers,
        anchors: &[(&DraftAnchor, u32)],
        width: usize,
    ) -> Result<Vec<Vec<u32>>> {
        let n = anchors.len();
        let h = self.hidden;
        ensure!(
            (1..=self.capacity).contains(&n)
                && (2..=self.width).contains(&width)
                && anchors
                    .iter()
                    .all(|(a, _)| a.hidden.len() == h && a.recalls.len() == self.blocks.len()),
            "invalid HY4 DFly2 proposal batch"
        );
        let last_rank = ranks.len() - 1;
        let first = &ranks[0].gpu;
        let last = &ranks[last_rank].gpu;
        last.ctx.bind_to_thread()?;
        let mut state = unsafe { last.overwritten(n * h)? };
        for (i, (a, _)) in anchors.iter().enumerate() {
            last.stream
                .memcpy_dtod(&a.hidden, &mut state.slice_mut(i * h..(i + 1) * h))?;
        }
        let state = transfers.draft(ranks, last_rank, 0, state)?;
        let starts = anchors.iter().map(|(a, _)| a.next).collect::<Vec<_>>();
        let positions = starts
            .iter()
            .map(|&start| {
                (start..start + width)
                    .map(|p| [p as u32; 3])
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut previous = anchors.iter().map(|(_, token)| *token).collect::<Vec<_>>();
        let mut x = self.seed(first, embed, &state, &previous, width)?;
        let mut here = 0;
        for (i, block) in self.blocks.iter_mut().enumerate() {
            let p = block.p;
            x = transfers.draft(ranks, here, p.rank, x)?;
            let gpu = &ranks[p.rank].gpu;
            let cache = ranks[p.rank].caches[p.cache]
                .indexed_kv()
                .context("DFly2 owner lost its HY4 Q8 pages")?;
            let spans = anchors
                .iter()
                .zip(&positions)
                .map(|((a, _), pos)| DraftSpan {
                    recalled: &a.recalls[i],
                    positions: pos,
                })
                .collect::<Vec<_>>();
            block
                .attention
                .forward(gpu, &mut block.attention_work, &mut x, cache, &spans)?;
            x = transfers.draft(ranks, p.rank, p.experts, x)?;
            block.mlp.forward(
                &ranks[p.experts].gpu,
                &mut block.mlp_work,
                &mut x,
                n * width,
            )?;
            here = p.experts;
        }
        let x = transfers.draft(ranks, here, last_rank, x)?;
        let mut normalized = unsafe { last.overwritten(n * width * h)? };
        last.norm(&x, &self.norm, &mut normalized, n * width, self.eps, false)?;
        let i = self.blocks.len() - 1;
        let cache = ranks[last_rank].caches[self.blocks[i].p.cache]
            .indexed_kv()
            .context("DFly2 correction lost its HY4 Q8 pages")?;
        self.correction.begin(&mut self.correction_work, n)?;
        let mut output = vec![Vec::with_capacity(width - 1); n];
        let mut row = unsafe { last.overwritten(n * h)? };
        for step in 0..width {
            first.ctx.bind_to_thread()?;
            let embedding = transfers.draft(ranks, 0, last_rank, embed.words(first, &previous)?)?;
            let rows = (0..n)
                .map(|j| (j * width + step) as i32)
                .collect::<Vec<_>>();
            last.gather(&rows, &normalized, &mut row, h)?;
            let context = anchors
                .iter()
                .zip(&positions)
                .map(|((a, _), p)| (&a.recalls[i], p[step]))
                .collect::<Vec<_>>();
            self.correction.step(
                last,
                &mut self.correction_work,
                &mut row,
                &embedding,
                cache,
                &context,
            )?;
            if step > 0 {
                let picks = head.draft_greedy(last, &row)?;
                for ((lane, previous), pick) in output.iter_mut().zip(&mut previous).zip(picks) {
                    if lane.len() + 1 == step
                        && let Some(pick) = pick
                    {
                        lane.push(pick);
                        *previous = pick;
                    }
                }
            }
        }
        Ok(output)
    }
}
