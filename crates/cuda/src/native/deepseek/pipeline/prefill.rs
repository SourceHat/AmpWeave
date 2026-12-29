//! Pipeline consecutive prompt pages without widening the individual kernels.
use super::super::stage::StagePacket;
use super::*;
use ampweave_core::deepseek::EngramRead;
use std::{
    sync::mpsc::{self, Receiver, SyncSender},
    thread,
};

type Reads = BTreeMap<usize, EngramRead>;
type Tables = BTreeMap<usize, (Arc<EngramTable>, Engram, EngramScratch)>;

impl Pipeline {
    pub(super) fn prefill_slices(
        &mut self,
        s: &Segment<'_>,
        greedy: bool,
    ) -> Result<Vec<ScoreRow>> {
        ensure!(
            self.ranks.len() > 1
                && self.links.iter().all(|(_, l)| l.route().is_peer())
                && s.tokens.len() <= 4096
                && s.preceding.len() == s.position.min(self.lookback())
                && s.pages.len() == (s.position + s.tokens.len()).div_ceil(PAGE),
            "invalid peer prefill"
        );
        let mut pieces = Vec::new();
        let mut reads = Vec::new();
        let mut history = self
            .images
            .history(s.slot, s.position - s.preceding.len(), s.preceding);
        history.extend(self.images.history(s.slot, s.position, s.tokens));
        let (vision, text) = images::masks(history[s.preceding.len()..].iter());
        for (i, part) in s.tokens.chunks(PAGE).enumerate() {
            let start = i * PAGE;
            let pos = s.position + start;
            pieces.push(WindowSequence {
                slot: s.slot,
                start: pos,
                rows: part.len(),
            });
            let at = s.preceding.len() + start;
            let mut gather = Reads::new();
            for rank in &self.ranks {
                for (&layer, (table, _, _)) in &rank.engrams {
                    let q = EngramQuery {
                        hash: &self.hash,
                        preceding: &history[at - pos.min(self.lookback())..at],
                        tokens: &history[at..at + part.len()],
                    };
                    gather.insert(layer, table.prefetch_fp16([q].into_iter())?);
                }
            }
            reads.push(gather);
        }
        let p = Prefill {
            images: &self.images,
            vision: &vision,
            text: &text,
            attention: &self.attention,
            ranges: &self.ranges,
            links: &self.links,
            shape: self.shape,
            pool: self.pool,
            pages: s.pages,
            pieces: &pieces,
        };
        let (last, earlier) = self
            .ranks
            .split_last_mut()
            .context("empty DeepSeek pipeline")?;
        let (mut tail, g) = last.prefill_rank();
        let residual = thread::scope(|scope| -> Result<_> {
            let mut children = Vec::new();
            let mut source = Source::First(&self.input, s.tokens, reads);
            for (r, rank) in earlier.iter_mut().enumerate() {
                let (mut lane, owner) = rank.prefill_rank();
                let (stream, ordinal, sm, shared) = (
                    Arc::clone(&owner.stream),
                    owner.device_ordinal(),
                    owner.sm_count,
                    owner.shared_mem_per_block,
                );
                let (tx, rx) = mpsc::sync_channel(0);
                children.push(scope.spawn(move || -> Result<()> {
                    let mut worker = Gpu::on_stream(stream, ordinal, sm, shared)?;
                    worker.full_precision_reduction(true)?;
                    worker.set_stable_fp16_matmul(true);
                    worker.deepseek_projection_tiles = true;
                    lane.run(&worker, p, r, source, Dest::Peer(tx))?;
                    Ok(())
                }));
                source = Source::Peer(rx);
            }
            let result = tail.run(
                g,
                p,
                p.ranges.len() - 1,
                source,
                Dest::Last(&mut self.draft, self.residual),
            );
            for child in children {
                child
                    .join()
                    .map_err(|_| anyhow::anyhow!("DeepSeek prefill worker panicked"))??;
            }
            result?.context("DeepSeek prefill missing final slice")
        })?;
        g.ctx.bind_to_thread()?;
        if !s.score {
            return Ok(vec![]);
        }
        let rows = [(residual.rows() - 1) as i32];
        if greedy {
            Ok(self
                .output
                .greedy(g, &residual, &rows)?
                .into_iter()
                .map(ScoreRow::from_pick)
                .collect())
        } else {
            Ok(self
                .output
                .score(g, &residual, &rows)?
                .into_iter()
                .map(ScoreRow::Logits)
                .collect())
        }
    }
}

struct Parcel {
    ordinal: usize,
    residual: ResidualBatch,
    packet: StagePacket,
    reads: Reads,
}

#[derive(Clone, Copy)]
struct Prefill<'a> {
    images: &'a images::Images,
    vision: &'a [u8],
    text: &'a [u8],
    attention: &'a AttentionLayout,
    ranges: &'a [Range<usize>],
    links: &'a Links,
    shape: WindowShape,
    pool: CachePool,
    pages: &'a [u32],
    pieces: &'a [WindowSequence],
}

struct Rank<'a> {
    stage: &'a Stage,
    work: &'a mut StageWorkspace,
    state: &'a mut StageState,
    tables: &'a mut Tables,
}

impl DeviceRank {
    fn prefill_rank(&mut self) -> (Rank<'_>, &Gpu) {
        (
            Rank {
                stage: &self.stage,
                work: &mut self.work,
                state: &mut self.state,
                tables: &mut self.engrams,
            },
            &self.gpu,
        )
    }
}

enum Source<'a> {
    First(&'a Input, &'a [u32], Vec<Reads>),
    Peer(Receiver<Parcel>),
}

enum Dest<'a> {
    Peer(SyncSender<Parcel>),
    Last(&'a mut Option<DraftState>, ResidualLayout),
}

impl Rank<'_> {
    fn run(
        &mut self,
        g: &Gpu,
        p: Prefill<'_>,
        rank: usize,
        mut source: Source<'_>,
        mut dest: Dest<'_>,
    ) -> Result<Option<ResidualBatch>> {
        let mut relays = HostRelays::new();
        for (i, &window) in p.pieces.iter().enumerate() {
            let end = window.start + window.rows;
            let requests = [CacheSequence {
                pages: &p.pages[..end.div_ceil(PAGE)],
                window,
            }];
            let cache = CacheBatch::new(p.shape, p.pool, &requests)?;
            let mut link =
                StageLink::new_routed(&cache, p.attention, p.ranges, p.links, &mut relays)?;
            g.ctx.bind_to_thread()?;
            let (mut residual, mut reads) = match &mut source {
                Source::First(input, tokens, reads) => {
                    let at = i * PAGE;
                    let mut batch = input.forward(g, &tokens[at..at + window.rows])?;
                    if !p.vision.is_empty() {
                        p.images.stage(g, &mut batch, &[window])?;
                    }
                    (batch, std::mem::take(&mut reads[i]))
                }
                Source::Peer(rx) => {
                    let parcel = rx.recv().context("DeepSeek prefill producer left")?;
                    ensure!(parcel.ordinal == i, "out-of-order DeepSeek prompt slice");
                    link.resume(parcel.packet, rank)?;
                    let edge = p
                        .links
                        .get(rank - 1, rank)
                        .context("missing prefill edge")?;
                    ensure!(
                        edge.route().is_peer(),
                        "DeepSeek prefill requires a peer edge"
                    );
                    let copy = parcel.residual.transfer_device(g)?;
                    parcel.residual.record_transfer(edge);
                    (copy, parcel.reads)
                }
            };
            g.ctx.bind_to_thread()?;
            let mut capture = if let Dest::Last(Some(d), layout) = &dest {
                let draft = d.model.layout();
                let rows = (window.rows.saturating_sub(draft.window)..window.rows)
                    .map(|r| r as u32)
                    .collect::<Vec<_>>();
                Some(DraftFeatures::new(
                    g,
                    *layout,
                    &draft.capture_after(),
                    &rows,
                    window.rows,
                )?)
            } else {
                None
            };
            let span = i * PAGE..i * PAGE + window.rows;
            let vision = p
                .vision
                .get(span.clone())
                .map(|rows| g.upload(rows))
                .transpose()?;
            let text = p.text.get(span).unwrap_or_default();
            link.advance_observed(
                self.stage,
                g,
                self.work,
                self.state,
                &mut residual,
                vision.as_ref(),
                |layer, block| {
                    if let Some((_, op, work)) = self.tables.get_mut(&layer) {
                        let values = reads
                            .remove(&layer)
                            .context("missing Engram prompt slice")?
                            .finish()?;
                        ensure!(
                            values.len() == window.rows * op.layout.wkv.input
                                && window.rows <= work.rows,
                            "invalid Engram prompt slice"
                        );
                        op.apply_embedding(g, work, &values, text, block.stream_values_mut())?;
                    }
                    Ok(())
                },
                |layer, block| {
                    if let Some(c) = capture.as_mut() {
                        c.observe(g, layer, block)?;
                    }
                    Ok(())
                },
            )?;
            match &mut dest {
                Dest::Peer(tx) => {
                    tx.send(Parcel {
                        ordinal: i,
                        residual,
                        packet: link.packet(),
                        reads,
                    })
                    .map_err(|_| anyhow::anyhow!("DeepSeek prefill consumer left"))?;
                }
                Dest::Last(draft, _) => {
                    link.finish()?;
                    g.ctx.bind_to_thread()?;
                    ensure!(reads.is_empty(), "unconsumed DeepSeek Engram rows");
                    if let (Some(d), Some(c)) = (draft.as_mut(), capture) {
                        d.model.commit(g, &mut d.work, &[window], &c.finish()?)?;
                    }
                    if i + 1 == p.pieces.len() {
                        return Ok(Some(residual));
                    }
                }
            }
        }
        Ok(None)
    }
}
