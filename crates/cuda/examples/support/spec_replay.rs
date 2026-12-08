//! Match the serving scheduler while keeping all token IDs in memory.
use ampweave_core::{
    scheduler::{
        Batch, GenerationRow, Pending, PromptTokens, RequestId, Scheduler, ScoreRow, SnapshotKey,
    },
    sha_bytes,
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use std::time::Instant;

#[derive(Clone, Copy)]
pub(super) struct Limits {
    pub context: usize,
    pub pool: usize,
    pub slots: usize,
    pub idle_chunk: usize,
    pub mixed_chunk: usize,
    pub steps: usize,
}

pub(super) trait Replay {
    fn schedule(
        &mut self,
        live: &[RequestId],
        restore: &[(RequestId, SnapshotKey)],
        retained: &[SnapshotKey],
    ) -> Result<()>;

    fn generate(
        &mut self,
        batch: &Batch,
        limits: &[usize],
    ) -> Result<Vec<(RequestId, GenerationRow)>>;
}

macro_rules! replay_model {
    ($serving:path) => {
        impl Replay for $serving {
            fn schedule(
                &mut self,
                live: &[RequestId],
                restore: &[(RequestId, SnapshotKey)],
                retained: &[SnapshotKey],
            ) -> Result<()> {
                Self::schedule(self, live, restore, retained)
            }

            fn generate(
                &mut self,
                batch: &Batch,
                limits: &[usize],
            ) -> Result<Vec<(RequestId, GenerationRow)>> {
                Self::generate(self, batch, true, limits)
            }
        }
    };
}

replay_model!(ampweave_cuda::native::flash_next::serving::Serving);
replay_model!(ampweave_cuda::native::hy4::serving::Serving);

#[derive(PartialEq, Eq, Serialize)]
struct Round {
    first_output: usize,
    position: usize,
    batch_rows: usize,
    proposed: usize,
    accepted: usize,
}

#[derive(Default)]
pub(super) struct Lane {
    pub(super) ids: Vec<u32>,
    rounds: Vec<Round>,
}

impl Lane {
    #[allow(dead_code)]
    pub(super) fn same_rounds(&self, other: &Self) -> bool {
        self.rounds == other.rounds
    }
}

pub(super) fn decode(
    model: &mut impl Replay,
    prompts: &[PromptTokens],
    stop: &[u32],
    depth: usize,
    limits: Limits,
) -> Result<Vec<Lane>> {
    Ok(decode_timed(model, prompts, stop, depth, limits)?.0)
}

pub(super) fn decode_timed(
    model: &mut impl Replay,
    prompts: &[PromptTokens],
    stop: &[u32],
    depth: usize,
    limits: Limits,
) -> Result<(Vec<Lane>, (usize, f64))> {
    model.schedule(&[], &[], &[])?;
    let mut scheduler =
        Scheduler::new_paged_recurrent(limits.pool, limits.slots, limits.context, limits.context)?;
    scheduler.set_chunks(limits.idle_chunk, limits.mixed_chunk)?;
    let start = Instant::now();
    for (id, prompt) in prompts.iter().enumerate() {
        scheduler
            .submit(Pending {
                id: id as u64,
                prompt: prompt.clone(),
                max_output: limits.steps.try_into()?,
                scope: sha_bytes(&(id as u64).to_le_bytes()),
                received: start,
            })
            .map_err(|e| anyhow::anyhow!("trace admission failed: {e:?}"))?;
    }
    let mut results = (0..prompts.len())
        .map(|_| Lane::default())
        .collect::<Vec<_>>();
    let mut decode_start = None;
    while scheduler.count().0 + scheduler.count().1 != 0 {
        let turn = scheduler.next_turn()?;
        let restore = turn
            .admitted
            .iter()
            .filter_map(|a| a.restore_state.map(|s| (a.id, s)))
            .collect::<Vec<_>>();
        let (live, retained) = scheduler.state_owners();
        model.schedule(&live, &restore, &retained)?;
        let mut batch = turn.batch.context("no trace batch")?;
        let lookahead = if depth > 0 && batch.items.iter().all(|item| !item.prefill) {
            batch
                .items
                .iter()
                .map(|item| scheduler.decode_lookahead(item, depth))
                .collect::<Vec<_>>()
        } else {
            vec![]
        };
        let batch_rows = batch
            .items
            .iter()
            .map(|item| item.tokens.len())
            .sum::<usize>();
        let started = Instant::now();
        let output = model.generate(&batch, &lookahead)?;
        scheduler.observe_forward(&batch, started.elapsed().as_micros() as u64);
        for (id, row) in &output {
            let lane = &mut results[*id as usize];
            let item = batch
                .items
                .iter_mut()
                .find(|w| w.id == *id)
                .context("no trace request")?;
            let (proposed, accepted) = if let GenerationRow::Verified { tokens, proposed } = row {
                let committed = tokens.len() - 1;
                item.tokens.extend_from_slice(&tokens[..committed]);
                (*proposed, committed)
            } else {
                (0, 0)
            };
            lane.rounds.push(Round {
                first_output: lane.ids.len(),
                position: item.start_pos,
                batch_rows,
                proposed,
                accepted,
            });
        }
        scheduler.completed(batch)?;
        for (id, row) in output {
            let single;
            let tokens = match &row {
                GenerationRow::Single(ScoreRow::Greedy(token)) | GenerationRow::Sampled(token) => {
                    single = [*token];
                    &single[..]
                }
                GenerationRow::Verified { tokens, .. } => tokens.as_slice(),
                GenerationRow::Single(ScoreRow::Invalid) => {
                    anyhow::bail!("nonfinite replay logits")
                }
                GenerationRow::Single(ScoreRow::Logits(logits)) => {
                    ensure!(
                        logits.iter().all(|x| x.is_finite()),
                        "nonfinite replay logits"
                    );
                    let (token, _) = logits
                        .iter()
                        .enumerate()
                        .reduce(|a, b| if a.1 >= b.1 { a } else { b })
                        .context("empty replay logits")?;
                    single = [token.try_into()?];
                    &single[..]
                }
            };
            let lane = &mut results[id as usize];
            for (i, &token) in tokens.iter().enumerate() {
                lane.ids.push(token);
                if stop.contains(&token) || lane.ids.len() == limits.steps {
                    scheduler.finish(id);
                    break;
                }
                if i + 1 == tokens.len() {
                    scheduler.next_token_after(id, token, tokens.len())?;
                }
            }
        }
        if decode_start.is_none() && results.iter().all(|lane| !lane.ids.is_empty()) {
            decode_start = Some((
                Instant::now(),
                results.iter().map(|lane| lane.ids.len()).sum::<usize>(),
            ));
        }
    }
    let timing = decode_start.map_or((0, 0.0), |(at, before)| {
        let total = results.iter().map(|lane| lane.ids.len()).sum::<usize>();
        (total - before, at.elapsed().as_secs_f64())
    });
    Ok((results, timing))
}

pub(super) fn compare(target: &Lane, candidate: &Lane) -> Value {
    let mismatch = target
        .ids
        .iter()
        .zip(&candidate.ids)
        .position(|(a, b)| a != b)
        .or_else(|| {
            (target.ids.len() != candidate.ids.len())
                .then_some(target.ids.len().min(candidate.ids.len()))
        });
    let round = mismatch.and_then(|i| candidate.rounds.iter().rposition(|r| r.first_output <= i));
    json!({
        "exact": mismatch.is_none(), "first_output_difference": mismatch,
        "output_counts": [target.ids.len(), candidate.ids.len()],
        "candidate_round": round.map(|i| &candidate.rounds[i]),
        "prior_round": round.and_then(|i| i.checked_sub(1)).map(|i| &candidate.rounds[i]),
        "offset_in_candidate_round": mismatch.zip(round).map(|(n,i)| n-candidate.rounds[i].first_output),
        "proposed": candidate.rounds.iter().map(|r| r.proposed).sum::<usize>(),
        "accepted": candidate.rounds.iter().map(|r| r.accepted).sum::<usize>(),
        "max_proposed": candidate.rounds.iter().map(|r| r.proposed).max().unwrap_or(0),
        "rewinds_after_two": candidate.rounds.iter()
            .filter(|r| r.accepted >= 2 && r.accepted < r.proposed).count(),
    })
}
