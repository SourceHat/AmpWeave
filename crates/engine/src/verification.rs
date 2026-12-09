use crate::sampling::Sampler;
use ampweave_core::scheduler::{CompactDraftLane, DraftLane, DraftPick, DraftVerification};
use rand_chacha::ChaCha8Rng;
use rayon::{ThreadPool, ThreadPoolBuilder, prelude::*};
use std::{cell::RefCell, sync::OnceLock, thread};

#[cfg(test)]
#[path = "verification/tests.rs"]
mod tests;

thread_local! {
    static SCRATCH: RefCell<Sampler> = RefCell::new(Sampler::default());
}

pub(crate) struct CompactState {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: Option<usize>,
    pub rng: ChaCha8Rng,
}

pub(crate) fn verify_compact(
    sampler: &mut Sampler,
    lanes: &[CompactDraftLane<'_>],
    states: &[Option<CompactState>],
    eos: &[u32],
) -> (Vec<Option<DraftVerification>>, Vec<(usize, ChaCha8Rng)>) {
    let mut results = Vec::with_capacity(lanes.len());
    let mut updates = Vec::with_capacity(lanes.len());
    for lane in lanes {
        let verified = (|| {
            let state = states.get(lane.index)?.as_ref()?;
            let mut rng = state.rng.clone();
            let verified = lane.verify(|row| {
                let token = sampler.sample_compact_with_top_k(
                    row,
                    state.temperature,
                    state.top_p,
                    state.top_k,
                    &mut rng,
                )?;
                Some(DraftPick {
                    token,
                    terminal: eos.contains(&token),
                })
            })?;
            updates.push((lane.index, rng));
            Some(verified)
        })();
        results.push(verified);
    }
    (results, updates)
}

pub(crate) struct Task<'a> {
    pub lane: DraftLane<'a>,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: Option<usize>,
    pub rng: ChaCha8Rng,
}

impl Task<'_> {
    fn verify(&mut self, sampler: &mut Sampler, eos: &[u32]) -> DraftVerification {
        self.lane.verify(|scores| {
            let token = sampler
                .sample_with_top_k(
                    scores,
                    self.temperature,
                    self.top_p,
                    self.top_k,
                    &mut self.rng,
                )
                .ok()?;
            Some(DraftPick {
                token,
                terminal: eos.contains(&token),
            })
        })
    }
}

pub(crate) fn pool_for(lanes: &[DraftLane<'_>]) -> Option<&'static ThreadPool> {
    const MIN_VOCAB: usize = 65_536;
    if lanes
        .iter()
        .filter(|lane| {
            lane.scores
                .first()
                .is_some_and(|row| row.len() >= MIN_VOCAB)
        })
        .take(2)
        .count()
        < 2
    {
        return None;
    }
    static VERIFY: OnceLock<Option<ThreadPool>> = OnceLock::new();
    VERIFY
        .get_or_init(|| {
            let threads = thread::available_parallelism().ok()?.get().min(4);
            if threads < 2 {
                return None;
            }
            ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|i| format!("ampweave-verify-{i}"))
                .build()
                .ok()
        })
        .as_ref()
}

pub(crate) fn finish(
    pool: &ThreadPool,
    tasks: &mut [Task<'_>],
    eos: &[u32],
) -> Vec<DraftVerification> {
    pool.install(|| {
        tasks
            .par_iter_mut()
            .map(|task| SCRATCH.with_borrow_mut(|s| task.verify(s, eos)))
            .collect()
    })
}
