//! Optional proposals for verbatim edits and repeated response fragments.
//! No request history is shared with the next occupant of the slot.
use crate::native::prompt_lookup::{Generated, HISTORY, Hint, IndexHandle, IndexWorker};
use ampweave_core::scheduler::{Batch, PromptTokens, RequestId, Scheduler};

// Three proposals keep verification to four rows, reducing target work per
// speculative round. The real-checkpoint panel decides whether the shorter
// window improves final throughput.
pub(super) const DEPTH: usize = 3;

struct Request {
    id: RequestId,
    index: Option<IndexHandle>,
    generated: Generated,
    tail: Vec<u32>,
}

pub(super) struct Copies {
    worker: IndexWorker,
    request: Option<Request>,
    hint: Option<(u64, Hint)>,
    pub prompt_count: u64,
    pub generated_count: u64,
}

impl Copies {
    pub fn new() -> std::io::Result<Self> {
        Ok(Self {
            worker: IndexWorker::new(1)?,
            request: None,
            hint: None,
            prompt_count: 0,
            generated_count: 0,
        })
    }

    pub fn retain(&mut self, live: &[RequestId]) {
        if self.request.as_ref().is_some_and(|r| !live.contains(&r.id)) {
            self.request = None;
            self.hint = None;
        }
    }

    pub fn prepare(&mut self, id: RequestId, prompt: &PromptTokens) {
        self.request = Some(Request {
            id,
            index: self.worker.submit(prompt, HISTORY + 1),
            generated: Generated::new(),
            tail: Vec::with_capacity(HISTORY),
        });
        self.hint = None;
    }

    pub fn propose(&mut self, batch: &Batch, scheduler: &Scheduler, limits: &[usize]) {
        self.hint = None;
        let ([item], [limit], Some(request)) =
            (batch.items.as_slice(), limits, self.request.as_ref())
        else {
            return;
        };
        let [known] = item.tokens.as_slice() else {
            return;
        };
        if item.prefill || item.id != request.id || *limit < DEPTH {
            return;
        }
        let mut hint = Hint::default();
        if let Some(index) = request.index.as_ref().and_then(|s| s.get())
            && let Some(prompt) = scheduler.live_prompt_tokens(item.id)
        {
            hint = index.propose(prompt, &request.tail, *known, DEPTH, DEPTH);
        }
        if hint.tokens(DEPTH).len() < DEPTH {
            hint = request
                .generated
                .propose(&request.tail, *known, DEPTH, DEPTH);
        }
        if hint.tokens(DEPTH).len() == DEPTH {
            self.hint = Some((batch.epoch, hint));
        }
    }

    pub fn take(&mut self, batch: &Batch, limit: usize) -> Option<Hint> {
        let (epoch, hint) = self.hint.take()?;
        if epoch != batch.epoch
            || batch.items.len() != 1
            || limit < DEPTH
            || self.request.as_ref()?.id != batch.items[0].id
        {
            return None;
        }
        let n = hint.tokens(limit).len() as u64;
        if hint.is_generated() {
            self.generated_count += n;
        } else {
            self.prompt_count += n;
        }
        Some(hint)
    }

    pub fn commit(&mut self, id: RequestId, tokens: &[u32]) {
        if let Some(r) = self.request.as_mut().filter(|r| r.id == id) {
            r.generated.record(tokens.iter().copied());
            let retained = &tokens[tokens.len().saturating_sub(HISTORY)..];
            r.tail
                .drain(..(r.tail.len() + retained.len()).saturating_sub(HISTORY));
            r.tail.extend_from_slice(retained);
        }
    }
}

#[test]
fn copy_history_cannot_cross_slot_owners_or_page_limits() -> anyhow::Result<()> {
    use ampweave_core::scheduler::Work;
    let mut copies = Copies::new()?;
    let scheduler = Scheduler::new_paged_recurrent(4096, 1, 4096, 4096)?;
    let prompt = vec![7, 9].into();
    copies.prepare(12, &prompt);
    let mut batch = Batch {
        epoch: 42,
        items: vec![Work {
            id: 12,
            start_pos: 95,
            tokens: vec![31],
            pages: vec![0].into(),
            logits: true,
            prefill: false,
            save_state: false,
        }],
    };
    copies.commit(12, &(0..64).collect::<Vec<_>>());
    copies.commit(12, &(0..31).collect::<Vec<_>>());
    copies.propose(&batch, &scheduler, &[DEPTH + 1]);
    assert_eq!(
        copies.take(&batch, DEPTH).unwrap().tokens(DEPTH),
        [32, 33, 34]
    );
    copies.propose(&batch, &scheduler, &[DEPTH - 1]);
    assert!(copies.take(&batch, DEPTH).is_none());
    copies.propose(&batch, &scheduler, &[DEPTH]);
    assert!(copies.take(&batch, DEPTH - 1).is_none());
    copies.propose(&batch, &scheduler, &[DEPTH]);
    batch.epoch += 1;
    assert!(copies.take(&batch, DEPTH).is_none());
    copies.propose(&batch, &scheduler, &[DEPTH]);
    copies.retain(&[13]);
    batch.items[0].id = 13;
    copies.prepare(13, &prompt);
    copies.commit(13, &(0..31).collect::<Vec<_>>());
    copies.propose(&batch, &scheduler, &[DEPTH]);
    assert!(copies.take(&batch, DEPTH).is_none());
    assert_eq!(copies.generated_count, DEPTH as u64);
    Ok(())
}
