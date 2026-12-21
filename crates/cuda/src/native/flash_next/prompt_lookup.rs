use super::pipeline::QWEN4_MAX_LOOKUP_DEPTH;
use ampweave_core::scheduler::{PromptTokens, WeakPromptTokens};
use std::{
    io,
    sync::{
        Arc, OnceLock, Weak,
        atomic::{AtomicBool, Ordering},
        mpsc::{SyncSender, sync_channel},
    },
    thread::{self, JoinHandle},
};

pub(super) const HISTORY: usize = 7;
pub(super) const WIDE_HISTORY: usize = 15;
pub(super) const LONG_HISTORY: usize = 31;
pub(super) const WIDE_DEPTH: usize = 4;
const MATCH: usize = HISTORY + 1;
const BUCKETS: usize = 1 << 14;
const PROMPT_WAYS: usize = 4;
const GENERATED_HISTORY: usize = 4096;

#[derive(Clone, Copy)]
pub(super) struct Hint {
    tokens: [u32; QWEN4_MAX_LOOKUP_DEPTH as usize],
    len: usize,
    from_generated: bool,
}

impl Default for Hint {
    fn default() -> Self {
        Self {
            tokens: [0; QWEN4_MAX_LOOKUP_DEPTH as usize],
            len: 0,
            from_generated: false,
        }
    }
}

impl Hint {
    pub(super) fn tokens(&self, depth: usize) -> &[u32] {
        &self.tokens[..self.len.min(depth)]
    }

    pub(super) fn is_generated(&self) -> bool {
        self.from_generated
    }
}

// A 16-token match often spans one complete code or schema fragment.
// Keep the short verifier policy unless a full fragment fits this step.
fn medium_depth(limit: usize) -> usize {
    let fragment = WIDE_HISTORY + 1;
    if limit >= fragment {
        fragment
    } else {
        limit.min(WIDE_DEPTH)
    }
}

fn matched_depth(
    preceding: &[u32],
    depth: usize,
    shallow: usize,
    exact: impl Fn(&[u32]) -> bool,
) -> usize {
    if depth <= shallow {
        return depth;
    }
    if depth > WIDE_DEPTH
        && preceding
            .last_chunk::<LONG_HISTORY>()
            .is_some_and(|h| exact(h))
    {
        depth
    } else if preceding
        .last_chunk::<WIDE_HISTORY>()
        .is_some_and(|h| exact(h))
    {
        medium_depth(depth)
    } else {
        shallow
    }
}

pub(super) struct Index(Box<[[u32; PROMPT_WAYS]]>);

pub(super) type IndexHandle = Arc<OnceLock<Index>>;

struct IndexJob {
    prompt: WeakPromptTokens,
    context: usize,
    result: Weak<OnceLock<Index>>,
}

impl IndexJob {
    fn build(self) {
        // Cancelled requests don't keep prompt bytes or queued results alive.
        if self.result.strong_count() != 0
            && let Some(prompt) = self.prompt.upgrade()
        {
            let index = Index::new(&prompt, self.context);
            if let Some(result) = self.result.upgrade() {
                let _ = result.set(index);
            }
        }
    }
}

pub(super) struct IndexWorker {
    sender: Option<SyncSender<IndexJob>>,
    thread: Option<JoinHandle<()>>,
    stop: Arc<AtomicBool>,
}

impl IndexWorker {
    pub(super) fn new(slots: usize) -> io::Result<Self> {
        let (sender, receiver) = sync_channel::<IndexJob>(slots);
        let stop = Arc::new(AtomicBool::new(false));
        let cancelled = stop.clone();
        let thread = thread::Builder::new()
            .name("prompt-lookup".into())
            .spawn(move || {
                while let Ok(job) = receiver.recv() {
                    if cancelled.load(Ordering::Acquire) {
                        break;
                    }
                    job.build();
                }
            })?;
        Ok(Self {
            sender: Some(sender),
            thread: Some(thread),
            stop,
        })
    }

    pub(super) fn submit(&self, prompt: &PromptTokens, context: usize) -> Option<IndexHandle> {
        let result = Arc::new(OnceLock::new());
        self.sender
            .as_ref()?
            .try_send(IndexJob {
                prompt: prompt.downgrade(),
                context,
                result: Arc::downgrade(&result),
            })
            .ok()?;
        Some(result)
    }
}

impl Drop for IndexWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        drop(self.sender.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Index {
    pub(super) fn new(prompt: &[u32], context: usize) -> Self {
        debug_assert!(context >= MATCH);
        let entries = prompt.len().saturating_sub(MATCH);
        let sets = entries.div_ceil(PROMPT_WAYS / 2).next_power_of_two();
        let mut index = Self(vec![[0; PROMPT_WAYS]; sets].into_boxed_slice());
        for (start, key) in prompt.windows(MATCH).take(entries).enumerate() {
            let slot = index.slot(key);
            let set = &mut index.0[slot];
            let end = start + MATCH;
            let mut oldest = 0;
            for (way, &previous) in set.iter().enumerate() {
                if previous == 0 {
                    oldest = way;
                    break;
                }
                let prior = previous as usize;
                let keep = context.min(prior);
                if prompt[prior - keep..prior] == prompt[end - keep..end] {
                    oldest = way;
                    break;
                }
                if previous < set[oldest] {
                    oldest = way;
                }
            }
            set[oldest] = end as u32;
        }
        index
    }

    fn slot(&self, key: &[u32]) -> usize {
        hash(key).rotate_right(32) as usize & (self.0.len() - 1)
    }

    fn matches(prompt: &[u32], key: &[u32], end: usize) -> bool {
        end.checked_sub(MATCH)
            .is_some_and(|from| prompt.get(from..end) == Some(key))
    }

    pub(super) fn propose(
        &self,
        prompt: &[u32],
        preceding: &[u32],
        known: u32,
        depth: usize,
        shallow: usize,
    ) -> Hint {
        let mut hint = Hint::default();
        let Some(history) = preceding.last_chunk::<HISTORY>() else {
            return hint;
        };
        let mut key = [known; MATCH];
        key[..HISTORY].copy_from_slice(history);
        let Some((strength, end)) = self.0[self.slot(&key)]
            .iter()
            .map(|&end| end as usize)
            .filter(|&end| Self::matches(prompt, &key, end))
            .map(|end| {
                let exact = |history: &[u32]| {
                    (end - 1)
                        .checked_sub(history.len())
                        .is_some_and(|start| prompt.get(start..end - 1) == Some(history))
                };
                let strength = if preceding
                    .last_chunk::<LONG_HISTORY>()
                    .is_some_and(|h| exact(h))
                {
                    LONG_HISTORY
                } else if preceding
                    .last_chunk::<WIDE_HISTORY>()
                    .is_some_and(|h| exact(h))
                {
                    WIDE_HISTORY
                } else {
                    HISTORY
                };
                (strength, end)
            })
            .max()
        else {
            return hint;
        };
        let allowed = match strength {
            LONG_HISTORY => depth,
            WIDE_HISTORY => medium_depth(depth),
            _ => depth.min(shallow),
        };
        hint.len = (prompt.len() - end).min(allowed).min(hint.tokens.len());
        hint.tokens[..hint.len].copy_from_slice(&prompt[end..end + hint.len]);
        hint
    }
}

pub(super) struct Generated {
    tokens: Box<[u32]>,
    ends: Box<[u32]>,
    len: usize,
}

impl Generated {
    pub(super) fn new() -> Self {
        Self {
            tokens: vec![0; GENERATED_HISTORY].into_boxed_slice(),
            ends: vec![0; GENERATED_HISTORY].into_boxed_slice(),
            len: 0,
        }
    }

    fn at(&self, position: usize) -> u32 {
        self.tokens[position % GENERATED_HISTORY]
    }

    fn slot(key: &[u32]) -> usize {
        bucket(key) % GENERATED_HISTORY
    }

    pub(super) fn record(&mut self, committed: impl IntoIterator<Item = u32>) {
        for token in committed {
            let position = self.len;
            self.tokens[position % GENERATED_HISTORY] = token;
            self.len += 1;
            // Index the match when its first successor has been committed.
            if position >= MATCH
                && let Ok(end) = u32::try_from(position)
            {
                let key: [u32; MATCH] = std::array::from_fn(|i| self.at(position - MATCH + i));
                self.ends[Self::slot(&key)] = end;
            }
        }
    }

    fn matches(&self, end: usize, key: &[u32]) -> bool {
        end.checked_sub(key.len()).is_some_and(|start| {
            start >= self.len.saturating_sub(GENERATED_HISTORY)
                && end <= self.len
                && key
                    .iter()
                    .enumerate()
                    .all(|(i, &token)| self.at(start + i) == token)
        })
    }

    pub(super) fn propose(
        &self,
        preceding: &[u32],
        known: u32,
        depth: usize,
        shallow: usize,
    ) -> Hint {
        let mut hint = Hint::default();
        let Some(history) = preceding.last_chunk::<HISTORY>() else {
            return hint;
        };
        let mut key = [known; MATCH];
        key[..HISTORY].copy_from_slice(history);
        let end = self.ends[Self::slot(&key)] as usize;
        if end >= self.len || !self.matches(end, &key) {
            return hint;
        }
        let allowed = matched_depth(preceding, depth, shallow, |history| {
            self.matches(end - 1, history)
        });
        hint.len = (self.len - end).min(allowed).min(hint.tokens.len());
        hint.from_generated = true;
        for i in 0..hint.len {
            hint.tokens[i] = self.at(end + i);
        }
        hint
    }
}

fn hash(tokens: &[u32]) -> u64 {
    let mut value = 0x517c_c1b7_2722_0a95u64;
    for &token in tokens {
        value = (value.rotate_left(11) ^ u64::from(token)).wrapping_mul(0x9e37_79b1_85eb_ca87);
    }
    value
}

fn bucket(tokens: &[u32]) -> usize {
    (hash(tokens) >> (64 - BUCKETS.trailing_zeros())) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queued_index_is_nonblocking_and_does_not_retain_cancelled_requests() {
        // Keep the queue at capacity without a racing consumer.
        let (sender, receiver) = sync_channel(1);
        let worker = IndexWorker {
            sender: Some(sender),
            thread: None,
            stop: Arc::new(AtomicBool::new(false)),
        };
        let prompt: PromptTokens = (0..48).collect();
        let held_prompt = prompt.downgrade();
        let index = worker.submit(&prompt, LONG_HISTORY + 1).unwrap();
        assert!(index.get().is_none());
        assert!(worker.submit(&prompt, LONG_HISTORY + 1).is_none());
        drop(prompt);
        assert!(held_prompt.upgrade().is_none());
        receiver.try_recv().unwrap().build();
        assert!(index.get().is_none());

        let new_prompt: PromptTokens = (100..148).collect();
        let reused_slot = worker.submit(&new_prompt, LONG_HISTORY + 1).unwrap();
        receiver.try_recv().unwrap().build();
        let built = reused_slot.get().unwrap();
        let hint = built.propose(&new_prompt, &new_prompt[..31], 131, 8, 2);
        assert_eq!(hint.tokens(8), &new_prompt[32..40]);
    }

    #[test]
    fn dropping_the_request_handle_cancels_the_queued_index() {
        let (sender, receiver) = sync_channel(1);
        let worker = IndexWorker {
            sender: Some(sender),
            thread: None,
            stop: Arc::new(AtomicBool::new(false)),
        };
        let prompt: PromptTokens = (0..48).collect();
        let cancelled = worker.submit(&prompt, LONG_HISTORY + 1).unwrap();
        let weak = Arc::downgrade(&cancelled);
        drop(cancelled);
        receiver.try_recv().unwrap().build();
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn lookup_uses_exact_suffix_and_only_available_tokens() {
        let prompt: Vec<u32> = (0..13).collect();
        let index = Index::new(&prompt, MATCH);
        assert_eq!(
            index.propose(&prompt, &prompt[..7], 7, 2, 2).tokens(2),
            [8, 9]
        );
        assert_eq!(
            index.propose(&prompt, &prompt[4..11], 11, 4, 4).tokens(4),
            [12]
        );
        assert!(
            index
                .propose(&prompt, &prompt[..7], 7, 0, 2)
                .tokens(4)
                .is_empty()
        );
        assert!(
            index
                .propose(&prompt, &prompt[..6], 7, 2, 2)
                .tokens(4)
                .is_empty()
        );
    }

    #[test]
    fn indexed_offset_alone_cannot_supply_a_proposal() {
        let prompt: Vec<u32> = (0..13).collect();
        let mut index = Index::new(&prompt, MATCH);
        let key = [0, 1, 2, 3, 4, 5, 6, 40];
        let slot = index.slot(&key);
        index.0[slot][0] = 8;
        assert!(
            index
                .propose(&prompt, &key[..7], 40, 2, 2)
                .tokens(4)
                .is_empty()
        );
    }

    #[test]
    fn distinct_colliding_suffixes_can_both_propose() {
        let prompt: Vec<u32> = (0..10).collect();
        let index = Index::new(&prompt, MATCH);
        assert_eq!(index.0.len(), 1);
        assert_eq!(
            index.propose(&prompt, &prompt[..7], 7, 2, 2).tokens(2),
            [8, 9]
        );
        assert_eq!(
            index.propose(&prompt, &prompt[1..8], 8, 2, 2).tokens(2),
            [9]
        );
    }

    #[test]
    fn repeated_exact_suffix_uses_the_latest_occurrence() {
        let prompt: Vec<u32> = (0..8).chain([40, 41]).chain(0..8).chain([60, 61]).collect();
        let index = Index::new(&prompt, MATCH);
        assert_eq!(
            index.propose(&prompt, &prompt[..7], 7, 2, 2).tokens(2),
            [60, 61]
        );
    }

    #[test]
    fn only_a_longer_exact_match_gets_a_wider_hint() {
        let prompt: Vec<u32> = (0..32).collect();
        let index = Index::new(&prompt, MATCH);
        let plan = |history: &[u32], available| index.propose(&prompt, history, 15, available, 2);
        assert_eq!(plan(&prompt[..15], 4).tokens(4), [16, 17, 18, 19]);
        assert_eq!(plan(&prompt[..15], 3).tokens(4), [16, 17, 18]);
        assert_eq!(plan(&prompt[8..15], 4).tokens(4), [16, 17]);
        let mut other = prompt[..15].to_vec();
        other[1] = 999;
        assert_eq!(plan(&other, 4).tokens(4), [16, 17]);
    }

    #[test]
    fn long_copy_bursts_stop_at_source_and_verifier_boundaries() {
        let words = (0..96).collect::<Vec<u32>>();
        let index = Index::new(&words, 32);
        let mut generated = Generated::new();
        generated.record(words.iter().copied());
        for (end, depth) in [(32, 32), (48, 16), (64, 31), (85, 32)] {
            let prior = &words[end - 32..end - 1];
            let next = &words[end..(end + depth).min(words.len())];
            let known = words[end - 1];
            assert_eq!(
                index.propose(&words, prior, known, depth, 2).tokens(depth),
                next
            );
            assert_eq!(
                generated.propose(prior, known, depth, 2).tokens(depth),
                next
            );
        }
    }

    #[test]
    fn copy_width_tracks_suffix_strength_and_available_space() {
        let words: Vec<u32> = (0..80).collect();
        let index = Index::new(&words, MATCH);
        let mut generated = Generated::new();
        generated.record(words.iter().copied());
        let check = |prior: &[u32], depth, expected: &[u32]| {
            assert_eq!(
                index.propose(&words, prior, 31, depth, 2).tokens(depth),
                expected
            );
            assert_eq!(
                generated.propose(prior, 31, depth, 2).tokens(depth),
                expected
            );
        };
        check(&words[..31], 8, &words[32..40]);
        check(&words[..31], 5, &words[32..37]);
        check(&words[16..31], 8, &words[32..36]);
        check(&words[24..31], 8, &words[32..34]);
        check(&words[..31], 32, &words[32..64]);
        check(&words[16..31], 32, &words[32..48]);
        check(&words[17..31], 32, &words[32..34]);
        check(&words[16..31], 15, &words[32..36]);
        check(&words[16..31], 16, &words[32..48]);
        let mut different = words[..31].to_vec();
        different[8] = u32::MAX;
        check(&different, 8, &words[32..36]);
    }

    #[test]
    fn older_long_match_survives_a_newer_short_match() {
        let prompt: Vec<u32> = (0..32)
            .chain(100..108)
            .chain(1_000..1_024)
            .chain(24..32)
            .chain(200..208)
            .collect();
        let short = Index::new(&prompt, MATCH);
        let rich = Index::new(&prompt, LONG_HISTORY + 1);
        assert_eq!(short.0.len(), rich.0.len());
        assert_eq!(
            short.propose(&prompt, &prompt[..31], 31, 8, 2).tokens(8),
            [200, 201]
        );
        assert_eq!(
            rich.propose(&prompt, &prompt[..31], 31, 8, 2).tokens(8),
            &prompt[32..40]
        );
        assert_eq!(
            rich.propose(&prompt, &prompt[..31], 31, 2, 2).tokens(2),
            [100, 101]
        );
        assert_eq!(
            rich.propose(&prompt, &prompt[24..31], 31, 8, 2).tokens(8),
            [200, 201]
        );
    }

    #[test]
    fn recent_occurrence_wins_when_the_long_context_is_identical() {
        let prompt: Vec<u32> = (0..32)
            .chain(100..108)
            .chain(0..32)
            .chain(200..208)
            .collect();
        let rich = Index::new(&prompt, LONG_HISTORY + 1);
        assert_eq!(
            rich.propose(&prompt, &prompt[..31], 31, 8, 2).tokens(8),
            &prompt[72..80]
        );
    }

    #[test]
    fn generated_lookup_needs_a_committed_successor() {
        let mut history = Generated::new();
        let words: Vec<u32> = (0..20).collect();
        history.record(words[..16].iter().copied());
        assert!(history.propose(&words[..15], 15, 4, 2).tokens(4).is_empty());
        history.record(words[16..].iter().copied());
        let hint = history.propose(&words[..15], 15, 4, 2);
        assert!(hint.is_generated());
        assert_eq!(hint.tokens(4), [16, 17, 18, 19]);
        assert_eq!(history.propose(&words[8..15], 15, 4, 2).tokens(4), [16, 17]);
        assert!(
            !Index::new(&words, MATCH)
                .propose(&words, &words[..15], 15, 4, 2)
                .is_generated()
        );
    }

    #[test]
    fn generated_lookup_rejects_expired_and_accepts_wrapped_matches() {
        let mut history = Generated::new();
        let words: Vec<u32> = (0..20).collect();
        history.record(words.iter().copied());
        history.record(std::iter::repeat_n(u32::MAX, GENERATED_HISTORY - 32));
        // This second copy straddles the end of the ring.
        history.record(words.iter().copied());
        assert_eq!(
            history.propose(&words[..15], 15, 4, 2).tokens(4),
            [16, 17, 18, 19]
        );

        let mut expired = Generated::new();
        expired.record(words.iter().copied());
        expired.record(std::iter::repeat_n(u32::MAX, GENERATED_HISTORY));
        let key = &words[8..16];
        expired.ends[Generated::slot(key)] = 16;
        assert!(expired.propose(&words[..15], 15, 4, 2).tokens(4).is_empty());
    }
}
