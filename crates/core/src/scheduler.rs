use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeMap, VecDeque},
    sync::Arc,
    time::{Duration, Instant},
};

pub type RequestId = u64;

pub enum ScoreRow {
    Logits(Vec<f32>),
    Greedy(u32),
}

pub const MAX_QUEUE: usize = 32;
pub const QUEUE_LIMIT: Duration = Duration::from_secs(30);

fn matching_prefix_pages(prompt: &[u32], cached: &[u32], page: usize) -> usize {
    // A block contains only complete pages for both supported page sizes.
    const BLOCK: usize = 1024;
    let matched = prompt
        .chunks_exact(BLOCK)
        .zip(cached.chunks_exact(BLOCK))
        .take_while(|(a, b)| a == b)
        .count()
        * BLOCK;
    matched / page
        + prompt[matched..]
            .chunks_exact(page)
            .zip(cached[matched..].chunks_exact(page))
            .take_while(|(a, b)| a == b)
            .count()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Page {
    index: u32,
    generation: u64,
}

#[derive(Default)]
struct Ownership {
    generation: u64,
    live: u32,
    cached: u32,
}

struct Pool {
    pages: Vec<Ownership>,
    free: Vec<u32>,
    live_pages: usize,
}

pub struct KvPageCounts {
    pub live: usize,
    pub idle_cached: usize,
    pub free: usize,
}

impl Pool {
    fn new(n: usize) -> Self {
        Self {
            pages: (0..n).map(|_| Ownership::default()).collect(),
            free: (0..n as u32).rev().collect(),
            live_pages: 0,
        }
    }

    fn take(&mut self) -> Page {
        let index = self.free.pop().expect("admission reserves all pages");
        let page = &mut self.pages[index as usize];
        assert_eq!(page.live + page.cached, 0);
        page.live = 1;
        self.live_pages += 1;
        page.generation += 1;
        Page {
            index,
            generation: page.generation,
        }
    }

    fn get(&self, page: Page) -> &Ownership {
        let slot = &self.pages[page.index as usize];
        assert_eq!(slot.generation, page.generation);
        slot
    }

    fn can_reserve(&self, needed: usize) -> bool {
        needed <= self.pages.len() - self.live_pages
    }

    fn page_counts(&self) -> KvPageCounts {
        KvPageCounts {
            live: self.live_pages,
            idle_cached: self.pages.len() - self.live_pages - self.free.len(),
            free: self.free.len(),
        }
    }

    fn retain(&mut self, page: Page, cache: bool) {
        self.get(page);
        let entry = &mut self.pages[page.index as usize];
        if cache {
            entry.cached += 1;
        } else {
            if entry.live == 0 {
                self.live_pages += 1;
            }
            entry.live += 1;
        }
    }

    fn release(&mut self, page: Page, cache: bool) {
        self.get(page);
        let entry = &mut self.pages[page.index as usize];
        if cache {
            entry.cached -= 1;
        } else {
            entry.live -= 1;
            if entry.live == 0 {
                self.live_pages -= 1;
            }
        }
        if entry.cached + entry.live == 0 {
            self.free.push(page.index);
        }
    }
}

pub struct Pending {
    pub id: RequestId,
    pub prompt: Arc<[u32]>,
    pub max_output: u32,
    pub scope: [u8; 32],
    pub received: Instant,
}

struct Prefix {
    scope: [u8; 32],
    tokens: Vec<u32>,
    pages: Vec<Page>,
}

struct Slot {
    request: Pending,
    pages: Vec<Page>,
    cursor: usize,
    next: Option<u32>,
    generated: u32,
    awaiting_logits: bool,
    cancelled: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reject {
    Context,
    Pool,
    Queue,
    Shutdown,
    Duplicate,
}

#[derive(Debug)]
pub struct Admission {
    pub id: RequestId,
    pub cached_tokens: usize,
}

#[derive(Debug)]
pub struct Work {
    pub id: RequestId,
    pub start_pos: usize,
    pub tokens: Vec<u32>,
    pub pages: Vec<u32>,
    pub logits: bool,
    pub prefill: bool,
}

pub struct Turn {
    pub expired: Vec<RequestId>,
    pub admitted: Vec<Admission>,
    pub batch: Option<Batch>,
}

#[derive(Debug)]
pub struct Batch {
    pub epoch: u64,
    pub items: Vec<Work>,
}

pub struct Scheduler {
    page_size: usize,
    slots: usize,
    context: usize,
    idle_chunk: usize,
    mixed_chunk: usize,
    pool: Pool,
    waiting: VecDeque<Pending>,
    live: BTreeMap<RequestId, Slot>,
    prefixes: VecDeque<Prefix>,
    in_flight: Option<u64>,
    epoch: u64,
    draining: bool,
}

impl Scheduler {
    pub fn new(page_size: usize, kv_tokens: usize, slots: usize, context: usize) -> Result<Self> {
        ensure!(
            matches!(page_size, 16 | 256)
                && kv_tokens > 0
                && kv_tokens.is_multiple_of(page_size)
                && kv_tokens / page_size <= 4096
                && (1..=4).contains(&slots)
                && (1..=32768).contains(&context)
                && context <= kv_tokens,
            "invalid scheduler budget"
        );
        Ok(Self {
            page_size,
            slots,
            context,
            idle_chunk: 512,
            mixed_chunk: 256,
            pool: Pool::new(kv_tokens / page_size),
            live: BTreeMap::new(),
            waiting: VecDeque::new(),
            prefixes: VecDeque::new(),
            in_flight: None,
            epoch: 0,
            draining: false,
        })
    }

    pub fn set_chunks(&mut self, idle: usize, mixed: usize) -> Result<()> {
        ensure!(
            [128, 256, 512, 896, 1024].contains(&idle)
                && [128, 256, 512, 896, 1024].contains(&mixed),
            "unsupported prefill chunk"
        );
        self.idle_chunk = idle;
        self.mixed_chunk = mixed;
        Ok(())
    }

    pub fn submit(&mut self, req: Pending) -> std::result::Result<(), Reject> {
        if self.draining {
            return Err(Reject::Shutdown);
        }
        let (p, o) = (req.prompt.len(), req.max_output as usize);
        let total = p.checked_add(o).ok_or(Reject::Context)?;
        if p == 0 || o == 0 || total > self.context {
            return Err(Reject::Context);
        }
        if total.div_ceil(self.page_size) > self.pool.pages.len() {
            return Err(Reject::Pool);
        }
        if self.waiting.len() >= MAX_QUEUE {
            return Err(Reject::Queue);
        }
        if self.live.contains_key(&req.id) || self.waiting.iter().any(|q| q.id == req.id) {
            return Err(Reject::Duplicate);
        }
        self.waiting.push_back(req);
        Ok(())
    }

    pub fn count(&self) -> (usize, usize, usize) {
        (self.waiting.len(), self.live.len(), self.pool.free.len())
    }

    pub fn kv_page_counts(&self) -> KvPageCounts {
        self.pool.page_counts()
    }

    fn remove_prefix(&mut self, index: usize) {
        for page in self.prefixes.remove(index).expect("prefix exists").pages {
            self.pool.release(page, true);
        }
    }

    fn evict_idle_tail(&mut self, needed: usize) -> bool {
        let Some(index) = self.prefixes.iter().position(|item| {
            item.pages
                .last()
                .is_some_and(|&p| self.pool.get(p).live == 0)
        }) else {
            return false;
        };
        let prefix = &mut self.prefixes[index];
        // A live request may own the head while the suffix is safe to reclaim.
        while self.pool.free.len() < needed {
            let Some(&page) = prefix.pages.last() else {
                break;
            };
            if self.pool.get(page).live != 0 {
                break;
            }
            prefix.pages.pop();
            self.pool.release(page, true);
        }
        if prefix.pages.is_empty() {
            self.prefixes.remove(index);
        } else {
            prefix.tokens.truncate(prefix.pages.len() * self.page_size);
            if prefix.tokens.capacity() / 2 > prefix.tokens.len() {
                prefix.tokens.shrink_to_fit();
            }
        }
        true
    }

    fn admit(&mut self) -> Vec<Admission> {
        let mut admitted = Vec::new();
        while self.live.len() < self.slots {
            let Some(req) = self.waiting.front() else {
                break;
            };
            // The last prompt token must run to produce the first output logits.
            let last = req.prompt.len() - 1;
            let first = req.prompt[0];
            let hit = self
                .prefixes
                .iter()
                .enumerate()
                .filter(|(_, p)| p.scope == req.scope && p.tokens.first() == Some(&first))
                .filter_map(|(index, p)| {
                    let n = matching_prefix_pages(&req.prompt[..last], &p.tokens, self.page_size);
                    (n > 0).then_some((n, index))
                })
                .max();
            let mut pages = hit.map_or_else(Vec::new, |(n, index)| {
                self.prefixes[index].pages[..n].to_vec()
            });
            for &page in &pages {
                self.pool.retain(page, false);
            }
            let needed =
                (req.prompt.len() + req.max_output as usize).div_ceil(self.page_size) - pages.len();
            // A retry cannot create capacity while these pages still have live owners.
            // Avoid trimming prefixes if even every idle page would be insufficient.
            if self.pool.can_reserve(needed) {
                if let Some((_, index)) = hit {
                    let prefix = self.prefixes.remove(index).expect("prefix exists");
                    self.prefixes.push_back(prefix);
                }
                while self.pool.free.len() < needed && self.evict_idle_tail(needed) {}
            }
            if self.pool.free.len() < needed {
                for page in pages {
                    self.pool.release(page, false);
                }
                break;
            }
            let cached_tokens = pages.len() * self.page_size;
            pages.extend((0..needed).map(|_| self.pool.take()));
            let request = self.waiting.pop_front().expect("queue front exists");
            let id = request.id;
            self.live.insert(
                id,
                Slot {
                    request,
                    pages,
                    cursor: cached_tokens,
                    next: None,
                    generated: 0,
                    awaiting_logits: false,
                    cancelled: false,
                },
            );
            admitted.push(Admission { id, cached_tokens });
        }
        admitted
    }

    pub fn next_turn(&mut self, now: Instant) -> Result<Turn> {
        ensure!(
            self.in_flight.is_none(),
            "previous CUDA batch has not completed"
        );
        let mut expired = Vec::new();
        self.waiting.retain(|req| {
            let ok = now.saturating_duration_since(req.received) < QUEUE_LIMIT;
            if !ok {
                expired.push(req.id);
            }
            ok
        });
        let admitted = self.admit();
        let make = |slot: &Slot, tokens: Vec<u32>, prefill: bool| {
            let end = slot.cursor + tokens.len();
            Work {
                id: slot.request.id,
                start_pos: slot.cursor,
                tokens,
                logits: !prefill || end == slot.request.prompt.len(),
                prefill,
                pages: slot.pages[..end.div_ceil(self.page_size)]
                    .iter()
                    .map(|p| p.index)
                    .collect(),
            }
        };
        let mut items = self
            .live
            .values()
            .filter_map(|req| req.next.map(|t| make(req, vec![t], false)))
            .collect::<Vec<_>>();
        let chunk = if items.is_empty() {
            self.idle_chunk
        } else {
            self.mixed_chunk
        };
        if let Some(slot) = self
            .live
            .values()
            .filter(|s| s.cursor < s.request.prompt.len())
            .min_by_key(|s| (s.request.received, s.request.id))
        {
            let end = (slot.cursor + chunk).min(slot.request.prompt.len());
            items.push(make(
                slot,
                slot.request.prompt[slot.cursor..end].to_vec(),
                true,
            ));
        }
        if items.is_empty() {
            return Ok(Turn {
                expired,
                admitted,
                batch: None,
            });
        }
        self.epoch = self.epoch.checked_add(1).context("batch epoch overflow")?;
        self.in_flight = Some(self.epoch);
        Ok(Turn {
            expired,
            admitted,
            batch: Some(Batch {
                epoch: self.epoch,
                items,
            }),
        })
    }

    /// The caller must have completed the entire batch on the owner stream.
    pub fn completed(&mut self, batch: Batch) -> Result<Vec<RequestId>> {
        ensure!(
            self.in_flight == Some(batch.epoch),
            "wrong CUDA completion epoch"
        );
        self.in_flight = None;
        let mut retire = Vec::new();
        let mut prefixes = Vec::new();
        for item in batch.items {
            let slot = self
                .live
                .get_mut(&item.id)
                .context("unknown completed request")?;
            ensure!(slot.cursor == item.start_pos, "completion cursor mismatch");
            if slot.cancelled {
                retire.push(item.id);
                continue;
            }
            slot.cursor += item.tokens.len();
            slot.next = None;
            slot.awaiting_logits = item.logits;
            if item.prefill && item.logits {
                let n = slot.cursor / self.page_size;
                if n > 0 {
                    prefixes.push(Prefix {
                        scope: slot.request.scope,
                        tokens: slot.request.prompt[..n * self.page_size].to_vec(),
                        pages: slot.pages[..n].to_vec(),
                    });
                }
            }
        }
        for p in prefixes {
            if let Some(i) = self
                .prefixes
                .iter()
                .position(|old| old.scope == p.scope && old.tokens == p.tokens)
            {
                self.remove_prefix(i);
            }
            while self.prefixes.len() >= self.pool.pages.len() {
                self.remove_prefix(0);
            }
            for &page in &p.pages {
                self.pool.retain(page, true);
            }
            self.prefixes.push_back(p);
        }
        for &id in &retire {
            self.finish(id);
        }
        // A disconnected request that did not have work in this batch can also retire now.
        let others = self
            .live
            .values()
            .filter(|s| s.cancelled)
            .map(|s| s.request.id)
            .collect::<Vec<_>>();
        for id in others {
            self.finish(id);
            retire.push(id);
        }
        Ok(retire)
    }

    pub fn next_token(&mut self, id: RequestId, token: u32) -> Result<()> {
        ensure!(
            self.in_flight.is_none(),
            "cannot update a request while CUDA is using it"
        );
        let slot = self.live.get_mut(&id).context("unknown decoding request")?;
        ensure!(
            slot.awaiting_logits && slot.generated + 1 < slot.request.max_output,
            "request is not awaiting a further decode step"
        );
        slot.generated += 1;
        slot.awaiting_logits = false;
        slot.next = Some(token);
        Ok(())
    }

    pub fn finish(&mut self, id: RequestId) {
        if let Some(slot) = self.live.get_mut(&id)
            && self.in_flight.is_some()
        {
            slot.cancelled = true;
            return;
        }
        if let Some(slot) = self.live.remove(&id) {
            for page in slot.pages {
                self.pool.release(page, false);
            }
        } else if let Some(index) = self.waiting.iter().position(|req| req.id == id) {
            self.waiting.remove(index);
        }
    }

    pub fn shutdown(&mut self) -> Vec<RequestId> {
        self.draining = true;
        self.waiting.drain(..).map(|req| req.id).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_comparison_never_reuses_a_partial_or_different_page() {
        let prompt: Vec<u32> = (0..2304).collect();
        for page in [16, 256] {
            assert_eq!(matching_prefix_pages(&[], &prompt, page), 0);
            assert_eq!(
                matching_prefix_pages(&prompt[..1025], &prompt, page),
                1024 / page
            );
            for i in [0, page - 1, page, page + 1, 1023, 1024, 1025] {
                let mut cached = prompt.clone();
                cached[i] = u32::MAX;
                assert_eq!(matching_prefix_pages(&prompt, &cached, page), i / page);
            }
        }
    }

    fn request(id: RequestId, n: usize, output: u32, scope: u8, at: Instant) -> Pending {
        Pending {
            id,
            prompt: (0..n as u32).collect(),
            max_output: output,
            scope: [scope; 32],
            received: at,
        }
    }

    #[test]
    fn reservation_pressure_counts_physical_pages_once() {
        let mut pool = Pool::new(3);
        let shared = pool.take();
        let exclusive = pool.take();
        pool.retain(shared, true);
        pool.retain(shared, true);
        pool.retain(shared, false);

        let KvPageCounts {
            live,
            idle_cached,
            free,
        } = pool.page_counts();
        assert_eq!((live, idle_cached, free), (2, 0, 1));
        assert!(!pool.can_reserve(2));
        pool.release(shared, false);
        assert!(!pool.can_reserve(2));

        pool.release(shared, false);
        let KvPageCounts {
            live,
            idle_cached,
            free,
        } = pool.page_counts();
        assert_eq!((live, idle_cached, free), (1, 1, 1));
        assert!(pool.can_reserve(2));
        assert!(!pool.can_reserve(3));

        pool.retain(shared, false);
        assert!(!pool.can_reserve(2));
        pool.release(shared, true);
        pool.release(shared, true);
        assert_eq!(pool.page_counts().live, 2);
        pool.release(shared, false);
        pool.release(exclusive, false);
        assert_eq!(pool.page_counts().free, 3);
        assert!(pool.can_reserve(3));
    }

    #[test]
    fn cancellation_never_frees_an_in_flight_page() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new(16, 64, 1, 64)?;
        s.submit(request(1, 31, 1, 0, now)).unwrap();
        let b = s.next_turn(now)?.batch.unwrap();
        s.finish(1);
        assert_eq!(s.count(), (0, 1, 2));
        assert!(s.next_turn(now).is_err());
        assert_eq!(s.completed(b)?, [1]);
        assert_eq!(s.count(), (0, 0, 4));
        Ok(())
    }

    #[test]
    fn reuses_complete_pages_and_separates_auth_namespaces() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new(16, 128, 2, 64)?;
        s.submit(request(1, 33, 4, 0, now)).unwrap();
        let b = s.next_turn(now)?.batch.unwrap();
        let old = b.items[0].pages.clone();
        s.completed(b)?;
        s.next_token(1, 5)?;
        s.submit(request(2, 33, 4, 0, now)).unwrap();
        let turn = s.next_turn(now)?;
        assert_eq!(turn.admitted[0].cached_tokens, 32);
        let b = turn.batch.unwrap();
        assert_eq!(b.items.len(), 2);
        assert_eq!(&b.items[1].pages[..2], &old[..2]);
        assert_ne!(b.items[1].pages[2], old[2]);
        s.completed(b)?;
        s.finish(1);
        s.finish(2);
        s.submit(request(3, 33, 4, 1, now)).unwrap();
        assert_eq!(s.next_turn(now)?.admitted[0].cached_tokens, 0);
        Ok(())
    }

    #[test]
    fn enforces_context_slots_wait_deadline_and_eviction() -> Result<()> {
        let at = Instant::now();
        let mut s = Scheduler::new(16, 64, 2, 64)?;
        assert_eq!(s.submit(request(0, 64, 1, 0, at)), Err(Reject::Context));
        s.submit(request(1, 49, 1, 0, at)).unwrap();
        s.submit(request(2, 16, 1, 1, at)).unwrap();
        let turn = s.next_turn(at)?;
        assert_eq!(turn.admitted.len(), 1);
        s.completed(turn.batch.unwrap())?;
        s.finish(1);
        let turn = s.next_turn(at)?;
        assert_eq!(turn.admitted[0].id, 2);
        assert_eq!(s.count(), (0, 1, 0));
        assert_eq!(s.prefixes[0].pages.len(), 2);
        s.completed(turn.batch.unwrap())?;
        s.finish(2);
        s.submit(request(4, 16, 2, 0, at)).unwrap();
        assert_eq!(s.next_turn(at + QUEUE_LIMIT)?.expired, [4]);
        Ok(())
    }

    #[test]
    fn reclaims_an_idle_tail_while_reusing_the_prefix_head() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new(16, 112, 2, 112)?;
        s.submit(request(1, 96, 1, 0, now)).unwrap();
        let batch = s.next_turn(now)?.batch.unwrap();
        let original = batch.items[0].pages.clone();
        s.completed(batch)?;
        s.finish(1);

        let mut branch = request(2, 48, 1, 0, now);
        branch.prompt = (0..16).chain(1000..1032).collect();
        s.submit(branch).unwrap();
        let turn = s.next_turn(now)?;
        assert_eq!(turn.admitted[0].cached_tokens, 16);
        let batch = turn.batch.unwrap();
        assert_eq!(batch.items[0].pages[0], original[0]);
        assert!(
            batch.items[0].pages[1..]
                .iter()
                .all(|page| !original[..4].contains(page))
        );
        s.completed(batch)?;
        s.finish(2);

        s.submit(request(3, 65, 1, 0, now)).unwrap();
        let turn = s.next_turn(now)?;
        assert_eq!(turn.admitted[0].cached_tokens, 64);
        assert_eq!(&turn.batch.unwrap().items[0].pages[..4], &original[..4]);
        Ok(())
    }

    #[test]
    fn a_request_that_cannot_fit_does_not_evict_a_returning_prefix() -> Result<()> {
        let now = Instant::now();
        let mut s = Scheduler::new(16, 128, 2, 128)?;
        s.submit(request(1, 32, 1, 0, now)).unwrap();
        let primer = s.next_turn(now)?.batch.unwrap();
        s.completed(primer)?;
        s.finish(1);

        s.submit(request(2, 64, 1, 1, now)).unwrap();
        let active = s.next_turn(now)?.batch.unwrap();
        s.completed(active)?;
        s.submit(request(3, 64, 1, 2, now)).unwrap();
        let blocked = s.next_turn(now)?;
        assert!(blocked.admitted.is_empty() && blocked.batch.is_none());
        s.finish(3);

        s.submit(request(4, 33, 1, 0, now)).unwrap();
        let returning = s.next_turn(now)?;
        assert_eq!(returning.admitted[0].cached_tokens, 32);
        Ok(())
    }
}
