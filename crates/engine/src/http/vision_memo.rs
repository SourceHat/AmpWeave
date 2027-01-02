//! Chat clients replay image history on every turn. Cache only the CPU
//! tower's output. The decoder still checks its own scope and image positions.
use ampweave_core::{ampweave::vision::ImageInput, vision_cpu::Encoder};
use std::{collections::VecDeque, mem::size_of_val, sync::Mutex};

const MAX_BYTES: usize = 64 << 20;
const MAX_ENTRIES: usize = 16;

#[derive(PartialEq, Eq)]
struct Key {
    scope: [u8; 32],
    digest: [u8; 32],
    layout: [usize; 4],
}

impl Key {
    fn new(scope: [u8; 32], image: &ImageInput) -> Self {
        Self {
            scope,
            digest: image.digest,
            layout: [
                image.patch_rows,
                image.patch_cols,
                image.tokens,
                image.first_token,
            ],
        }
    }
}

#[derive(Default)]
pub(super) struct VisionMemo(Mutex<VecDeque<(Key, Box<[u16]>)>>);

impl VisionMemo {
    pub(super) fn restore(
        &self,
        scope: [u8; 32],
        image: &mut ImageInput,
        check: &(dyn Fn() -> anyhow::Result<()> + Sync),
    ) -> anyhow::Result<bool> {
        check()?;
        let key = Key::new(scope, image);
        if let Ok(mut entries) = self.0.lock()
            && let Some(i) = entries.iter().position(|(k, _)| k == &key)
            && let Some(entry) = entries.remove(i)
        {
            image.embeddings = Some(entry.1.to_vec());
            image.patches = Vec::new();
            entries.push_back(entry);
            return Ok(true);
        }
        Ok(false)
    }

    // The HTTP image worker serializes CPU projections per server.
    // Never hold this lock across inference or a cancellation check.
    pub(super) fn project(
        &self,
        scope: [u8; 32],
        image: &mut ImageInput,
        encoder: &Encoder,
        check: &(dyn Fn() -> anyhow::Result<()> + Sync),
    ) -> anyhow::Result<()> {
        check()?;
        let key = Key::new(scope, image);
        encoder.encode_checked(std::slice::from_mut(image), check)?;
        check()?;
        if let Some(values) = image.embeddings.as_deref() {
            self.insert(key, values, MAX_BYTES);
        }
        Ok(())
    }

    #[cfg(test)]
    fn replay(
        &self,
        scope: [u8; 32],
        image: &mut ImageInput,
        encoder: &Encoder,
        check: &(dyn Fn() -> anyhow::Result<()> + Sync),
    ) -> anyhow::Result<bool> {
        if self.restore(scope, image, check)? {
            return Ok(true);
        }
        self.project(scope, image, encoder, check)?;
        Ok(false)
    }

    fn insert(&self, key: Key, values: &[u16], limit: usize) {
        if !values.is_empty()
            && size_of_val(values) <= limit
            && let Ok(mut entries) = self.0.lock()
        {
            let mut bytes = entries
                .iter()
                .map(|(_, v)| size_of_val(&**v))
                .sum::<usize>();
            while entries.len() >= MAX_ENTRIES || bytes + size_of_val(values) > limit {
                let Some((_, old)) = entries.pop_front() else {
                    break;
                };
                bytes -= size_of_val(&*old);
            }
            entries.push_back((key, values.into()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ampweave_core::vision_cpu::Tower;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering::Relaxed},
    };

    struct Counting(Arc<AtomicUsize>);
    impl Tower for Counting {
        fn project(&self, image: &ImageInput) -> anyhow::Result<Vec<u16>> {
            self.0.fetch_add(1, Relaxed);
            anyhow::ensure!(!image.patches.is_empty(), "bad image");
            Ok(vec![image.patches[0], 3, 5])
        }
    }

    fn input(n: u8) -> ImageInput {
        ImageInput {
            digest: [n; 32],
            patches: vec![n.into()],
            embeddings: None,
            tokens: 1,
            patch_rows: 2,
            patch_cols: 2,
            first_token: 100,
        }
    }

    #[test]
    fn replay_longer_than_lru_preserves_hits_and_decoder_order() -> anyhow::Result<()> {
        let cache = VisionMemo::default();
        let calls = Arc::new(AtomicUsize::new(0));
        let encoder = Encoder::new(Counting(calls.clone()), 1)?;
        for expected in [0, MAX_ENTRIES, MAX_ENTRIES] {
            let mut history: Vec<_> = (0..=MAX_ENTRIES)
                .map(|i| ImageInput {
                    first_token: 100 + i,
                    ..input(i as u8)
                })
                .collect();
            let mut hits = 0;
            for image in &mut history {
                hits += usize::from(cache.restore([0; 32], image, &|| Ok(()))?);
            }
            for image in history.iter_mut().filter(|i| i.embeddings.is_none()) {
                cache.project([0; 32], image, &encoder, &|| Ok(()))?;
            }
            assert_eq!(hits, expected);
            for (i, image) in history.iter().enumerate() {
                assert_eq!(image.first_token, 100 + i);
                assert_eq!(
                    image.embeddings.as_deref(),
                    Some([i as u16, 3, 5].as_slice())
                );
            }
        }
        assert_eq!(calls.load(Relaxed), MAX_ENTRIES + 3);
        Ok(())
    }

    #[test]
    fn byte_limit_evicts_lru_and_rejects_oversize_without_flushing() -> anyhow::Result<()> {
        let cache = VisionMemo::default();
        let encoder = Encoder::new(Counting(Arc::default()), 1)?;
        let key = |n| Key::new([1; 32], &input(n));
        cache.insert(key(1), &[1; 3], 12);
        cache.insert(key(2), &[2; 3], 12);
        assert!(cache.replay([1; 32], &mut input(1), &encoder, &|| Ok(()))?);
        cache.insert(key(3), &[3; 3], 12);
        cache.insert(key(4), &[4; 7], 12);
        let entries = cache.0.lock().unwrap();
        assert_eq!(entries.len(), 2);
        assert!(entries[0].0 == key(1) && entries[1].0 == key(3));
        Ok(())
    }

    #[test]
    fn cancelled_projection_is_not_published() -> anyhow::Result<()> {
        let cache = VisionMemo::default();
        let calls = Arc::new(AtomicUsize::new(0));
        let encoder = Encoder::new(Counting(calls.clone()), 1)?;
        let check = || {
            anyhow::ensure!(calls.load(Relaxed) == 0, "cancelled after projection");
            Ok(())
        };
        assert!(
            cache
                .replay([0; 32], &mut input(1), &encoder, &check)
                .is_err()
        );
        assert!(!cache.replay([0; 32], &mut input(1), &encoder, &|| Ok(()))?);
        assert_eq!(calls.load(Relaxed), 2);
        Ok(())
    }

    #[test]
    fn replay_uses_only_successful_matching_projections() -> anyhow::Result<()> {
        let cache = VisionMemo::default();
        let calls = Arc::new(AtomicUsize::new(0));
        let encoder = Encoder::new(Counting(calls.clone()), 1)?;
        let encode =
            |scope, image: &mut ImageInput| cache.replay([scope; 32], image, &encoder, &|| Ok(()));
        let mut bad = input(1);
        bad.patches.clear();
        assert!(encode(0, &mut bad).is_err());
        let mut first = input(1);
        assert!(!encode(0, &mut first)?);
        let mut again = input(1);
        assert!(encode(0, &mut again)?);
        assert!(again.patches.is_empty());
        assert_eq!(again.embeddings, first.embeddings);
        assert_eq!(calls.load(Relaxed), 2);
        assert!(!encode(1, &mut input(1))?);
        assert!(!encode(0, &mut input(2))?);
        let mut moved = input(1);
        moved.first_token += 1;
        assert!(!encode(0, &mut moved)?);
        let mut resized = input(1);
        resized.patch_cols += 2;
        assert!(!encode(0, &mut resized)?);
        assert!(
            cache
                .replay([0; 32], &mut input(1), &encoder, &|| anyhow::bail!(
                    "cancelled"
                ))
                .is_err()
        );
        assert_eq!(calls.load(Relaxed), 6);
        for n in 10..(10 + MAX_ENTRIES as u8) {
            assert!(!encode(0, &mut input(n))?);
        }
        assert!(!encode(0, &mut input(1))?);
        assert_eq!(cache.0.lock().unwrap().len(), MAX_ENTRIES);
        Ok(())
    }
}
