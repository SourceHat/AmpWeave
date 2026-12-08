use ampweave_core::{
    chat::TextBoundaries,
    scheduler::{PromptTokens, WeakPromptTokens},
};
use sha2::{Digest, Sha256};
use std::{collections::VecDeque, sync::Mutex};

const MIN_TEXT_BYTES: usize = 16 * 1024;
const MAX_HINTS: usize = 32;

#[derive(Default)]
pub(super) struct TextTokenMemo {
    hints: Mutex<VecDeque<Hint>>,
}

struct Hint {
    key: [u8; 32],
    scope: [u8; 32],
    tokens: WeakPromptTokens,
    anchors: Vec<Anchor>,
}

#[derive(Clone, Copy)]
struct Anchor {
    bytes: usize,
    tokens: usize,
    digest: [u8; 32],
}

#[derive(Default)]
pub(super) struct Reuse {
    pub exact: bool,
    pub prefix: usize,
}

fn digest(scope: [u8; 32], text: &str) -> [u8; 32] {
    Sha256::new()
        .chain_update(scope)
        .chain_update(text)
        .finalize()
        .into()
}

impl TextTokenMemo {
    pub(super) fn encode(
        &self,
        scope: [u8; 32],
        text: &str,
        boundaries: &TextBoundaries,
        encode: impl Fn(&str) -> anyhow::Result<Vec<u32>>,
    ) -> anyhow::Result<(PromptTokens, Reuse)> {
        if text.len() < MIN_TEXT_BYTES || !boundaries.deterministic() {
            return Ok((encode(text)?.into(), Reuse::default()));
        }
        let key = digest(scope, text);
        if let Ok(mut hints) = self.hints.lock()
            && let Some(i) = hints.iter().position(|hint| hint.key == key)
            && let Some(hint) = hints.remove(i)
            && let Some(tokens) = hint.tokens.upgrade()
        {
            hints.push_back(hint);
            return Ok((
                tokens,
                Reuse {
                    exact: true,
                    prefix: 0,
                },
            ));
        }

        let mut cuts = boundaries.late_cuts(text, MIN_TEXT_BYTES);
        let mut anchors = Vec::new();
        let mut count = Reuse::default();
        let mut at = 0;
        let mut ids = Vec::new();
        if !cuts.is_empty()
            && let Some((anchor, previous)) = self.match_prefix(scope, text, boundaries)
        {
            ids.extend_from_slice(&previous[..anchor.tokens]);
            count.prefix = anchor.tokens;
            at = anchor.bytes;
            anchors.push(anchor);
        }
        cuts.retain(|&cut| cut > at);
        for cut in cuts.into_iter().chain([text.len()]) {
            let piece = encode(&text[at..cut])?;
            if ids.is_empty() {
                ids = piece;
            } else {
                ids.reserve_exact(piece.len());
                ids.extend(piece);
            }
            if cut < text.len() {
                anchors.push(Anchor {
                    bytes: cut,
                    tokens: ids.len(),
                    digest: digest(scope, &text[..cut]),
                });
            }
            at = cut;
        }
        if anchors.len() > 2 {
            anchors.remove(0);
        }
        let tokens = PromptTokens::from(ids);
        if let Ok(mut hints) = self.hints.lock() {
            // Another tokenizer worker may have finished the same prompt.
            if let Some(existing) = hints
                .iter()
                .find_map(|hint| (hint.key == key).then(|| hint.tokens.upgrade()).flatten())
            {
                return Ok((existing, count));
            }
            hints.retain(|hint| hint.tokens.upgrade().is_some());
            if hints.len() == MAX_HINTS {
                hints.pop_front();
            }
            hints.push_back(Hint {
                key,
                scope,
                tokens: tokens.downgrade(),
                anchors,
            });
        }
        Ok((tokens, count))
    }

    fn match_prefix(
        &self,
        scope: [u8; 32],
        text: &str,
        boundaries: &TextBoundaries,
    ) -> Option<(Anchor, PromptTokens)> {
        let mut candidates = Vec::new();
        {
            let hints = self.hints.lock().ok()?;
            for hint in hints.iter().filter(|hint| hint.scope == scope) {
                if let Some(ids) = hint.tokens.upgrade() {
                    for anchor in &hint.anchors {
                        if text
                            .get(anchor.bytes..)
                            .is_some_and(|tail| boundaries.starts_at_boundary(tail))
                        {
                            candidates.push((*anchor, ids.clone()));
                        }
                    }
                }
            }
        }
        candidates.sort_unstable_by_key(|(anchor, _)| anchor.bytes);
        let mut matching = None;
        // Hash each byte once even when different requests saved cuts at different depths.
        let mut hash = Sha256::new().chain_update(scope);
        let mut end = 0;
        let mut key = [0; 32];
        for (anchor, tokens) in candidates {
            if end != anchor.bytes {
                hash.update(&text.as_bytes()[end..anchor.bytes]);
                key = hash.clone().finalize().into();
                end = anchor.bytes;
            }
            if key == anchor.digest {
                matching = Some((anchor, tokens));
            }
        }
        matching
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ampweave_core::chat::{ChatTokenizer, Message};
    use std::{hint::black_box, time::Instant};

    #[test]
    fn exact_text_hints_are_scoped_and_do_not_own_ids() -> anyhow::Result<()> {
        let cache = TextTokenMemo::default();
        let boundaries = TextBoundaries::default();
        let text = "x".repeat(MIN_TEXT_BYTES);
        let (first, hit) = cache.encode([1; 32], &text, &boundaries, |_| Ok(vec![1, 8, 4]))?;
        assert!(!hit.exact);
        let hint = first.downgrade();
        let (same, hit) = cache.encode([1; 32], &text, &boundaries, |_| unreachable!())?;
        assert!(hit.exact);
        assert_eq!(first.as_ptr(), same.as_ptr());
        let (isolated, hit) = cache.encode([2; 32], &text, &boundaries, |_| Ok(vec![6]))?;
        assert!(!hit.exact && hit.prefix == 0);
        assert_eq!(&*isolated, &[6]);
        let (extended, hit) =
            cache.encode([1; 32], &(text.clone() + "y"), &boundaries, |_| Ok(vec![9]))?;
        assert!(!hit.exact && hit.prefix == 0);
        assert_eq!(&*extended, &[9]);
        drop((first, same));
        assert!(hint.upgrade().is_none());
        assert!(
            !cache
                .encode([1; 32], &text, &boundaries, |_| Ok(vec![1, 8, 4]))?
                .1
                .exact
        );
        Ok(())
    }

    #[test]
    #[ignore = "CPU benchmark against an installed HY4 tokenizer"]
    fn long_text_tokenization_memo_benchmark() -> anyhow::Result<()> {
        let root = std::env::var_os("AMPWEAVE_TEST_HY4_TOKENIZER")
            .map(std::path::PathBuf::from)
            .ok_or_else(|| anyhow::anyhow!("set AMPWEAVE_TEST_HY4_TOKENIZER"))?;
        let tokenizer = ChatTokenizer::load_hy4(&root)?;
        let boundaries = tokenizer.text_boundaries();
        let document: String = (0..30_000)
            .map(|i| format!("Record {i:06}: an ordinary parcel was found near the bridge.\n"))
            .collect();
        let text = tokenizer.render(&[Message::text("user", document)], &[])?;
        let wanted = tokenizer.encode(&text)?;
        anyhow::ensure!(
            (300_000..524_288).contains(&wanted.len()),
            "unexpected fixture length"
        );
        let cache = TextTokenMemo::default();
        let (keep, hit) = cache.encode([1; 32], &text, boundaries, |s| tokenizer.encode(s))?;
        assert!(!hit.exact && &*keep == wanted.as_slice());
        let sample = |fresh| -> anyhow::Result<f64> {
            let start = Instant::now();
            if fresh {
                let (encoded, hit) =
                    cache.encode([1; 32], black_box(&text), boundaries, |_| unreachable!())?;
                assert!(hit.exact);
                black_box(encoded);
            } else {
                black_box(tokenizer.encode(black_box(&text))?);
            }
            Ok(start.elapsed().as_secs_f64() * 1e3)
        };
        let timings = (0..6)
            .map(|_| Ok([sample(false)?, sample(true)?, sample(false)?]))
            .collect::<anyhow::Result<Vec<_>>>()?;
        println!(
            "{}",
            serde_json::json!({"tokens":keep.len(),"bytes":text.len(),"samples_ms":timings})
        );
        Ok(())
    }

    #[test]
    #[ignore = "CPU benchmark against the installed HY4 and Inkling tokenizers"]
    fn long_chat_extension_reuses_only_verified_token_boundaries() -> anyhow::Result<()> {
        for (name, env, load) in [
            (
                "hy4",
                "AMPWEAVE_TEST_HY4_TOKENIZER",
                ChatTokenizer::load_hy4 as fn(&std::path::Path) -> _,
            ),
            (
                "inkling",
                "AMPWEAVE_TEST_INKLING_MODEL",
                ChatTokenizer::load_inkling,
            ),
        ] {
            let root = std::env::var_os(env)
                .map(std::path::PathBuf::from)
                .ok_or_else(|| anyhow::anyhow!("set {env}"))?;
            let tokenizer = load(&root)?;
            let boundaries = tokenizer.text_boundaries();
            let document: String = (0..30_000)
                .map(|i| format!("Record {i:06}: an ordinary parcel was found near the bridge.\n"))
                .collect();
            let mut history = vec![Message::text("user", document)];
            let base = tokenizer.render(&history, &[])?;
            history.push(Message::text("assistant", "I read the archive."));
            history.push(Message::text("user", "What was found near the bridge?"));
            let extended = tokenizer.render(&history, &[])?;
            let cache = TextTokenMemo::default();
            let fetch =
                |scope, text: &str| cache.encode(scope, text, boundaries, |s| tokenizer.encode(s));
            let (saved, state) = fetch([1; 32], &base)?;
            assert!(state.prefix == 0 && &*saved == tokenizer.encode(&base)?.as_slice());
            let wanted = tokenizer.encode(&extended)?;
            let (encoded, reuse) = fetch([1; 32], &extended)?;
            anyhow::ensure!(
                reuse.prefix >= saved.len().saturating_sub(64) && reuse.prefix > 300_000,
                "{name} did not find a long boundary: {}",
                reuse.prefix
            );
            assert!(&*encoded == wanted.as_slice());
            drop(encoded);
            let (isolated, scope) = fetch([2; 32], &extended)?;
            assert!(scope.prefix == 0 && !scope.exact && &*isolated == wanted.as_slice());
            drop(isolated);
            let sample = |warm| -> anyhow::Result<f64> {
                let start = Instant::now();
                if warm {
                    let (ids, state) = fetch([1; 32], black_box(&extended))?;
                    assert_eq!(state.prefix, reuse.prefix);
                    black_box(ids);
                } else {
                    black_box(tokenizer.encode(black_box(&extended))?);
                }
                Ok(start.elapsed().as_secs_f64() * 1e3)
            };
            let timings = (0..6)
                .map(|_| Ok([sample(false)?, sample(true)?, sample(false)?]))
                .collect::<anyhow::Result<Vec<_>>>()?;
            println!(
                "{}",
                serde_json::json!({"model":name,"tokens":wanted.len(),"reused":reuse.prefix,
                "samples_ms":timings})
            );
        }
        Ok(())
    }
}
