use std::sync::Arc;

#[derive(Clone, Default)]
pub struct StopFilter {
    patterns: Vec<Pattern>,
    pending: String,
    head: usize,
}

struct Needle {
    needle: String,
    fallback: Vec<usize>,
}

#[derive(Clone)]
struct Pattern {
    spec: Arc<Needle>,
    matched: usize,
}

impl Pattern {
    fn new(needle: String) -> Self {
        let bytes = needle.as_bytes();
        let mut fallback = vec![0; bytes.len()];
        for i in 1..bytes.len() {
            let mut n = fallback[i - 1];
            while n != 0 && bytes[i] != bytes[n] {
                n = fallback[n - 1];
            }
            fallback[i] = n + usize::from(bytes[i] == bytes[n]);
        }
        Self {
            spec: Arc::new(Needle { needle, fallback }),
            matched: 0,
        }
    }

    fn first_end(&mut self, piece: &str) -> Option<usize> {
        let needle = self.spec.needle.as_bytes();
        let mut n = self.matched;
        for (i, &byte) in piece.as_bytes().iter().enumerate() {
            while n != 0 && byte != needle[n] {
                n = self.spec.fallback[n - 1];
            }
            if byte == needle[n] {
                n += 1;
                if n == needle.len() {
                    return Some(i + 1);
                }
            }
        }
        self.matched = n;
        None
    }
}

impl StopFilter {
    pub fn new(stops: Vec<String>) -> Self {
        Self {
            patterns: stops
                .into_iter()
                .filter(|s| !s.is_empty())
                .map(Pattern::new)
                .collect(),
            ..Self::default()
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.patterns.is_empty()
    }

    pub fn push(&mut self, piece: &str) -> (String, bool) {
        if self.is_empty() {
            return (piece.to_owned(), false);
        }
        let held = self.pending.len() - self.head;
        let mut earliest = None::<usize>;
        let mut hold = 0;
        for pattern in &mut self.patterns {
            if let Some(end) = pattern.first_end(piece) {
                let at = held + end - pattern.spec.needle.len();
                earliest = Some(earliest.map_or(at, |prev| prev.min(at)));
                if at == 0 {
                    break;
                }
            } else {
                hold = hold.max(pattern.matched);
            }
        }
        if let Some(at) = earliest {
            let mut text = self.finish();
            if at <= held {
                text.truncate(at);
            } else {
                text.push_str(&piece[..at - held]);
            }
            return (text, true);
        }

        if held == 0 {
            let at = piece.len() - hold;
            self.pending.push_str(&piece[at..]);
            return (piece[..at].to_owned(), false);
        }

        self.pending.push_str(piece);
        if hold == 0 {
            return (self.take_pending(), false);
        }
        // Each held prefix begins with a complete UTF-8 leading byte, so this cut
        // is a character boundary. Compact only after emitting at least as much as we keep.
        let at = self.pending.len() - hold;
        let text = self.pending[self.head..at].to_owned();
        self.head = at;
        if self.head >= hold {
            self.pending.drain(..std::mem::take(&mut self.head));
        }
        (text, false)
    }

    fn take_pending(&mut self) -> String {
        if self.head != 0 {
            self.pending.drain(..std::mem::take(&mut self.head));
        }
        std::mem::take(&mut self.pending)
    }

    pub fn finish(&mut self) -> String {
        for pattern in &mut self.patterns {
            pattern.matched = 0;
        }
        self.take_pending()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{hint::black_box, time::Instant};

    #[derive(Default)]
    struct Reference<'a> {
        stops: &'a [String],
        pending: String,
    }

    impl Reference<'_> {
        fn push(&mut self, piece: &str) -> (String, bool) {
            self.pending.push_str(piece);
            if let Some(at) = self.stops.iter().filter_map(|s| self.pending.find(s)).min() {
                self.pending.truncate(at);
                return (std::mem::take(&mut self.pending), true);
            }
            let hold = self
                .stops
                .iter()
                .flat_map(|s| s.char_indices().skip(1).map(|(end, _)| &s[..end]))
                .filter(|pref| self.pending.ends_with(pref))
                .map(str::len)
                .max()
                .unwrap_or(0);
            let keep = self.pending.split_off(self.pending.len() - hold);
            (std::mem::replace(&mut self.pending, keep), false)
        }
    }

    #[test]
    fn matches_the_reference_at_every_split_including_overlaps() {
        for (text, stops) in [
            ("before abcdef after", ["abcdef", "bc"]),
            ("xyxyxxyxyzxyxaaaxyxy", ["xyxyz", "xyxyxyxy"]),
            (
                "\u{1f642}a\u{505c}\u{6b62}!\u{505c}\u{6b62} after",
                ["\u{505c}\u{6b62}", "\u{6b62}!"],
            ),
        ] {
            let stops = stops.map(str::to_owned);
            let cuts: Vec<_> = text
                .char_indices()
                .map(|(i, _)| i)
                .chain([text.len()])
                .collect();
            for &a in &cuts {
                for &b in cuts.iter().filter(|&&i| i >= a) {
                    let mut old = Reference {
                        stops: &stops,
                        ..Reference::default()
                    };
                    let mut new = StopFilter::new(stops.to_vec());
                    for piece in [&text[..a], &text[a..b], &text[b..]] {
                        assert_eq!(new.push(piece), old.push(piece));
                    }
                    assert_eq!(new.finish(), old.pending);
                    assert_eq!(new.push("fresh text"), ("fresh text".into(), false));
                }
            }
        }
    }

    #[test]
    fn long_overlaps_emit_progress_and_can_still_complete_the_stop() {
        let needle = "a".repeat(4096) + "b";
        let mut matcher = StopFilter::new(vec![needle]);
        for i in 0..14000 {
            let (text, stop) = matcher.push("a");
            assert!(!stop);
            assert_eq!(text, if i < 4096 { "" } else { "a" });
        }
        assert_eq!(matcher.push("b tail"), (String::new(), true));
        assert!(matcher.finish().is_empty());
    }

    #[test]
    #[ignore = "CPU timing of streamed stop matching"]
    fn stop_matcher_benchmark() {
        let ordinary = [" each", " text", " chunk", ".", " \u{505c}\u{6b62}", "\n"].repeat(4000);
        let long = vec!["ordinary chunk."; 400];
        let overlap = vec!["a"; 1400];
        let cases = [
            ("none", vec![], ordinary.as_slice()),
            ("one_byte", vec!["\n".into()], ordinary.as_slice()),
            (
                "short",
                vec!["</answer>".into(), "\nUser:".into(), "END".into()],
                ordinary.as_slice(),
            ),
            ("long", vec!["a".repeat(65536) + "b"], long.as_slice()),
            (
                "held_overlap",
                vec!["a".repeat(640) + "b"],
                overlap.as_slice(),
            ),
        ];
        for (name, stops, pieces) in cases {
            let mut old = Reference {
                stops: &stops,
                ..Reference::default()
            };
            let mut new = StopFilter::new(stops.clone());
            for &piece in pieces {
                assert_eq!(old.push(piece), new.push(piece));
            }
            assert_eq!(old.pending, new.finish());
            let sample = |candidate| {
                let start = Instant::now();
                if candidate {
                    let mut filter = StopFilter::new(black_box(stops.clone()));
                    for &piece in black_box(pieces) {
                        black_box(filter.push(piece));
                    }
                    black_box(filter.finish());
                } else {
                    let stops = black_box(stops.clone());
                    let mut filter = Reference {
                        stops: &stops,
                        ..Reference::default()
                    };
                    for &piece in black_box(pieces) {
                        black_box(filter.push(piece));
                    }
                    black_box(filter.pending);
                }
                start.elapsed().as_secs_f64() * 1e3
            };
            sample(false);
            sample(true);
            let samples: Vec<_> = (0..6)
                .map(|_| [sample(false), sample(true), sample(false)])
                .collect();
            println!(
                "{}",
                serde_json::json!({
                    "shape":name,"chunks":pieces.len(),
                    "stop_bytes":stops.iter().map(String::len).sum::<usize>(),
                    "samples_ms":samples,
                })
            );
        }
    }
}
