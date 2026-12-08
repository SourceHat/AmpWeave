use serde::{Deserialize, de::IgnoredAny};
use std::collections::HashSet;
use tokenizers::{
    Tokenizer, models::ModelWrapper, pre_tokenizers::PreTokenizerWrapper,
    processors::PostProcessorWrapper,
};

#[derive(Default)]
pub struct TextBoundaries {
    random: bool,
    markers: HashSet<String>,
    max_bytes: usize,
}

impl TextBoundaries {
    pub(super) fn detect(tokenizer: &Tokenizer, source: &[u8]) -> Self {
        let random = matches!(tokenizer.get_model(), ModelWrapper::BPE(bpe) if bpe.dropout.is_some_and(|p| p != 0.));
        let mut out = Self {
            random,
            ..Self::default()
        };
        if random
            || tokenizer.get_padding().is_some()
            || tokenizer.get_truncation().is_some()
            || !tokenizer
                .get_post_processor()
                .is_none_or(|p| matches!(p, PostProcessorWrapper::ByteLevel(_)))
            || !tokenizer.get_pre_tokenizer().is_none_or(fragment_local)
            || tokenizer.get_encode_special_tokens()
        {
            return out;
        }

        let added = tokenizer.get_added_tokens_decoder();
        // A repeated entry can survive in the raw matcher after its decoder
        // entry was overwritten. Only use the decoder when no entry was lost.
        #[derive(Deserialize)]
        struct Vocabulary {
            #[serde(default)]
            added_tokens: Vec<IgnoredAny>,
        }
        if added.is_empty()
            || !serde_json::from_slice::<Vocabulary>(source)
                .is_ok_and(|file| file.added_tokens.len() == added.len())
        {
            return out;
        }
        let raw: Vec<_> = added.values().filter(|t| !t.normalized).collect();
        for token in &raw {
            let marker = token.content.as_str();
            if !token.special || token.single_word || token.lstrip || token.rstrip {
                continue;
            }
            let Some(middle) = marker.strip_prefix('<').and_then(|s| s.strip_suffix('>')) else {
                continue;
            };
            if middle.is_empty() || middle.contains(['<', '>']) {
                continue;
            }
            // A raw match starting on the left must not consume any of this
            // marker. A longer match at the marker itself would also win.
            if raw.iter().any(|other| {
                let other = other.content.as_str();
                (other != marker && other.starts_with(marker))
                    || other.match_indices('<').any(|(i, _)| {
                        i != 0
                            && (marker.starts_with(&other[i..]) || other[i..].starts_with(marker))
                    })
            }) {
                continue;
            }
            out.max_bytes = out.max_bytes.max(marker.len());
            out.markers.insert(marker.to_owned());
        }
        out
    }

    pub fn deterministic(&self) -> bool {
        !self.random
    }

    pub fn starts_at_boundary(&self, suffix: &str) -> bool {
        if self.max_bytes == 0 || !suffix.starts_with('<') {
            return false;
        }
        let end = suffix.len().min(self.max_bytes);
        for (i, byte) in suffix.as_bytes().iter().enumerate().take(end).skip(1) {
            match byte {
                b'<' => return false,
                b'>' => return self.markers.contains(&suffix[..=i]),
                _ => {}
            }
        }
        false
    }

    pub fn late_cuts(&self, text: &str, min_bytes: usize) -> Vec<usize> {
        if self.markers.is_empty() {
            return Vec::new();
        }
        let mut cuts: Vec<_> = text
            .rmatch_indices('<')
            .map(|(at, _)| at)
            .take_while(|&at| at >= min_bytes)
            .filter(|&at| self.starts_at_boundary(&text[at..]))
            .take(2)
            .collect();
        cuts.reverse();
        cuts
    }
}

fn fragment_local(pre: &PreTokenizerWrapper) -> bool {
    match pre {
        PreTokenizerWrapper::Split(_)
        | PreTokenizerWrapper::ByteLevel(_)
        | PreTokenizerWrapper::Whitespace(_)
        | PreTokenizerWrapper::WhitespaceSplit(_) => true,
        PreTokenizerWrapper::Sequence(group) => group.as_ref().iter().all(fragment_local),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::{
        AddedToken,
        models::{bpe::BPE, wordlevel::WordLevel},
    };

    #[test]
    fn rejects_overlapping_or_space_stripping_markers() {
        let mut tokenizer = Tokenizer::new(WordLevel::default());
        tokenizer.add_special_tokens(&[
            AddedToken::from("<turn>", true),
            AddedToken::from("<close>", true),
            AddedToken::from("<clean>", true),
            AddedToken::from("<strip>", true).lstrip(true),
        ]);
        tokenizer.add_tokens(&[
            AddedToken::from("x<tur", false).normalized(false),
            AddedToken::from("<close>suffix", false).normalized(false),
        ]);
        let source = tokenizer.to_string(false).unwrap();
        let boundaries = TextBoundaries::detect(&tokenizer, source.as_bytes());
        assert!(!boundaries.starts_at_boundary("<turn>text"));
        assert!(!boundaries.starts_at_boundary("<close>text"));
        assert!(!boundaries.starts_at_boundary("<strip>text"));
        assert!(boundaries.starts_at_boundary("<clean>text"));
        assert!(!boundaries.starts_at_boundary("<<clean>text"));
    }

    #[test]
    fn duplicate_tokenizer_entries_cannot_hide_a_raw_overlap() {
        // The decoder describes x<tu as normalized, but the raw matcher
        // still consumes it before it reaches the turn marker.
        let source = br#"{
            "added_tokens": [
                {"id":1,"content":"<turn>","special":true,"normalized":false,"single_word":false,"lstrip":false,"rstrip":false},
                {"id":2,"content":"x<tu","special":false,"normalized":false,"single_word":false,"lstrip":false,"rstrip":false},
                {"id":2,"content":"x<tu","special":false,"normalized":true,"single_word":false,"lstrip":false,"rstrip":false}
            ],
            "model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}
        }"#;
        let tokenizer = Tokenizer::from_bytes(source).unwrap();
        let ids = |s| tokenizer.encode_fast(s, false).unwrap().get_ids().to_vec();
        assert_eq!(ids("x<turn>"), [2, 0]);
        assert_eq!(ids("<turn>"), [1]);
        let boundaries = TextBoundaries::detect(&tokenizer, source);
        assert!(boundaries.deterministic());
        assert!(!boundaries.starts_at_boundary("<turn>"));
    }

    #[test]
    fn dropout_disables_text_tokenization_reuse() {
        let mut model = BPE::default();
        model.dropout = Some(0.1);
        assert!(!TextBoundaries::detect(&Tokenizer::new(model), b"{}").deterministic());
    }
}
