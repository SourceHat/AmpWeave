use super::Gemma4Text;
use anyhow::{Result, anyhow, ensure};
use std::ops::Range;
use tokenizers::Tokenizer;

const REFERENCE_MIN_ROWS: usize = 1024;

pub struct TextTokenizer {
    tokenizer: Tokenizer,
    bos: u32,
    pad: u32,
    prefix: usize,
    context: usize,
}

pub struct TextPrompt {
    pub ids: Vec<u32>,
    /// The omitted left padding still counts toward Gemma4's rotary positions.
    pub first_position: usize,
    /// The visible key prefix, excluding left padding and any trailing pad marker.
    pub visible_keys: usize,
}

impl TextPrompt {
    pub fn positions(&self) -> Range<usize> {
        self.first_position..self.first_position + self.ids.len()
    }

    /// Comfy's dual projection consumes the last attention-mask count of rows.
    pub fn retained(&self) -> Range<usize> {
        self.ids.len() - self.visible_keys..self.ids.len()
    }
}

impl TextTokenizer {
    pub(super) fn new(tokenizer: Tokenizer, text: &Gemma4Text) -> Result<Self> {
        let empty = tokenizer
            .encode("", false)
            .map_err(|e| anyhow!("LTX tokenizer: {e}"))?;
        let start = empty.get_ids().first().copied();
        Ok(Self {
            tokenizer,
            bos: start.unwrap_or(text.bos_token_id),
            pad: text.pad_token_id,
            prefix: usize::from(start.is_some()),
            context: text.max_position_embeddings,
        })
    }

    pub fn encode(&self, prompt: &str) -> Result<TextPrompt> {
        let text = prompt.replace("\\)", ")").replace("\\(", "(");
        let mut ids = vec![self.bos];
        // The reference encodes plain text, splitting only the embedding marker.
        let splits = text.match_indices("embedding:").filter_map(|(index, _)| {
            text[..index]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_whitespace() || matches!(c, '\u{001c}'..='\u{001f}'))
                .then_some(index)
        });
        let mut first = 0;
        for end in splits.chain(std::iter::once(text.len())) {
            if first != end {
                let segment = self
                    .tokenizer
                    .encode(&text[first..end], false)
                    .map_err(|e| anyhow!("LTX tokenizer: {e}"))?;
                ids.extend_from_slice(&segment.get_ids()[self.prefix.min(segment.len())..]);
            }
            first = end;
        }
        let positions = ids.len().max(REFERENCE_MIN_ROWS);
        ensure!(
            positions <= self.context,
            "LTX prompt exceeds the Gemma4 context"
        );
        let visible_keys = ids
            .iter()
            .position(|&id| id == self.pad)
            .unwrap_or(ids.len());
        Ok(TextPrompt {
            first_position: positions - ids.len(),
            ids,
            visible_keys,
        })
    }

    pub fn padding_id(&self) -> u32 {
        self.pad
    }
}
