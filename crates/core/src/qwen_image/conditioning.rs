use anyhow::{Context, Result, anyhow, ensure};
use std::{fmt::Write, path::Path};
use tokenizers::Tokenizer;

const SYSTEM: &str = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
const USER: &str = "<|im_start|>user\n";
const END: &str = "<|im_end|>\n<|im_start|>assistant\n";
const IMAGE: &str = "<|image_pad|>";
const MAX_ROWS: usize = 65536;

pub struct PromptEncoder {
    tokenizer: Tokenizer,
    system_tokens: Vec<i32>,
    image: i32,
}

pub struct PromptPlan {
    tokens: Vec<i32>,
    coordinates: Vec<[i32; 3]>,
    visual_rows: Vec<i32>,
    dropped: usize,
    vision_slots: Vec<bool>,
}

fn encode(tokenizer: &Tokenizer, text: &str) -> Result<Vec<i32>> {
    tokenizer
        .encode_fast(text, false)
        .map_err(|_| anyhow!("Qwen Image tokenizer rejected the input"))?
        .get_ids()
        .iter()
        .map(|&id| Ok(i32::try_from(id)?))
        .collect()
}

impl PromptEncoder {
    pub fn open(path: &Path) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(path.join("tokenizer.json"))
            .map_err(|_| anyhow!("invalid Qwen Image tokenizer"))?;
        let system_tokens = encode(&tokenizer, SYSTEM)?;
        let marker = encode(&tokenizer, IMAGE)?;
        ensure!(
            !system_tokens.is_empty() && marker.len() == 1,
            "invalid Qwen Image prompt markers"
        );
        Ok(Self {
            tokenizer,
            system_tokens,
            image: marker[0],
        })
    }

    /// The image grids are in the Qwen3-VL vision tower's pre-merge coordinates.
    pub fn prepare(&self, prompt: &str, grids: &[[usize; 3]], merge: usize) -> Result<PromptPlan> {
        ensure!(merge > 0, "invalid Qwen Image spatial merge");
        let mut raw = String::from(SYSTEM);
        raw.push_str(USER);
        for i in 0..grids.len() {
            if i != 0 {
                raw.push(' ');
            }
            write!(raw, "<image{}><|vision_start|>{IMAGE}<|vision_end|>", i + 1)?;
        }
        raw.push_str(if prompt.is_empty() { " " } else { prompt });
        raw.push_str(END);
        let encoded = encode(&self.tokenizer, &raw)?;
        ensure!(
            encoded.starts_with(&self.system_tokens)
                && encoded.iter().filter(|&&id| id == self.image).count() == grids.len(),
            "Qwen Image vision markers do not match the reference images"
        );
        let dropped = self.system_tokens.len();
        let mut total = encoded.len();
        for &[t, h, w] in grids {
            ensure!(
                t == 1 && h > 0 && w > 0 && h.is_multiple_of(merge) && w.is_multiple_of(merge),
                "invalid Qwen Image reference grid"
            );
            let slots = (h / merge)
                .checked_mul(w / merge)
                .context("vision grid overflow")?;
            total = total
                .checked_add(slots - 1)
                .context("vision sequence overflow")?;
        }
        ensure!(
            (dropped + 1..=MAX_ROWS).contains(&total),
            "Qwen Image prompt exceeds encoder capacity"
        );
        let mut tokens = Vec::with_capacity(total);
        let mut coordinates = Vec::with_capacity(total);
        let mut mask = Vec::with_capacity(total);
        let mut visual_rows = Vec::with_capacity(total - encoded.len() + grids.len());
        let mut positions = grids.iter().copied();
        let mut base = 0;
        for id in encoded {
            if id != self.image {
                tokens.push(id);
                coordinates.push([base; 3]);
                mask.push(false);
                base += 1;
                continue;
            }
            let [_, h, w] = positions
                .next()
                .context("missing Qwen Image reference grid")?;
            let (h, w) = ((h / merge) as i32, (w / merge) as i32);
            for y in 0..h {
                for x in 0..w {
                    visual_rows.push(tokens.len() as i32);
                    tokens.push(id);
                    coordinates.push([base, base + y, base + x]);
                    mask.push(true);
                }
            }
            base += h.max(w);
        }
        Ok(PromptPlan {
            tokens,
            coordinates,
            visual_rows,
            dropped,
            vision_slots: mask,
        })
    }
}

impl PromptPlan {
    pub fn tokens(&self) -> &[i32] {
        &self.tokens
    }
    pub fn coordinates(&self) -> &[[i32; 3]] {
        &self.coordinates
    }
    pub fn visual_rows(&self) -> &[i32] {
        &self.visual_rows
    }
    pub fn dropped(&self) -> usize {
        self.dropped
    }
    pub fn vision_slots(&self) -> &[bool] {
        &self.vision_slots[self.dropped..]
    }
}
