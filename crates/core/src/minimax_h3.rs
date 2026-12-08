//! Prompt and vision-slot layout shared by the MiniMax H3 image and video models.
use crate::qwen_hybrid::vision::ImageSpan;
use anyhow::{Context, Result, anyhow, ensure};
use std::path::Path;
use tokenizers::{AddedToken, Tokenizer};

mod denoiser;
mod layout;
mod noise;
mod resize;
mod sampling;
mod vae;
mod vision;
pub use denoiser::DenoiserPack;
pub use layout::{
    DenoiseLayout, DenoiseTime, Keyframe, LatentVideo, PddStep, ReferenceLatents, Segment, Stream,
    TimePlan, shift_sigma,
};
pub use noise::CpuNormal;
pub use sampling::{PikaGeometry, image_sigmas, pika_sigmas};
pub use vae::{SpatialTile, VisualClip, visual_clips, visual_tiles};
pub use vision::{ImageReference, VisionInput, prepare_image_reference, prepare_vision};

const PAD: i32 = 151643;
const VISION_START: i32 = 151652;
const VISION_END: i32 = 151653;
const IMAGE_PAD: i32 = 151655;
const MERGE: usize = 2;
const MAX_ROWS: usize = 65536;
const EXTRA: [&str; 7] = [
    "<d>",
    "</d>",
    "<|cutoff|>",
    "<|lyrics_start|>",
    "<|lyrics_end|>",
    "<|caption_start|>",
    "<|caption_end|>",
];

#[derive(Clone, Copy)]
pub enum Mode {
    Image,
    Video,
}

#[derive(serde::Deserialize)]
pub struct TimedGrid {
    pub grid: [usize; 3],
    pub seconds: f64,
}

pub enum Reference<'a> {
    Picture([usize; 3]),
    /// One grid for each temporal patch, in playback order.
    Video(&'a [TimedGrid]),
}

pub struct PromptEncoder(Tokenizer);

pub struct Prompt {
    pub tokens: Vec<i32>,
    pub positions: Vec<[i32; 3]>,
    pub vision_rows: Vec<i32>,
    pub tags: Vec<u8>,
}

impl PromptEncoder {
    pub fn open(file: &Path) -> Result<Self> {
        let mut tokenizer =
            Tokenizer::from_file(file).map_err(|_| anyhow!("invalid MiniMax H3 tokenizer"))?;
        tokenizer.add_special_tokens(&EXTRA.map(|name| AddedToken::from(name, true)));
        for (name, id) in [
            ("<|endoftext|>", PAD),
            ("<|vision_start|>", VISION_START),
            ("<|vision_end|>", VISION_END),
            ("<|image_pad|>", IMAGE_PAD),
        ]
        .into_iter()
        .chain(EXTRA.into_iter().zip(151669..))
        {
            ensure!(
                tokenizer.token_to_id(name) == Some(id as u32),
                "MiniMax H3 tokenizer marker ID mismatch"
            );
        }
        Ok(Self(tokenizer))
    }

    fn append(&self, text: &str, out: &mut Vec<i32>) -> Result<()> {
        let encoded = self
            .0
            .encode_fast(text, false)
            .map_err(|_| anyhow!("MiniMax H3 tokenizer rejected the input"))?;
        ensure!(
            encoded.len() <= MAX_ROWS - out.len(),
            "MiniMax H3 prompt is too long"
        );
        out.extend(encoded.get_ids().iter().map(|&id| id as i32));
        Ok(())
    }

    /// Prepare conditioning with still image references.
    pub fn prepare(&self, mode: Mode, text: &str, grids: &[[usize; 3]]) -> Result<Prompt> {
        self.prepare_references(mode, text, grids.iter().copied().map(Reference::Picture))
    }

    pub fn prepare_references<'a>(
        &self,
        mode: Mode,
        text: &str,
        references: impl IntoIterator<Item = Reference<'a>>,
    ) -> Result<Prompt> {
        let mut tokens = Vec::new();
        let mut spans = Vec::new();
        let mut vision_rows = Vec::new();
        let mut append_grid = |tokens: &mut Vec<i32>, [t, h, w]: [usize; 3]| -> Result<()> {
            ensure!(
                t == 1 && h > 0 && w > 0 && h.is_multiple_of(MERGE) && w.is_multiple_of(MERGE),
                "invalid MiniMax H3 reference grid"
            );
            let (rows, cols) = (h / MERGE, w / MERGE);
            let slots = rows
                .checked_mul(cols)
                .context("MiniMax H3 reference grid overflow")?;
            ensure!(
                slots.saturating_add(2) <= MAX_ROWS - tokens.len(),
                "MiniMax H3 prompt is too long"
            );
            tokens.push(VISION_START);
            let first = tokens.len();
            spans.push(ImageSpan { first, rows, cols });
            vision_rows.extend((first..first + slots).map(|i| i as i32));
            tokens.resize(first + slots, IMAGE_PAD);
            tokens.push(VISION_END);
            Ok(())
        };
        let (mut pictures, mut videos) = (0, 0);
        for reference in references {
            match reference {
                Reference::Picture(grid) => {
                    pictures += 1;
                    let label = match mode {
                        Mode::Image => format!("Picture {pictures}: "),
                        Mode::Video => format!("<Picture {pictures}>: "),
                    };
                    self.append(&label, &mut tokens)?;
                    append_grid(&mut tokens, grid)?;
                }
                Reference::Video(blocks) => {
                    ensure!(
                        matches!(mode, Mode::Video) && !blocks.is_empty(),
                        "invalid MiniMax H3 video reference"
                    );
                    videos += 1;
                    self.append(&format!("<Video {videos}>: "), &mut tokens)?;
                    let mut previous = 0.;
                    for block in blocks {
                        ensure!(
                            block.seconds.is_finite() && block.seconds >= previous,
                            "invalid MiniMax H3 video timestamp"
                        );
                        previous = block.seconds;
                        self.append(&format!("<{:.1} seconds>", block.seconds), &mut tokens)?;
                        append_grid(&mut tokens, block.grid)?;
                    }
                }
            }
        }
        self.append(text, &mut tokens)?;
        if tokens.is_empty() {
            tokens.push(PAD);
        }
        let positions = (0..tokens.len())
            .map(|i| ImageSpan::positions(spans.iter().copied(), i))
            .collect();
        let mut tags = vec![1; tokens.len()];
        for span in spans {
            tags[span.first - 1..=span.first + span.rows * span.cols].fill(0);
        }
        Ok(Prompt {
            tokens,
            positions,
            vision_rows,
            tags,
        })
    }
}
