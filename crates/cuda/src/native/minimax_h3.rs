//! Device-resident MiniMax H3 vision and text conditioning.
use super::{
    Gpu,
    qwen3vl::{TextEncoder, VisionEncoder, VisionOutput, VisualFeatures},
};
use ampweave_core::{
    minimax_h3::{Prompt, VisionInput},
    model::WeightArchive,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;

mod audio;
mod denoiser;
mod encode;
mod int8_attention;
mod noise;
mod output;
mod packing;
mod pipeline;
mod sampling;
mod session;
mod vae;
pub use audio::{AudioVae, StereoWaveform};
pub use denoiser::{
    BlockKind, DenoiseCondition, DenoiseGeometry, DenoiserBlock, DenoiserBody, DenoiserWorkspace,
    finish_text,
};
pub use encode::VisualEncoderVae;
pub use noise::{PikaNoise, initial_noise};
pub use output::{OutputHeads, PackedPrediction};
pub use packing::LatentPacking;
pub use pipeline::{
    CheckpointFiles, Generation, Guide, MediaPipeline, MediaRequest, MediaStage, RenderMode,
};
pub use sampling::{AudioCarry, FlowUpdate, flow_update, model_latents};
pub use session::{
    DenoiseSession, MediaDenoiser, MediaLatents, SamplingRequest, StaticRows, TargetRows,
    project_text,
};
pub use vae::{VisualFrameChunk, VisualVae};

pub struct Conditioner {
    text: TextEncoder,
    vision: VisionEncoder,
}

impl Conditioner {
    pub fn load(g: &Gpu, checkpoint: &WeightArchive) -> Result<Self> {
        Ok(Self {
            text: TextEncoder::load_minimax_h3(g, checkpoint)?,
            vision: VisionEncoder::load_minimax_h3(g, checkpoint)?,
        })
    }

    pub(super) fn use_reference_f32_weights(&mut self, enabled: bool) {
        self.text.use_reference_f32_weights(enabled);
    }

    pub fn encode(
        &self,
        g: &Gpu,
        prompt: &Prompt,
        references: &[VisionInput],
    ) -> Result<CudaSlice<f32>> {
        self.encode_observed(g, prompt, references, |_| Ok(()))
    }

    #[doc(hidden)]
    pub fn encode_observed(
        &self,
        g: &Gpu,
        prompt: &Prompt,
        references: &[VisionInput],
        observe: impl FnOnce(&VisionOutput<f32>) -> Result<()>,
    ) -> Result<CudaSlice<f32>> {
        let visual = if references.is_empty() {
            ensure!(
                prompt.vision_rows.is_empty(),
                "missing MiniMax H3 references"
            );
            None
        } else {
            let grids = references.iter().map(|r| r.grid).collect::<Vec<_>>();
            let width = self.vision.layout().patch_width();
            let mut count = 0usize;
            for reference in references {
                let [t, h, w] = reference.grid;
                let size = h
                    .checked_mul(w)
                    .and_then(|n| n.checked_mul(t))
                    .context("MiniMax H3 reference grid overflow")?;
                ensure!(
                    t == 1
                        && h > 0
                        && w > 0
                        && h.is_multiple_of(2)
                        && w.is_multiple_of(2)
                        && size <= 65536 - count
                        && reference.patches.len() == size * width,
                    "invalid MiniMax H3 reference patches"
                );
                count += size;
            }
            ensure!(
                prompt.vision_rows.len() == count / 4,
                "MiniMax H3 prompt visual extent differs"
            );
            let mut packed: CudaSlice<f32> = unsafe { g.overwritten(count * width)? };
            let mut start = 0;
            for reference in references {
                let end = start + reference.patches.len();
                g.stream
                    .memcpy_htod(&reference.patches, &mut packed.slice_mut(start..end))?;
                start = end;
            }
            let video = self.vision.encode_minimax_h3(g, &packed, &grids)?;
            observe(&video)?;
            Some(video)
        };
        self.text.encode_f32(
            g,
            &prompt.tokens,
            &prompt.positions,
            visual.as_ref().map(|v| VisualFeatures {
                rows: &prompt.vision_rows,
                initial: &v.embeddings,
                deepstack: &v.deepstack,
            }),
        )
    }
}
