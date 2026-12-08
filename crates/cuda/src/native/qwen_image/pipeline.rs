use super::{Denoiser, Gpu, VaeDecoder, VaeEncoder};
use crate::native::qwen3vl::{TextEncoder, VisionEncoder, VisualFeatures};
use crate::native::{Ptr, status};
use ampweave_core::{
    qwen_hybrid::vision::Processor,
    qwen_image::{Checkpoint, FlowMatch, JointLayout, LatentShape, PromptEncoder},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtrMut};
use half::bf16;
use std::path::Path;

pub struct Pipeline {
    prompt: PromptEncoder,
    processor: Processor,
    text: TextEncoder,
    vision: VisionEncoder,
    denoiser: Denoiser,
    encoder: VaeEncoder,
    decoder: VaeDecoder,
    schedule: FlowMatch,
    scale: usize,
    channels: usize,
}

/// The VAE and vision tower read the same resized RGBA reference. The vision
/// tower composites a copy over white.
pub struct ReferenceImage<'a> {
    pub height: usize,
    pub width: usize,
    pub rgba: &'a [u8],
}

pub struct ImageRequest<'a> {
    pub prompt: &'a str,
    pub height: usize,
    pub width: usize,
    pub references: &'a [ReferenceImage<'a>],
    pub steps: usize,
    pub noise: Noise<'a>,
}

pub enum Noise<'a> {
    Seed(u64),
    /// Explicit BF16 words in spatial row order, for comparisons across runtimes.
    Words(&'a [u16]),
}

unsafe extern "C" {
    fn ampweave_qwen_image_noise(
        stream: Ptr,
        output: Ptr,
        rows: i32,
        channels: i32,
        seed: u64,
    ) -> i32;
}

fn fill_noise(
    gpu: &Gpu,
    output: &mut impl DevicePtrMut<u16>,
    rows: usize,
    channels: usize,
    seed: u64,
) -> Result<()> {
    status(
        unsafe {
            ampweave_qwen_image_noise(
                gpu.raw(),
                gpu.write(output),
                rows.try_into()?,
                channels.try_into()?,
                seed,
            )
        },
        "Qwen Image Philox normal noise",
    )
}

#[doc(hidden)]
pub fn seeded_noise(gpu: &Gpu, rows: usize, channels: usize, seed: u64) -> Result<CudaSlice<u16>> {
    let count = rows
        .checked_mul(channels)
        .context("Qwen Image noise size overflow")?;
    ensure!(
        rows > 0 && channels > 0 && count <= i32::MAX as usize,
        "invalid Qwen Image noise geometry"
    );
    let mut output = unsafe { gpu.overwritten(count)? };
    fill_noise(gpu, &mut output, rows, channels, seed)?;
    Ok(output)
}

pub struct GeneratedImage {
    pub height: usize,
    pub width: usize,
    pub channels: usize,
    /// BF16 pixels in height, width, channel order in [-1, 1].
    pub pixels: Vec<u16>,
}

#[doc(hidden)]
pub enum StageSample {
    Text { skipped_rows: usize, width: usize },
    Reference(usize),
    Diffused,
}

impl Pipeline {
    pub fn load(g: &Gpu, root: &Path) -> Result<Self> {
        let checkpoint = Checkpoint::open(root)?;
        let bytes = [
            &checkpoint.transformer,
            &checkpoint.text_encoder,
            &checkpoint.vae,
        ]
        .into_iter()
        .flat_map(|a| a.tensors.values())
        .try_fold(0u64, |n, t| n.checked_add(t.byte_len()))
        .context("Qwen Image checkpoint size overflow")?;
        let free = g.memory()?.0 as u64;
        ensure!(
            bytes <= free,
            "Qwen Image weights need {bytes} bytes; GPU has {free} free"
        );
        let text_path = root.join("text_encoder");
        let processor_path = root.join("processor");
        let vision = VisionEncoder::load(g, &text_path)?;
        let processor = vision
            .layout()
            .processor(&processor_path.join("preprocessor_config.json"))?;
        let prompt = PromptEncoder::open(&processor_path)?;
        Ok(Self {
            prompt,
            processor,
            text: TextEncoder::load(g, &text_path)?,
            vision,
            denoiser: Denoiser::load(g, &checkpoint)?,
            encoder: VaeEncoder::load(g, &checkpoint)?,
            decoder: VaeDecoder::load(g, &checkpoint)?,
            schedule: checkpoint.schedule,
            scale: checkpoint.vae_config.scale_factor_spatial,
            channels: checkpoint.geometry.in_channels,
        })
    }

    fn shape(&self, height: usize, width: usize) -> Result<LatentShape> {
        let shape = LatentShape::from_pixels(height, width, self.scale)?;
        let [h, w] = shape.dimensions();
        ensure!(
            height == h * self.scale && width == w * self.scale,
            "unaligned Qwen Image size"
        );
        Ok(shape)
    }

    pub fn noise_words(&self, height: usize, width: usize) -> Result<usize> {
        Ok(self.shape(height, width)?.tokens() * self.channels)
    }

    pub fn generate(
        &self,
        g: &Gpu,
        request: ImageRequest<'_>,
        did_step: impl FnMut(usize) -> Result<()>,
    ) -> Result<GeneratedImage> {
        self.generate_observed(g, request, did_step, |_, _| Ok(()))
    }

    #[doc(hidden)]
    pub fn generate_observed(
        &self,
        g: &Gpu,
        request: ImageRequest<'_>,
        mut did_step: impl FnMut(usize) -> Result<()>,
        mut observe: impl FnMut(StageSample, &CudaSlice<u16>) -> Result<()>,
    ) -> Result<GeneratedImage> {
        let ImageRequest {
            prompt,
            height,
            width,
            references,
            steps,
            noise,
        } = request;
        let target = self.shape(height, width)?;
        if let Noise::Words(words) = noise {
            ensure!(
                words.len() == self.noise_words(height, width)?
                    && words.iter().all(|&v| bf16::from_bits(v).is_finite()),
                "invalid Qwen Image noise"
            );
        }
        let mut grids = Vec::with_capacity(references.len());
        let mut patches = Vec::new();
        let mut shapes = Vec::with_capacity(references.len());
        let mut latent_rows = target.tokens();
        for image in references {
            let shape = self.shape(image.height, image.width)?;
            latent_rows = latent_rows
                .checked_add(shape.tokens())
                .context("too many image rows")?;
            ensure!(
                latent_rows <= 65536,
                "Qwen Image joint sequence is too long"
            );
            let prepared = self.vision.layout().prepare_rgba8(
                &self.processor,
                image.width.try_into()?,
                image.height.try_into()?,
                image.rgba.to_vec(),
            )?;
            ensure!(
                prepared.text_tokens == shape.tokens() / 4,
                "Qwen Image reference VAE and vision grids disagree"
            );
            grids.push(prepared.grid);
            patches.extend(prepared.patches);
            shapes.push(shape);
        }
        let plan = self
            .prompt
            .prepare(prompt, &grids, self.vision.layout().config().merge)?;
        let layout = JointLayout::new(plan.vision_slots(), None, &shapes, target)?;
        ensure!(
            layout.tokens().len() <= 65536,
            "Qwen Image joint sequence is too long"
        );
        let visual = if grids.is_empty() {
            None
        } else {
            Some(self.vision.encode(g, &g.upload(&patches)?, &grids)?)
        };
        let visual = visual.as_ref().map(|v| VisualFeatures {
            rows: plan.visual_rows(),
            initial: &v.embeddings,
            deepstack: &v.deepstack,
        });
        let encoded = self
            .text
            .encode_with_vision(g, plan.tokens(), plan.coordinates(), visual)?;
        observe(
            StageSample::Text {
                skipped_rows: plan.dropped(),
                width: self.text.layout().hidden,
            },
            &encoded,
        )?;
        let input = self
            .denoiser
            .prepare_after(g, &layout, &encoded, plan.dropped())?;
        drop(encoded);

        let mut joint = unsafe { g.overwritten(layout.image_tokens() * self.channels)? };
        let mut offset = 0;
        for (index, (image, shape)) in references.iter().zip(shapes).enumerate() {
            let pixels = image
                .rgba
                .iter()
                .map(|&v| bf16::from_f32(2.0 * (f32::from(v) / 255.0) - 1.0).to_bits())
                .collect::<Vec<_>>();
            let latent = self
                .encoder
                .encode(g, &g.upload(&pixels)?, image.height, image.width)?;
            observe(StageSample::Reference(index), &latent)?;
            let end = offset + shape.tokens() * self.channels;
            g.stream
                .memcpy_dtod(&latent, &mut joint.slice_mut(offset..end))?;
            offset = end;
        }
        let mut tail = joint.slice_mut(offset..);
        match noise {
            Noise::Seed(seed) => fill_noise(g, &mut tail, target.tokens(), self.channels, seed)?,
            Noise::Words(words) => g.stream.memcpy_htod(words, &mut tail)?,
        }
        let mut sample =
            self.denoiser
                .diffuse(g, &self.schedule, &input, &joint, steps, |i, _| {
                    did_step(i + 1)
                })?;
        observe(StageSample::Diffused, &sample)?;
        self.encoder.denormalize(g, &mut sample)?;
        let [h, w] = target.dimensions();
        let pixels = self.decoder.decode(g, &sample, h, w)?;
        let [height, width, channels] = self.decoder.output_shape(h, w)?;
        Ok(GeneratedImage {
            height,
            width,
            channels,
            pixels: g.download(&pixels)?,
        })
    }
}
