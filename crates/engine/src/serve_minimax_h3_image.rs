use super::serve_image;
use ampweave::image_http::{Failure, ImageOutput, Job, Size};
use ampweave_core::minimax_h3::prepare_image_reference;
use ampweave_cuda::native::{
    Gpu,
    minimax_h3::{CheckpointFiles, Guide, MediaPipeline, MediaRequest, RenderMode},
};
use anyhow::{Context, Result, ensure};
use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};
use std::{path::PathBuf, time::Instant};

const MAX_PIXELS: u32 = 4096 * 4096;

fn image_size(value: &str) -> Result<Size> {
    Size::parse_bounded(value, MAX_PIXELS)
}

#[derive(clap::Args)]
pub(super) struct Args {
    #[command(flatten)]
    addr: serve_image::Addr,
    #[arg(long)]
    denoiser: PathBuf,
    #[arg(long)]
    conditioner: PathBuf,
    #[arg(long)]
    tokenizer: PathBuf,
    #[arg(long)]
    visual_vae: PathBuf,
    #[arg(long, default_value = "4096x4096", value_parser = image_size)]
    default_size: Size,
    /// Restrict generation to the specified size. Repeat to allow several sizes.
    #[arg(long, value_parser = image_size)]
    size: Vec<Size>,
    #[arg(long, default_value_t = 6, value_parser = clap::value_parser!(u32).range(1..=100))]
    steps: u32,
    /// Rows in the projection workspace, independent of the output size.
    #[arg(long, default_value_t = 2048, value_parser = clap::value_parser!(u32).range(1..=4096))]
    projection_rows: u32,
}

pub(super) async fn serve(args: Args) -> Result<()> {
    serve_image::serve(
        args.addr,
        serve_image::Limits {
            default_size: args.default_size,
            sizes: args.size,
            default_steps: args.steps as usize,
            max_steps: 100,
            max_pixels: MAX_PIXELS,
            max_references: 2,
        },
        move |gpu| {
            gpu.set_reference_image_attention(true)?;
            let mut pipeline = MediaPipeline::load(
                gpu,
                CheckpointFiles {
                    denoiser: &args.denoiser,
                    conditioner: &args.conditioner,
                    tokenizer: &args.tokenizer,
                    visual_vae: &args.visual_vae,
                    stereo_vae: None,
                    adapter: None,
                },
            )?;
            pipeline.use_reference_f32_weights(true);
            Ok(pipeline)
        },
        move |gpu, pipeline, job, cancelled| {
            generate(gpu, pipeline, job, args.projection_rows as usize, cancelled)
        },
    )
    .await
}

fn generate(
    gpu: &Gpu,
    pipeline: &MediaPipeline,
    job: &Job,
    projection_rows: usize,
    cancelled: impl Fn() -> bool,
) -> Result<ImageOutput, Failure> {
    let started = Instant::now();
    let request = &job.request;
    let mut guides = Vec::with_capacity(request.references.len());
    for input in &request.references {
        if cancelled() {
            return Err(Failure::Generation);
        }
        let reference = serve_image::decode_reference(input)
            .and_then(prepare_image_reference)
            .map_err(|_| Failure::InvalidReference)?;
        guides.push(Guide::image(gpu, reference, request.seed).map_err(|_| Failure::Generation)?);
    }
    let png = render(gpu, pipeline, job, projection_rows, cancelled, guides)
        .map_err(|_| Failure::Generation)?;
    Ok(ImageOutput {
        png,
        mode: "RGB",
        generation_seconds: started.elapsed().as_secs_f64(),
    })
}

fn render(
    gpu: &Gpu,
    pipeline: &MediaPipeline,
    job: &Job,
    projection_rows: usize,
    cancelled: impl Fn() -> bool,
    guides: Vec<Guide>,
) -> Result<Vec<u8>> {
    let request = &job.request;
    let Size { width, height } = request.size;
    let (w, h) = (width as usize, height as usize);
    let image = pipeline.generate_seeded(
        gpu,
        MediaRequest {
            prompt: &request.prompt,
            size: [h, w],
            mode: RenderMode::Image {
                steps: request.steps,
            },
            guides,
            projection_rows,
        },
        request.seed,
        &cancelled,
    )?;
    let mut pixels = None;
    pipeline.decode_visual(gpu, &image, &cancelled, |part| {
        ensure!(
            pixels.is_none()
                && part.start == 0
                && part.frames == 1
                && (part.width, part.height) == (w, h)
                && part.pixels.len() == w * h * 3,
            "unexpected H3 still size"
        );
        let mut rgb = Vec::with_capacity(part.pixels.len());
        for sample in part.pixels {
            ensure!(sample.is_finite(), "non-finite H3 output pixel");
            rgb.push((sample.clamp(0., 1.) * 255.).round_ties_even() as u8);
        }
        pixels = Some(rgb);
        Ok(())
    })?;
    ensure!(!cancelled(), "H3 generation cancelled");
    let pixels = pixels.context("missing H3 still")?;
    let mut png = Vec::new();
    PngEncoder::new(&mut png).write_image(&pixels, width, height, ExtendedColorType::Rgb8)?;
    Ok(png)
}
