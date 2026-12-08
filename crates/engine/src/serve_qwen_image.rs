use super::serve_image;
use ampweave::image_http::{self, Failure, ImageInput, ImageOutput, Job, Size};
use ampweave_cuda::native::{
    Gpu,
    qwen_image::{GeneratedImage, ImageRequest, Noise, Pipeline, ReferenceImage},
};
use anyhow::{Result, ensure};
use half::bf16;
use image::{
    DynamicImage, ImageEncoder, RgbaImage,
    codecs::png::PngEncoder,
    imageops::{self, FilterType},
};
use std::{path::PathBuf, time::Instant};

#[derive(clap::Args)]
pub(super) struct Args {
    #[arg(long)]
    model_dir: PathBuf,
    #[command(flatten)]
    addr: serve_image::Addr,
    #[arg(long, default_value = "2048x2048", value_parser = Size::parse)]
    default_size: Size,
    /// Restrict requests to these sizes. Repeat to allow multiple sizes.
    #[arg(long, value_parser = Size::parse)]
    size: Vec<Size>,
    #[arg(long, default_value_t = 40, value_parser = clap::value_parser!(u32).range(1..=60))]
    steps: u32,
    /// Resize reference images to approximately this square area.
    #[arg(long, default_value_t = 1024, value_parser = clap::value_parser!(u32).range(32..=2048))]
    reference_resolution: u32,
    /// Use the reference attention arithmetic for the image and conditioning pipeline.
    #[arg(long)]
    reference_flash: bool,
}

pub(super) async fn serve(args: Args) -> Result<()> {
    serve_image::serve(
        args.addr,
        serve_image::Limits {
            default_size: args.default_size,
            sizes: args.size,
            default_steps: args.steps as usize,
            max_steps: 60,
            max_pixels: image_http::DEFAULT_MAX_PIXELS,
            max_references: 4,
        },
        move |gpu| {
            gpu.full_precision_reduction(true)?;
            gpu.set_reference_image_attention(args.reference_flash)?;
            Pipeline::load(gpu, &args.model_dir)
        },
        move |gpu, pipeline, job, cancelled| {
            generate(gpu, pipeline, job, args.reference_resolution, cancelled)
        },
    )
    .await
}

fn generate(
    gpu: &Gpu,
    pipeline: &Pipeline,
    job: &Job,
    reference_resolution: u32,
    cancelled: impl Fn() -> bool,
) -> Result<ImageOutput, Failure> {
    let request = &job.request;
    let started = Instant::now();
    let mut sources = Vec::with_capacity(request.references.len());
    for input in &request.references {
        if cancelled() {
            return Err(Failure::Generation);
        }
        sources.push(
            decode_reference(input, reference_resolution).map_err(|_| Failure::InvalidReference)?,
        );
    }
    let references = sources
        .iter()
        .map(|image| ReferenceImage {
            height: image.height() as usize,
            width: image.width() as usize,
            rgba: image.as_raw(),
        })
        .collect::<Vec<_>>();
    let image_http::Size { width, height } = request.size;
    if cancelled() {
        return Err(Failure::Generation);
    }
    let output = pipeline
        .generate(
            gpu,
            ImageRequest {
                prompt: &request.prompt,
                height: height as usize,
                width: width as usize,
                references: &references,
                steps: request.steps,
                noise: Noise::Seed(request.seed),
            },
            |_| {
                gpu.synchronize()?;
                ensure!(!cancelled(), "image request cancelled");
                Ok(())
            },
        )
        .map_err(|_| Failure::Generation)?;
    let (png, mode) = png(output).map_err(|_| Failure::Generation)?;
    Ok(ImageOutput {
        png,
        mode,
        generation_seconds: started.elapsed().as_secs_f64(),
    })
}

fn decode_reference(input: &ImageInput, resolution: u32) -> Result<RgbaImage> {
    let image = serve_image::decode_reference(input)?;
    let (w, h) = (image.width(), image.height());
    let ratio = f64::from(w) / f64::from(h);
    let res = f64::from(resolution);
    let aligned = |length: f64| (length / 32.).round_ties_even() as u32 * 32;
    let (width, height) = (aligned(res * ratio.sqrt()), aligned(res / ratio.sqrt()));
    ensure!(
        (32..=4096).contains(&width) && (32..=4096).contains(&height),
        "reference aspect ratio is unsupported"
    );
    // The deployed API decodes uploads to RGB before the checkpoint's RGBA pass.
    let image = DynamicImage::ImageRgb8(image).into_rgba8();
    Ok(if (w, h) == (width, height) {
        image
    } else {
        imageops::resize(&image, width, height, FilterType::Lanczos3)
    })
}

fn png(image: GeneratedImage) -> Result<(Vec<u8>, &'static str)> {
    let (color, mode) = match image.channels {
        3 => (image::ExtendedColorType::Rgb8, "RGB"),
        4 => (image::ExtendedColorType::Rgba8, "RGBA"),
        _ => anyhow::bail!("unsupported output channels"),
    };
    let pixels = image
        .pixels
        .into_iter()
        .map(|word| bf16::from_bits(word).to_f32())
        .map(|value| {
            ensure!(value.is_finite(), "non-finite generated pixel");
            Ok(((value + 1.) * 127.5).clamp(0., 255.).round_ties_even() as u8)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut bytes = Vec::new();
    PngEncoder::new(&mut bytes).write_image(
        &pixels,
        image.width.try_into()?,
        image.height.try_into()?,
        color,
    )?;
    Ok((bytes, mode))
}
