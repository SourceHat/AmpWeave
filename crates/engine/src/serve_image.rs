use ampweave::image_http::{self, Failure, ImageInput, ImageOutput, Job, Options, Size};
use ampweave_cuda::native::Gpu;
use anyhow::{Context, Result, ensure};
use image::{
    DynamicImage, ImageDecoder, ImageFormat, RgbImage,
    codecs::{jpeg::JpegDecoder, png::PngDecoder, webp::WebPDecoder},
};
use std::{
    io::Cursor,
    net::{IpAddr, SocketAddr},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};
use tokio::sync::{mpsc, oneshot};

pub(super) fn decode_reference(input: &ImageInput) -> Result<RgbImage> {
    let cursor = Cursor::new(input.bytes.as_ref());
    let image = match input.format {
        ImageFormat::Png => {
            let decoder = PngDecoder::with_limits(cursor, decoder_limits())?;
            ensure!(
                !decoder.is_apng()?,
                "animated reference images are unsupported"
            );
            decode(decoder)?
        }
        ImageFormat::Jpeg => decode(JpegDecoder::new(cursor)?)?,
        ImageFormat::WebP => {
            let decoder = WebPDecoder::new(cursor)?;
            ensure!(
                !decoder.has_animation(),
                "animated reference images are unsupported"
            );
            decode(decoder)?
        }
        _ => anyhow::bail!("unsupported reference image format"),
    };
    Ok(image.into_rgb8())
}

fn decoder_limits() -> image::Limits {
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(16384);
    limits.max_image_height = Some(16384);
    limits.max_alloc = Some(128 << 20);
    limits
}

fn decode(mut decoder: impl ImageDecoder) -> Result<DynamicImage> {
    let (w, h) = decoder.dimensions();
    ensure!(
        w != 0 && h != 0 && u64::from(w) * u64::from(h) <= 16 << 20,
        "reference image exceeds the pixel limit"
    );
    decoder.set_limits(decoder_limits())?;
    let orientation = decoder.orientation()?;
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    Ok(image)
}

#[derive(clap::Args)]
pub(super) struct Addr {
    #[arg(long)]
    pub(super) device: Option<String>,
    #[arg(long, default_value = "127.0.0.1")]
    pub(super) host: IpAddr,
    #[arg(long, default_value_t = 8080)]
    pub(super) port: u16,
    #[arg(long, value_parser = super::parse_served_name)]
    pub(super) served_model_name: String,
    #[arg(long, value_parser = super::parse_served_name)]
    pub(super) model_alias: Vec<String>,
    #[arg(long)]
    model_revision: Option<String>,
    #[arg(long, default_value = "AMPWEAVE_API_TOKEN")]
    pub(super) api_token_env: String,
    #[arg(long)]
    pub(super) allow_unauthenticated: bool,
}

pub(super) struct Limits {
    pub default_size: Size,
    pub sizes: Vec<Size>,
    pub default_steps: usize,
    pub max_steps: usize,
    pub max_pixels: u32,
    pub max_references: usize,
}

pub(super) async fn serve<P>(
    addr: Addr,
    limits: Limits,
    load: impl FnOnce(&mut Gpu) -> Result<P> + Send + 'static,
    mut generate: impl FnMut(&Gpu, &P, &Job, &dyn Fn() -> bool) -> Result<ImageOutput, Failure>
    + Send
    + 'static,
) -> Result<()> {
    let token = std::env::var(&addr.api_token_env)
        .ok()
        .filter(|s| !s.is_empty());
    ensure!(
        addr.host.is_loopback() || token.is_some() || addr.allow_unauthenticated,
        "non-loopback serving requires an API token or --allow-unauthenticated"
    );
    let device = addr
        .device
        .or_else(|| std::env::var("CUDA_VISIBLE_DEVICES").ok())
        .context("specify --device or a GPU UUID in CUDA_VISIBLE_DEVICES")?;
    ensure!(
        device.starts_with("GPU-") && !device.contains(','),
        "expected a single GPU UUID"
    );
    ensure!(
        limits.sizes.is_empty() || limits.sizes.contains(&limits.default_size),
        "default size must be among the enabled sizes"
    );
    let listener = tokio::net::TcpListener::bind(SocketAddr::from((addr.host, addr.port)))
        .await
        .context("bind image HTTP server")?;
    let (tx, mut rx) = mpsc::channel::<Job>(1);
    let ready = Arc::new(AtomicBool::new(false));
    let stopping = Arc::new(AtomicBool::new(false));
    let (done, exited) = oneshot::channel::<()>();
    let (worker_ready, worker_stop) = (ready.clone(), stopping.clone());
    let owner = std::thread::Builder::new()
        .name("ampweave-image-cuda".into())
        .spawn(move || -> Result<()> {
            // Dropping the signal also wakes the server on load or device errors.
            let _done = done;
            let mut gpu = Gpu::open_ampweave(&device)?;
            let pipeline = load(&mut gpu)?;
            gpu.synchronize()?;
            worker_ready.store(!worker_stop.load(Ordering::Acquire), Ordering::Release);
            while let Some(mut job) = rx.blocking_recv() {
                if job.reply.is_closed() || worker_stop.load(Ordering::Acquire) {
                    continue;
                }
                job.start();
                let cancelled = || job.reply.is_closed() || worker_stop.load(Ordering::Acquire);
                let reply = generate(&gpu, &pipeline, &job, &cancelled);
                gpu.synchronize().context("drain image GPU work")?;
                job.complete(reply);
            }
            Ok(())
        })?;
    let service = image_http::router(
        Options {
            model: addr.served_model_name,
            aliases: addr.model_alias,
            revision: addr.model_revision,
            default_size: limits.default_size,
            sizes: limits.sizes,
            default_steps: limits.default_steps,
            max_steps: limits.max_steps,
            max_pixels: limits.max_pixels,
            max_references: limits.max_references,
        },
        token.as_deref(),
        tx,
        ready.clone(),
    );
    let served = axum::serve(listener, service)
        .with_graceful_shutdown(async move {
            tokio::select! { _ = super::shutdown_signal() => {}, _ = exited => {} }
            stopping.store(true, Ordering::Release);
            ready.store(false, Ordering::Release);
        })
        .await;
    let finished = tokio::task::spawn_blocking(move || owner.join())
        .await?
        .map_err(|_| anyhow::anyhow!("image worker panicked"))?;
    served?;
    finished
}
