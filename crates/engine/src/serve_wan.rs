use super::serve_image;
use ampweave::video_http::{self, Control, Failure, Job, Options, Size, VideoOutput};
use ampweave::video_mp4 as mp4;
use ampweave_core::wan::{Schedule, Task};
use ampweave_cuda::native::{
    Gpu,
    wan::{ExpertFiles, VideoFiles, VideoPipeline, VideoProgress, VideoRequest, VideoSettings},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use image::RgbImage;
use serde_json::json;
use std::{net::SocketAddr, path::PathBuf, sync::Arc, time::Instant};
use tokio::sync::{mpsc, oneshot};

#[derive(Clone, Copy, clap::ValueEnum)]
enum SamplingPreset {
    Original,
    Remix,
}

#[derive(clap::Args)]
pub(super) struct Args {
    #[command(flatten)]
    addr: serve_image::Addr,
    #[arg(long, requires = "t2v_low")]
    t2v_high: Option<PathBuf>,
    #[arg(long, requires = "t2v_high")]
    t2v_low: Option<PathBuf>,
    #[arg(long, requires = "i2v_low")]
    i2v_high: Option<PathBuf>,
    #[arg(long, requires = "i2v_high")]
    i2v_low: Option<PathBuf>,
    #[arg(long)]
    text_encoder: PathBuf,
    #[arg(long)]
    vae: PathBuf,
    #[arg(long, default_value = "ffmpeg")]
    ffmpeg: PathBuf,
    #[arg(long, default_value = "1280x720", value_parser = Size::parse)]
    default_size: Size,
    #[arg(long, value_parser = Size::parse)]
    size: Vec<Size>,
    #[arg(long, default_value_t = 16)]
    fps: u32,
    #[arg(long, default_value_t = 5)]
    default_seconds: u64,
    #[arg(long, default_value_t = 5)]
    chunk_seconds: u64,
    #[arg(long, default_value_t = 1024)]
    projection_rows: usize,
    #[arg(long, default_value_t = 2048)]
    vae_rows: usize,
    /// Default flow schedule; request sampling options still override it.
    #[arg(long, value_enum, default_value = "original")]
    sampling_preset: SamplingPreset,
}

struct OutputSettings {
    ffmpeg: PathBuf,
    fps: u32,
    chunk_frames: usize,
    projection_rows: usize,
    vae_rows: usize,
    preset: SamplingPreset,
}

pub(super) async fn serve(args: Args) -> Result<()> {
    let token = std::env::var(&args.addr.api_token_env)
        .ok()
        .filter(|s| !s.is_empty());
    ensure!(
        args.addr.host.is_loopback() || token.is_some() || args.addr.allow_unauthenticated,
        "non-loopback serving requires an API token or --allow-unauthenticated"
    );
    let device = super::resolve_serve_device(args.addr.device.clone())?;
    let chunk_frames = video_http::frame_count(args.chunk_seconds, args.fps)?;
    video_http::frame_count(args.default_seconds, args.fps)?;
    ensure!(
        (args.size.is_empty() || args.size.contains(&args.default_size))
            && args.projection_rows > 0
            && args.vae_rows > 0,
        "invalid Wan serving settings"
    );
    let bind = SocketAddr::from((args.addr.host, args.addr.port));
    let listener = tokio::net::TcpListener::bind(bind)
        .await
        .context("bind video HTTP server")?;
    let control = Arc::new(Control::default());
    let owner_control = control.clone();
    let (tx, mut rx) = mpsc::channel::<Job>(1);
    let (finished, exited) = oneshot::channel::<()>();
    let options = Options {
        model: args.addr.served_model_name.clone(),
        aliases: args.addr.model_alias.clone(),
        default_size: args.default_size,
        sizes: args.size.clone(),
        default_seconds: args.default_seconds,
        fps: args.fps,
        image_conditioning: args.i2v_high.is_some(),
        text_conditioning: args.t2v_high.is_some(),
    };
    let owner = std::thread::Builder::new()
        .name("ampweave-wan-cuda".into())
        .spawn(move || -> Result<()> {
            let _finished = finished;
            let started = Instant::now();
            mp4::check(&args.ffmpeg)?;
            let gpu = Gpu::open_ampweave(&device)?;
            gpu.full_precision_reduction(true)?;
            let inferred = VideoPipeline::load(
                &gpu,
                VideoFiles {
                    text_to_video: args
                        .t2v_high
                        .as_deref()
                        .zip(args.t2v_low.as_deref())
                        .map(|(high, low)| ExpertFiles { high, low }),
                    image_to_video: args
                        .i2v_high
                        .as_deref()
                        .zip(args.i2v_low.as_deref())
                        .map(|(high, low)| ExpertFiles { high, low }),
                    text: &args.text_encoder,
                    vae: &args.vae,
                },
            )?;
            gpu.synchronize()?;
            let output = OutputSettings {
                ffmpeg: args.ffmpeg,
                fps: args.fps,
                chunk_frames,
                projection_rows: args.projection_rows,
                vae_rows: args.vae_rows,
                preset: args.sampling_preset,
            };
            owner_control.loaded(started.elapsed());
            while let Some(mut job) = rx.blocking_recv() {
                let result = if job.start() {
                    generate(&gpu, &inferred, &job, &output)
                } else {
                    Err(Failure::Generation)
                };
                gpu.synchronize().context("drain video GPU work")?;
                job.complete(result);
            }
            Ok(())
        })?;
    let service = video_http::router(options, token.as_deref(), tx, control.clone());
    let served = axum::serve(listener, service)
        .with_graceful_shutdown(async move {
            tokio::select! { _ = super::shutdown_signal() => {}, _ = exited => {} }
            control.stop();
        })
        .await;
    let finished = tokio::task::spawn_blocking(move || owner.join())
        .await?
        .map_err(|_| anyhow::anyhow!("video worker panicked"))?;
    served?;
    finished
}

fn generate(
    g: &Gpu,
    model: &VideoPipeline,
    job: &Job,
    output: &OutputSettings,
) -> Result<VideoOutput, Failure> {
    let started = Instant::now();
    let r = &job.request;
    let Size { width, height } = r.size;
    let task = if r.first_frame.is_some() {
        Task::ImageToVideo
    } else {
        Task::TextToVideo
    };
    let mut settings = match output.preset {
        SamplingPreset::Original => VideoSettings::for_task(task),
        SamplingPreset::Remix => VideoSettings::remix(task),
    };
    settings.steps = r.steps.unwrap_or(settings.steps);
    settings.shift = r.shift.unwrap_or(settings.shift);
    settings.split = r.boundary.unwrap_or(settings.split);
    if let Some(scale) = r.cfg {
        settings.guidance = [scale; 2];
    }
    let schedule = Schedule::simple(settings.steps, settings.shift, settings.split)
        .map_err(|_| Failure::SamplingSettings)?;
    let first_frame = r
        .first_frame
        .as_ref()
        .map(|input| {
            let rgb =
                serve_image::decode_reference(input).map_err(|_| Failure::InvalidReference)?;
            g.upload(&center_resize(&rgb, width, height))
                .map_err(|_| Failure::Generation)
        })
        .transpose()?;
    let mut writer = mp4::Mp4::new(&output.ffmpeg, width, height, output.fps)
        .map_err(|_| Failure::Generation)?;
    let mut frames = 0;
    let mut chunks = 0;
    let mut rgb = Vec::new();
    model
        .generate_controlled(
            g,
            &VideoRequest {
                prompt: &r.prompt,
                negative_prompt: r.negative_prompt.as_deref(),
                image: first_frame.as_ref(),
                width: width as usize,
                height: height as usize,
                frames: r.frames,
                chunk_frames: output.chunk_frames,
                seed: r.seed,
                settings: Some(settings),
                projection_rows: output.projection_rows,
                vae_rows: output.vae_rows,
            },
            &|| job.cancelled(),
            |phase| {
                ensure!(!job.cancelled(), "video cancelled");
                match phase {
                    VideoProgress::Encoding => job.progress("encoding_prompt", 0),
                    VideoProgress::EncodingImage => job.progress("encoding_image", 0),
                    VideoProgress::LoadingExpert { low_noise_expert } => job.progress(
                        if low_noise_expert {
                            "loading_low_noise_expert"
                        } else {
                            "loading_high_noise_expert"
                        },
                        0,
                    ),
                    VideoProgress::StartingSampling => job.progress("sampling", 0),
                    VideoProgress::Sampling {
                        completed, total, ..
                    } => job.progress("sampling", (completed as u128 * 95 / total as u128) as u8),
                    VideoProgress::Decoding => {
                        chunks += 1;
                        job.progress("decoding_video", 0);
                    }
                }
                Ok(())
            },
            |group| {
                ensure!(!job.cancelled(), "video cancelled");
                let [n, h, w] = group.shape;
                ensure!(
                    (h, w) == (height as usize, width as usize),
                    "incorrect Wan RGB dimensions"
                );
                let pixels = g.download(&group.rgb)?;
                rgb.clear();
                rgb.reserve(pixels.len());
                for word in pixels {
                    let raw = bf16::from_bits(word).to_f32();
                    ensure!(raw.is_finite(), "non-finite Wan RGB value");
                    rgb.push((((raw + 1.) * 0.5).clamp(0., 1.) * 255.).round_ties_even() as u8);
                }
                writer.write(&rgb)?;
                frames += n;
                Ok(())
            },
        )
        .map_err(|_| Failure::Generation)?;
    if frames != r.frames || job.cancelled() {
        return Err(Failure::Generation);
    }
    job.progress("encoding_mp4", 99);
    let mp4 = writer.finish().map_err(|_| Failure::Generation)?;
    Ok(VideoOutput {
        mp4,
        metrics: json!({
            "generation_seconds":started.elapsed().as_secs_f64(),
            "native_size":[width,height], "frames":frames, "chunks":chunks,
            "mode":if first_frame.is_some() { "i2v" } else { "t2v" },
            "steps":settings.steps, "switch_step":schedule.low_noise_start,
        }),
    })
}

fn center_resize(image: &RgbImage, width: u32, height: u32) -> Vec<f32> {
    let (w, h) = image.dimensions();
    let old = f64::from(w) / f64::from(h);
    let target = f64::from(width) / f64::from(height);
    let x = if old > target {
        ((f64::from(w) * (1. - target / old)) / 2.).round_ties_even() as u32
    } else {
        0
    };
    let y = if old < target {
        ((f64::from(h) * (1. - old / target)) / 2.).round_ties_even() as u32
    } else {
        0
    };
    let x = x.min((w - 1) / 2);
    let y = y.min((h - 1) / 2);
    let (iw, ih) = (w - 2 * x, h - 2 * y);
    let coordinate = |out, n, src| -> (u32, u32, f32) {
        let position = ((out as f32 + 0.5) * (src as f32 / n as f32) - 0.5).max(0.);
        let k = (position as u32).min(src - 1);
        (k, (k + 1).min(src - 1), position - k as f32)
    };
    let mut rgb = Vec::with_capacity(width as usize * height as usize * 3);
    for j in 0..height {
        let (j0, j1, fy) = coordinate(j, height, ih);
        for i in 0..width {
            let (i0, i1, fx) = coordinate(i, width, iw);
            for c in 0..3 {
                let pixel = |i, j| f32::from(image.get_pixel(x + i, y + j)[c]) / 255.;
                let top = pixel(i0, j0) * (1. - fx) + pixel(i1, j0) * fx;
                let bottom = pixel(i0, j1) * (1. - fx) + pixel(i1, j1) * fx;
                rgb.push(top * (1. - fy) + bottom * fy);
            }
        }
    }
    rgb
}
