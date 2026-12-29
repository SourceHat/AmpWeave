//! Image generation and edit endpoints. A job holds the slot until device work drains.
use crate::{
    http::{auth, error},
    metrics::{Prometheus, jobs},
};
use anyhow::{Result, ensure};
use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, FromRequest, Multipart, Request, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use base64::{Engine, engine::general_purpose::STANDARD};
use image::ImageFormat;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};

const BODY_LIMIT: usize = 64 << 20;
const MAX_REFERENCE_BYTES: usize = 10 << 20;
pub const DEFAULT_MAX_PIXELS: u32 = 6 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
    pub width: u32,
    pub height: u32,
}

impl Size {
    pub fn parse(value: &str) -> Result<Self> {
        Self::parse_bounded(value, DEFAULT_MAX_PIXELS)
    }

    pub fn parse_bounded(value: &str, max_pixels: u32) -> Result<Self> {
        let (w, h) = value
            .split_once('x')
            .ok_or_else(|| anyhow::anyhow!("use widthxheight"))?;
        ensure!(
            [w, h]
                .into_iter()
                .all(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit())),
            "invalid image size"
        );
        let (width, height) = (w.parse::<u32>()?, h.parse::<u32>()?);
        ensure!(
            [width, height]
                .into_iter()
                .all(|d| (32..=4096).contains(&d) && d % 32 == 0)
                && width * height <= max_pixels,
            "unsupported image size"
        );
        Ok(Self { width, height })
    }
}

pub struct ImageInput {
    pub bytes: Bytes,
    pub format: ImageFormat,
}

pub struct ImageRequest {
    pub prompt: String,
    pub size: Size,
    pub seed: u64,
    pub steps: usize,
    pub references: Vec<ImageInput>,
}

pub struct ImageOutput {
    pub png: Vec<u8>,
    pub mode: &'static str,
    pub generation_seconds: f64,
}

pub enum Failure {
    InvalidReference,
    Generation,
}

pub struct Job {
    pub request: ImageRequest,
    pub reply: oneshot::Sender<Result<ImageOutput, Failure>>,
    activity: jobs::Request,
    slot: OwnedSemaphorePermit,
}

impl Job {
    pub fn start(&mut self) {
        self.activity.start();
    }

    pub fn complete(self, result: Result<ImageOutput, Failure>) {
        self.activity.finish(result.is_ok());
        drop(self.slot);
        let _ = self.reply.send(result);
    }
}

pub struct Options {
    pub model: String,
    pub aliases: Vec<String>,
    pub revision: Option<String>,
    pub default_size: Size,
    pub sizes: Vec<Size>,
    pub default_steps: usize,
    pub max_steps: usize,
    pub max_pixels: u32,
    pub max_references: usize,
}

struct Http {
    options: Options,
    key: Option<[u8; 32]>,
    jobs: mpsc::Sender<Job>,
    slot: Arc<Semaphore>,
    ready: Arc<AtomicBool>,
    activity: Arc<jobs::Activity>,
}

impl Http {
    fn ready(&self) -> bool {
        self.ready.load(Ordering::Acquire) && !self.jobs.is_closed()
    }
}

pub fn router(
    options: Options,
    token: Option<&str>,
    jobs: mpsc::Sender<Job>,
    ready: Arc<AtomicBool>,
) -> Router {
    Router::new()
        .route("/healthz", get(|| async { StatusCode::OK }))
        .route("/readyz", get(ready_status))
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(models))
        .route("/v1/images/generations", post(generation))
        .route("/v1/images/edits", post(edit))
        .layer(DefaultBodyLimit::max(BODY_LIMIT))
        .with_state(Arc::new(Http {
            options,
            key: token.map(|s| ampweave_core::sha_bytes(s.as_bytes())),
            jobs,
            slot: Arc::new(Semaphore::new(1)),
            ready,
            activity: Arc::default(),
        }))
}

async fn ready_status(State(s): State<Arc<Http>>) -> StatusCode {
    if s.ready() {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

async fn health(State(s): State<Arc<Http>>) -> Response {
    let status = if s.ready() {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        status,
        Json(json!({
            "status": if s.ready() { "ready" } else { "loading" },
            "model": s.options.model,
            "model_revision": s.options.revision,
            "busy": s.slot.available_permits() == 0,
        })),
    )
        .into_response()
}

async fn models(State(s): State<Arc<Http>>, headers: axum::http::HeaderMap) -> Response {
    if !auth(s.key.as_ref(), &headers) {
        return error(StatusCode::UNAUTHORIZED, "Invalid API token");
    }
    let mut capabilities = vec!["image_generation"];
    if s.options.max_references > 0 {
        capabilities.push("image_editing");
    }
    Json(json!({
        "object":"list",
        "data":[{"id":s.options.model,"object":"model","capabilities":capabilities}]
    }))
    .into_response()
}

async fn metrics(State(s): State<Arc<Http>>, headers: axum::http::HeaderMap) -> Response {
    if !auth(s.key.as_ref(), &headers) {
        return error(StatusCode::UNAUTHORIZED, "Invalid API token");
    }
    let mut out = Prometheus::new(s.ready());
    s.activity.snapshot().report(&mut out);
    out.response()
}

#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum Inline {
    Data(String),
    Object(InlineObject),
}

#[derive(Deserialize)]
pub(crate) struct InlineObject {
    b64_json: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum References {
    One(Inline),
    List(Vec<Inline>),
}

#[derive(Deserialize)]
struct Input {
    model: Option<String>,
    prompt: String,
    size: Option<String>,
    n: Option<u32>,
    seed: Option<u64>,
    steps: Option<usize>,
    response_format: Option<String>,
    image: Option<References>,
    images: Option<References>,
}

fn format(media: &str) -> Option<ImageFormat> {
    match media {
        "image/png" => Some(ImageFormat::Png),
        "image/jpeg" => Some(ImageFormat::Jpeg),
        "image/webp" => Some(ImageFormat::WebP),
        _ => None,
    }
}

fn reference(bytes: Bytes, declared: Option<ImageFormat>) -> Result<ImageInput> {
    ensure!(
        !bytes.is_empty() && bytes.len() <= MAX_REFERENCE_BYTES,
        "Invalid reference size"
    );
    let format = image::guess_format(&bytes)?;
    ensure!(
        matches!(
            format,
            ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP
        ) && declared.is_none_or(|d| d == format),
        "Reference must contain PNG, JPEG or WebP data"
    );
    Ok(ImageInput { bytes, format })
}

impl Inline {
    pub(crate) fn decode(self) -> Result<ImageInput> {
        let data = match self {
            Self::Data(s) => s,
            Self::Object(obj) => obj.b64_json,
        };
        let (bytes, mime) = match data.strip_prefix("data:") {
            Some(rest) => {
                let (media, encoded) = rest
                    .split_once(";base64,")
                    .ok_or_else(|| anyhow::anyhow!("Invalid image data URL"))?;
                (
                    encoded,
                    Some(format(media).ok_or_else(|| anyhow::anyhow!("Unsupported image format"))?),
                )
            }
            None => (data.as_str(), None),
        };
        ensure!(
            !bytes.is_empty() && bytes.len() <= 4 * MAX_REFERENCE_BYTES.div_ceil(3),
            "Invalid encoded reference size"
        );
        reference(Bytes::from(STANDARD.decode(bytes)?), mime)
    }
}

impl Input {
    fn validate(self, options: &Options, mut references: Vec<ImageInput>) -> Result<ImageRequest> {
        ensure!(
            self.model
                .is_none_or(|name| name == options.model || options.aliases.contains(&name)),
            "Unknown image model"
        );
        ensure!(!self.prompt.trim().is_empty(), "Provide a nonempty prompt");
        ensure!(
            self.n.unwrap_or(1) == 1,
            "One image per request is supported"
        );
        ensure!(
            self.response_format.is_none_or(|f| f == "b64_json"),
            "Use b64_json"
        );
        let size = self
            .size
            .as_deref()
            .map(|size| Size::parse_bounded(size, options.max_pixels))
            .transpose()?
            .unwrap_or(options.default_size);
        ensure!(
            options.sizes.is_empty() || options.sizes.contains(&size),
            "Unsupported image dimensions"
        );
        let seed = self.seed.unwrap_or(42);
        let steps = self.steps.unwrap_or(options.default_steps);
        ensure!(
            seed < (1u64 << 63) && (1..=options.max_steps).contains(&steps),
            "Invalid seed or steps"
        );
        ensure!(
            self.image.is_none() || self.images.is_none(),
            "Use image or images"
        );
        if let Some(values) = self.image.or(self.images) {
            let values = match values {
                References::One(image) => vec![image],
                References::List(images) => images,
            };
            ensure!(
                !values.is_empty()
                    && values.len() <= options.max_references.saturating_sub(references.len()),
                "Unsupported number of reference images"
            );
            for image in values {
                references.push(image.decode()?);
            }
        }
        Ok(ImageRequest {
            prompt: self.prompt,
            size,
            seed,
            steps,
            references,
        })
    }
}

async fn extract(s: &Arc<Http>, req: Request) -> Result<(Input, Vec<ImageInput>)> {
    let media = req
        .headers()
        .get(header::CONTENT_TYPE)
        .map(|v| v.to_str())
        .transpose()?;
    match media
        .unwrap_or("application/json")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
    {
        "application/json" => {
            let body = Bytes::from_request(req, s).await?;
            let input: Input = serde_json::from_slice(&body)?;
            ensure!(
                body.len() <= 65536 || input.image.is_some() || input.images.is_some(),
                "Text-only request is too large"
            );
            Ok((input, Vec::new()))
        }
        "multipart/form-data" => {
            let mut parts = Multipart::from_request(req, s).await?;
            let mut values = Map::new();
            let mut refs = Vec::new();
            while let Some(mut part) = parts.next_field().await? {
                let name = part
                    .name()
                    .ok_or_else(|| anyhow::anyhow!("Missing field name"))?
                    .to_owned();
                if matches!(name.as_str(), "image" | "image[]") {
                    ensure!(
                        refs.len() < s.options.max_references,
                        "Too many reference images"
                    );
                    let mime = part
                        .content_type()
                        .and_then(format)
                        .ok_or_else(|| anyhow::anyhow!("Unsupported image upload type"))?;
                    refs.push(reference(
                        part_bytes(&mut part, MAX_REFERENCE_BYTES).await?,
                        Some(mime),
                    )?);
                } else if matches!(
                    name.as_str(),
                    "model" | "prompt" | "size" | "response_format" | "n" | "seed" | "steps"
                ) {
                    ensure!(
                        part.file_name().is_none() && !values.contains_key(&name),
                        "Repeated or invalid form field"
                    );
                    let data = part_bytes(&mut part, 65536).await?;
                    let value = std::str::from_utf8(&data)?;
                    let value = match name.as_str() {
                        "n" | "seed" | "steps" => Value::from(value.parse::<u64>()?),
                        _ => Value::from(value),
                    };
                    values.insert(name, value);
                }
            }
            Ok((serde_json::from_value(Value::Object(values))?, refs))
        }
        _ => anyhow::bail!("Use application/json or multipart/form-data"),
    }
}

async fn part_bytes(part: &mut axum::extract::multipart::Field<'_>, max: usize) -> Result<Bytes> {
    let mut data = Vec::new();
    while let Some(chunk) = part.chunk().await? {
        ensure!(
            chunk.len() <= max - data.len(),
            "Image form field is too large"
        );
        data.extend_from_slice(&chunk);
    }
    Ok(Bytes::from(data))
}

async fn generation(State(s): State<Arc<Http>>, req: Request) -> Response {
    submit(s, req, false).await
}

async fn edit(State(s): State<Arc<Http>>, req: Request) -> Response {
    submit(s, req, true).await
}

async fn submit(s: Arc<Http>, req: Request, is_edit: bool) -> Response {
    if !auth(s.key.as_ref(), req.headers()) {
        return error(StatusCode::UNAUTHORIZED, "Invalid API token");
    }
    if !s.ready() {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Image backend is not ready",
        );
    }
    if is_edit && s.options.max_references == 0 {
        return error(
            StatusCode::BAD_REQUEST,
            "This model does not support image editing",
        );
    }
    let Ok((input, uploaded)) = extract(&s, req).await else {
        return error(StatusCode::BAD_REQUEST, "Invalid image request body");
    };
    let Ok(request) = input.validate(&s.options, uploaded) else {
        return error(StatusCode::BAD_REQUEST, "Invalid image request parameters");
    };
    if is_edit && request.references.is_empty() {
        return error(StatusCode::BAD_REQUEST, "An edit needs a reference image");
    }
    let Ok(slot) = s.slot.clone().try_acquire_owned() else {
        return error(
            StatusCode::TOO_MANY_REQUESTS,
            "Image generation is already running",
        );
    };
    let (reply, response) = oneshot::channel();
    let Size { width, height } = request.size;
    let (seed, steps, count) = (request.seed, request.steps, request.references.len());
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let Ok(admit) = s.jobs.try_reserve() else {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Image backend is not ready",
        );
    };
    admit.send(Job {
        request,
        reply,
        activity: s.activity.accept(),
        slot,
    });
    match response.await {
        Ok(Ok(output)) => Json(json!({
            "created": created,
            "data": [{"b64_json": STANDARD.encode(output.png)}],
            "ampweave": {
                "model": s.options.model, "width": width, "height": height, "seed": seed,
                "steps": steps, "input_image_count": count, "mode": output.mode,
                "generation_seconds": output.generation_seconds,
            }
        }))
        .into_response(),
        Ok(Err(Failure::InvalidReference)) => {
            error(StatusCode::BAD_REQUEST, "Invalid reference image")
        }
        Ok(Err(Failure::Generation)) => {
            error(StatusCode::INTERNAL_SERVER_ERROR, "Image generation failed")
        }
        Err(_) => error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Image backend is not ready",
        ),
    }
}
