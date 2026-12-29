//! Shared asynchronous video routes. The device worker owns cancellation cleanup.
use crate::{
    http::{auth, error},
    image_http::{ImageInput, Inline},
    metrics::{Prometheus, jobs},
};
use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, Path, State, rejection::JsonRejection},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::sync::mpsc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Size {
    pub width: u32,
    pub height: u32,
}

impl Size {
    pub fn parse(value: &str) -> Result<Self> {
        let (w, h) = value.split_once('x').context("use widthxheight")?;
        let (width, height): (u32, u32) = (w.parse()?, h.parse()?);
        ensure!(
            [width, height].into_iter().all(|v| v > 0 && v % 16 == 0),
            "video dimensions must be multiples of 16"
        );
        Ok(Self { width, height })
    }

    fn label(self) -> String {
        format!("{}x{}", self.width, self.height)
    }
}

pub fn frame_count(seconds: u64, fps: u32) -> Result<usize> {
    let n = seconds
        .checked_mul(u64::from(fps))
        .and_then(|v| v.checked_sub(1))
        .context("invalid video duration")?;
    let q = n / 4;
    let rounded = q + u64::from(n % 4 > 2 || (n % 4 == 2 && q % 2 == 1));
    Ok(rounded
        .checked_mul(4)
        .and_then(|v| v.checked_add(1))
        .context("video duration overflow")?
        .try_into()?)
}

pub struct Options {
    pub model: String,
    pub aliases: Vec<String>,
    pub default_size: Size,
    pub sizes: Vec<Size>,
    pub default_seconds: u64,
    pub fps: u32,
    pub image_conditioning: bool,
    pub text_conditioning: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum DurationInput {
    Numeric(u64),
    Text(String),
}

#[derive(Deserialize)]
struct Input {
    model: Option<String>,
    prompt: String,
    negative_prompt: Option<String>,
    size: Option<String>,
    seconds: Option<DurationInput>,
    seed: Option<u64>,
    first_frame: Option<Inline>,
    steps: Option<usize>,
    cfg: Option<f32>,
    shift: Option<f32>,
    boundary: Option<f64>,
}

pub struct Request {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub size: Size,
    pub seconds: u64,
    pub frames: usize,
    pub seed: u64,
    pub first_frame: Option<ImageInput>,
    pub steps: Option<usize>,
    pub cfg: Option<f32>,
    pub shift: Option<f32>,
    pub boundary: Option<f64>,
}

impl Input {
    fn resolve(self, options: &Options) -> Result<Request> {
        ensure!(
            self.model
                .as_ref()
                .is_none_or(|m| m == &options.model || options.aliases.contains(m)),
            "unknown video model"
        );
        let size = self
            .size
            .as_deref()
            .map(Size::parse)
            .transpose()?
            .unwrap_or(options.default_size);
        ensure!(
            options.sizes.is_empty() || options.sizes.contains(&size),
            "use a supported video size"
        );
        let seconds = match self.seconds {
            None => options.default_seconds,
            Some(DurationInput::Numeric(n)) => n,
            Some(DurationInput::Text(s)) => s.parse().context("invalid duration")?,
        };
        ensure!(
            seconds > 0 && !self.prompt.trim().is_empty(),
            "provide a prompt and positive duration"
        );
        ensure!(
            if self.first_frame.is_some() {
                options.image_conditioning
            } else {
                options.text_conditioning
            },
            "video input is not supported by this model"
        );
        ensure!(
            self.steps.is_none_or(|n| n >= 2)
                && self.cfg.is_none_or(|n| n.is_finite() && n >= 0.)
                && self.shift.is_none_or(|n| n.is_finite() && n > 0.)
                && self
                    .boundary
                    .is_none_or(|n| n.is_finite() && n > 0. && n < 1.),
            "invalid video sampling settings"
        );
        Ok(Request {
            prompt: self.prompt,
            negative_prompt: self.negative_prompt.filter(|s| !s.is_empty()),
            size,
            seconds,
            frames: frame_count(seconds, options.fps)?,
            seed: self.seed.unwrap_or(42),
            first_frame: self
                .first_frame
                .map(Inline::decode)
                .transpose()
                .context("invalid first frame")?,
            steps: self.steps,
            cfg: self.cfg,
            shift: self.shift,
            boundary: self.boundary,
        })
    }
}

pub struct VideoOutput {
    pub mp4: Bytes,
    pub metrics: Value,
}

#[derive(Clone, Copy)]
pub enum Failure {
    InvalidReference,
    SamplingSettings,
    Generation,
}

impl Failure {
    fn code(self) -> &'static str {
        match self {
            Self::InvalidReference => "invalid_reference",
            Self::SamplingSettings => "invalid_sampling",
            Self::Generation => "video_generation_failed",
        }
    }
}

struct Record {
    id: String,
    model: String,
    status: &'static str,
    phase: &'static str,
    progress: u8,
    created: u64,
    completed: Option<u64>,
    size: Size,
    seconds: u64,
    cancelled: Arc<AtomicBool>,
    failure: Option<Failure>,
    output: Option<VideoOutput>,
}

impl Record {
    fn busy(&self) -> bool {
        matches!(self.status, "queued" | "in_progress")
    }

    fn info(&self) -> Value {
        let mut value = json!({
            "id":self.id, "object":"video", "model":self.model, "status":self.status,
            "phase":self.phase, "progress":self.progress, "created_at":self.created,
            "size":self.size.label(), "seconds":self.seconds,
        });
        if let Some(at) = self.completed {
            value["completed_at"] = json!(at);
        }
        if let Some(output) = &self.output {
            value["ampweave"] = output.metrics.clone();
        }
        if let Some(failure) = self.failure {
            value["error"] = json!({
                "code":failure.code(), "message":"Video backend failed", "phase":self.phase,
            });
        }
        value
    }
}

#[derive(Default)]
pub struct Control {
    ready: AtomicBool,
    draining: AtomicBool,
    load_ms: AtomicU64,
    current: Mutex<Option<Record>>,
}

impl Control {
    pub fn loaded(&self, elapsed: Duration) {
        self.load_ms
            .store(elapsed.as_millis() as u64, Ordering::Relaxed);
        self.ready.store(true, Ordering::Release);
    }

    fn ready(&self) -> bool {
        self.ready.load(Ordering::Acquire) && !self.draining.load(Ordering::Acquire)
    }

    pub fn stop(&self) {
        self.draining.store(true, Ordering::Release);
        if let Some(record) = self.current.lock().unwrap().as_mut().filter(|r| r.busy()) {
            record.cancelled.store(true, Ordering::Release);
        }
    }
}

pub struct Job {
    pub request: Request,
    id: String,
    state: Arc<Control>,
    cancelled: Arc<AtomicBool>,
    activity: Option<jobs::Request>,
}

impl Job {
    pub fn start(&mut self) -> bool {
        let mut row = self.state.current.lock().unwrap();
        let Some(record) = row
            .as_mut()
            .filter(|r| r.id == self.id && r.status == "queued" && !self.cancelled())
        else {
            return false;
        };
        record.status = "in_progress";
        record.phase = "encoding_prompt";
        self.activity.as_mut().unwrap().start();
        true
    }

    pub fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    pub fn progress(&self, stage: &'static str, progress: u8) {
        if let Some(r) = self
            .state
            .current
            .lock()
            .unwrap()
            .as_mut()
            .filter(|r| r.id == self.id)
        {
            r.phase = stage;
            r.progress = r.progress.max(progress.min(99));
        }
    }

    /// Call after GPU work has drained, including failed or cancelled submissions.
    pub fn complete(mut self, result: Result<VideoOutput, Failure>) {
        let mut state = self.state.current.lock().unwrap();
        let mut success = false;
        if let Some(record) = state.as_mut().filter(|r| r.id == self.id) {
            if self.cancelled() {
                record.status = "cancelled";
            } else {
                match result {
                    Ok(output) => {
                        record.status = "completed";
                        record.progress = 100;
                        record.phase = "completed";
                        record.completed = Some(now());
                        record.output = Some(output);
                        success = true;
                    }
                    Err(failure) => {
                        record.status = "failed";
                        record.failure = Some(failure);
                    }
                }
            }
        }
        self.activity.take().unwrap().finish(success);
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        if self.activity.is_none() {
            return;
        }
        if let Some(r) = self
            .state
            .current
            .lock()
            .unwrap()
            .as_mut()
            .filter(|r| r.id == self.id && r.busy())
        {
            r.status = if self.cancelled() {
                "cancelled"
            } else {
                "failed"
            };
            if !self.cancelled() {
                r.failure = Some(Failure::Generation);
            }
        }
    }
}

struct Http {
    options: Options,
    key: Option<[u8; 32]>,
    tx: mpsc::Sender<Job>,
    control: Arc<Control>,
    activity: Arc<jobs::Activity>,
}

impl Http {
    fn ready(&self) -> bool {
        self.control.ready() && !self.tx.is_closed()
    }
}

pub fn router(
    options: Options,
    token: Option<&str>,
    tx: mpsc::Sender<Job>,
    control: Arc<Control>,
) -> Router {
    Router::new()
        .route("/healthz", get(|| async { StatusCode::OK }))
        .route("/readyz", get(ready))
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(models))
        .route("/v1/videos", post(submit))
        .route("/v1/videos/{id}", get(job).delete(cancel))
        .route("/v1/videos/{id}/content", get(content))
        .route("/v1/drain", post(drain))
        .layer(DefaultBodyLimit::max(32 << 20))
        .with_state(Arc::new(Http {
            options,
            key: token.map(|s| ampweave_core::sha_bytes(s.as_bytes())),
            tx,
            control,
            activity: Arc::default(),
        }))
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn no_store(mut response: Response) -> Response {
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

fn authorized(s: &Http, headers: &HeaderMap) -> Result<(), Response> {
    auth(s.key.as_ref(), headers)
        .then_some(())
        .ok_or_else(|| error(StatusCode::UNAUTHORIZED, "Invalid API token"))
}

async fn ready(State(s): State<Arc<Http>>) -> StatusCode {
    if s.ready() {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

async fn health(State(s): State<Arc<Http>>) -> Response {
    let status = if s.control.draining.load(Ordering::Acquire) {
        "draining"
    } else if s.tx.is_closed() {
        "failed"
    } else if s.ready() {
        "ready"
    } else {
        "loading"
    };
    let state = s.control.current.lock().unwrap();
    let busy = state.as_ref().filter(|r| r.busy());
    no_store(
        (
            if status == "ready" {
                StatusCode::OK
            } else {
                StatusCode::SERVICE_UNAVAILABLE
            },
            Json(json!({
                "status":status, "phase":busy.map_or(status, |r| r.phase), "model":s.options.model,
                "busy":busy.is_some(), "progress":state.as_ref().map_or(0, |r| r.progress),
                "load_seconds":s.control.load_ms.load(Ordering::Relaxed) as f64 / 1000.,
            })),
        )
            .into_response(),
    )
}

async fn metrics(State(s): State<Arc<Http>>, headers: HeaderMap) -> Response {
    if let Err(response) = authorized(&s, &headers) {
        return response;
    }
    let mut out = Prometheus::new(s.ready());
    s.activity.snapshot().report(&mut out);
    let progress = s
        .control
        .current
        .lock()
        .unwrap()
        .as_ref()
        .map_or(0, |r| r.progress);
    out.scalar("video_progress", u64::from(progress));
    out.response()
}

async fn models(State(s): State<Arc<Http>>, headers: HeaderMap) -> Response {
    if let Err(response) = authorized(&s, &headers) {
        return response;
    }
    let mut capabilities = Vec::new();
    if s.options.text_conditioning {
        capabilities.push("text_to_video");
    }
    if s.options.image_conditioning {
        capabilities.push("image_text_to_video");
    }
    Json(json!({"object":"list","data":[{"id":s.options.model,"object":"model","capabilities":capabilities}]})).into_response()
}

async fn submit(
    State(s): State<Arc<Http>>,
    headers: HeaderMap,
    data: Result<Json<Input>, JsonRejection>,
) -> Response {
    if let Err(response) = authorized(&s, &headers) {
        return response;
    }
    let Ok(Json(value)) = data else {
        return error(StatusCode::BAD_REQUEST, "Invalid video request");
    };
    let request = match value.resolve(&s.options) {
        Ok(value) => value,
        Err(e) => return error(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let id = format!("video_{:032x}", rand::random::<u128>());
    let cancelled = Arc::new(AtomicBool::new(false));
    let row = Record {
        id: id.clone(),
        model: s.options.model.clone(),
        status: "queued",
        phase: "queued",
        progress: 0,
        created: now(),
        completed: None,
        size: request.size,
        seconds: request.seconds,
        cancelled: cancelled.clone(),
        failure: None,
        output: None,
    };
    let response = row.info();
    let job = {
        let mut current = s.control.current.lock().unwrap();
        if !s.ready() {
            return error(
                StatusCode::SERVICE_UNAVAILABLE,
                "Video service is not ready",
            );
        }
        if current.as_ref().is_some_and(Record::busy) {
            return error(
                StatusCode::TOO_MANY_REQUESTS,
                "Video generation is already running",
            );
        }
        *current = Some(row);
        Job {
            request,
            id,
            state: s.control.clone(),
            cancelled,
            activity: Some(s.activity.accept()),
        }
    };
    if s.tx.try_send(job).is_err() {
        return error(StatusCode::SERVICE_UNAVAILABLE, "Video worker unavailable");
    }
    no_store((StatusCode::ACCEPTED, Json(response)).into_response())
}

async fn job(State(s): State<Arc<Http>>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    if let Err(response) = authorized(&s, &headers) {
        return response;
    }
    match s
        .control
        .current
        .lock()
        .unwrap()
        .as_ref()
        .filter(|r| r.id == id)
    {
        Some(value) => no_store(Json(value.info()).into_response()),
        None => error(StatusCode::NOT_FOUND, "Unknown video"),
    }
}

async fn content(
    State(s): State<Arc<Http>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if let Err(response) = authorized(&s, &headers) {
        return response;
    }
    match s
        .control
        .current
        .lock()
        .unwrap()
        .as_ref()
        .filter(|r| r.id == id)
    {
        Some(record) => match &record.output {
            Some(value) => {
                no_store(([(header::CONTENT_TYPE, "video/mp4")], value.mp4.clone()).into_response())
            }
            None => error(StatusCode::CONFLICT, "Video is not complete"),
        },
        None => error(StatusCode::NOT_FOUND, "Unknown video"),
    }
}

async fn cancel(
    State(s): State<Arc<Http>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if let Err(response) = authorized(&s, &headers) {
        return response;
    }
    let mut current = s.control.current.lock().unwrap();
    let Some(r) = current.as_mut().filter(|r| r.id == id) else {
        return error(StatusCode::NOT_FOUND, "Unknown video");
    };
    r.cancelled.store(true, Ordering::Release);
    r.output = None;
    if r.status == "completed" {
        r.status = "deleted";
    }
    no_store(Json(json!({"id":id,"object":"video.deleted","deleted":true})).into_response())
}

async fn drain(State(s): State<Arc<Http>>, headers: HeaderMap) -> Response {
    if let Err(response) = authorized(&s, &headers) {
        return response;
    }
    s.control.draining.store(true, Ordering::Release);
    Json(json!({"draining":true})).into_response()
}
