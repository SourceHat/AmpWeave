use crate::{
    metrics::Prometheus,
    protocol::{
        ChatRequest, CompletionRequest, Hy4Options, Options, OutputFormat, StopFilter, ToolDialect,
    },
    worker::{AdmissionError, Command, Done, Frame, LengthLimit, Lifecycle, Metrics, Times},
};
use ampweave_core::{
    ampweave::vision::{IMAGE_TOKEN, ImageInput, ImageRejection, PlannedImage},
    chat::{ChatTokenizer, Message, text_part},
    scheduler::{MAX_QUEUE, PromptTokens, Reject},
};
use axum::{
    Json, Router,
    body::HttpBody,
    extract::{DefaultBodyLimit, FromRequest, Request, State},
    http::{HeaderMap, StatusCode},
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
    routing::{get, post},
};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, VecDeque},
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};

mod choices;
#[cfg(test)]
mod image_tests;
mod responses;
mod text_tokens;
mod vision_memo;
use choices::{Event as ChoiceEvent, Feed as ChoiceFeed};
use text_tokens::TextTokenMemo;

const TOKEN_WORKERS: usize = 4;
const CPU_IMAGE_INTAKE: usize = 4;
const BODY_TIMEOUT: Duration = Duration::from_secs(30);
// An uncompressible 8K RGBA screenshot takes about 169 MiB in base64.
const VISION_BODY_BYTES: usize = 256 << 20;
const INTAKE_UNIT: usize = 16 << 20;

#[derive(Clone, Copy, Default)]
pub struct ThinkingSamplingDefaults {
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<u32>,
}

impl ThinkingSamplingDefaults {
    pub fn new(temperature: Option<f64>, top_p: Option<f64>) -> anyhow::Result<Self> {
        anyhow::ensure!(
            temperature.is_none_or(|value| value.is_finite() && value >= 0.),
            "default thinking temperature must be finite and nonnegative"
        );
        anyhow::ensure!(
            top_p.is_none_or(|value| value > 0. && value <= 1.),
            "default thinking top_p must be greater than zero and at most one"
        );
        Ok(Self {
            temperature,
            top_p,
            top_k: None,
        })
    }

    pub fn with_top_k(mut self, top_k: Option<u32>) -> Self {
        self.top_k = top_k;
        self
    }

    fn fill_missing(self, object: &mut serde_json::Map<String, Value>) {
        for (name, value) in [("temperature", self.temperature), ("top_p", self.top_p)] {
            if let Some(value) = value
                && object.get(name).is_none_or(Value::is_null)
            {
                object.insert(name.to_owned(), json!(value));
            }
        }
        if let Some(value) = self.top_k
            && object.get("top_k").is_none_or(Value::is_null)
        {
            object.insert("top_k".into(), json!(value));
        }
    }
}

pub struct Http {
    tokenizer: Arc<ChatTokenizer>,
    text_tokens: TextTokenMemo,
    vision_memo: vision_memo::VisionMemo,
    vision_hits: AtomicU64,
    commands: mpsc::Sender<Command>,
    token_workers: Arc<Semaphore>,
    image_intake: Arc<Semaphore>,
    image_worker: Arc<Semaphore>,
    image_rows: Arc<Semaphore>,
    intake: Arc<Semaphore>,
    model: String,
    aliases: Vec<String>,
    thinking_sampling: ThinkingSamplingDefaults,
    context: usize,
    scope: [u8; 32],
    api_key: Option<[u8; 32]>,
    next_id: AtomicU64,
    pub metrics: Arc<Metrics>,
}

impl Http {
    pub fn new(
        tokenizer: Arc<ChatTokenizer>,
        commands: mpsc::Sender<Command>,
        model: String,
        context: usize,
        pack: &str,
        token: Option<&str>,
        metrics: Arc<Metrics>,
    ) -> Self {
        let api_key: Option<[u8; 32]> = token.map(|key| Sha256::digest(key.as_bytes()).into());
        let mut digest = Sha256::new();
        digest.update(pack.as_bytes());
        digest.update(tokenizer.tokenizer_sha256.as_bytes());
        digest.update(tokenizer.template_sha256.as_bytes());
        digest.update(api_key.unwrap_or_default());
        Self {
            tokenizer,
            text_tokens: TextTokenMemo::default(),
            vision_memo: vision_memo::VisionMemo::default(),
            vision_hits: AtomicU64::new(0),
            commands,
            token_workers: Arc::new(Semaphore::new(TOKEN_WORKERS)),
            image_intake: Arc::new(Semaphore::new(CPU_IMAGE_INTAKE)),
            image_worker: Arc::new(Semaphore::new(1)),
            // Bound host payloads queued behind the decoder, even for highly
            // compressed screenshots. A single request can use the full context.
            image_rows: Arc::new(Semaphore::new(context.min(Semaphore::MAX_PERMITS))),
            intake: Arc::new(Semaphore::new(MAX_QUEUE + TOKEN_WORKERS)),
            model,
            aliases: Vec::new(),
            thinking_sampling: ThinkingSamplingDefaults::default(),
            context,
            scope: digest.finalize().into(),
            api_key,
            next_id: AtomicU64::new(1),
            metrics,
        }
    }

    pub fn with_model_aliases(mut self, aliases: Vec<String>) -> Self {
        for alias in aliases {
            if !self.accepts_model(&alias) {
                self.aliases.push(alias);
            }
        }
        self
    }

    pub fn with_thinking_sampling(mut self, defaults: ThinkingSamplingDefaults) -> Self {
        self.thinking_sampling = defaults;
        self
    }

    fn accepts_model(&self, name: &str) -> bool {
        self.model == name || self.aliases.iter().any(|alias| alias == name)
    }

    fn encode_text(&self, scope: [u8; 32], text: &str) -> anyhow::Result<PromptTokens> {
        let (ids, reused) =
            self.text_tokens
                .encode(scope, text, self.tokenizer.text_boundaries(), |s| {
                    self.tokenizer.encode(s)
                })?;
        if reused.exact {
            self.metrics.tokenization_cache_hits.fetch_add(1, Relaxed);
        } else if reused.prefix != 0 {
            self.metrics
                .tokenization_prefix_tokens
                .fetch_add(reused.prefix as u64, Relaxed);
        }
        Ok(ids)
    }

    fn body_limit(&self) -> usize {
        let text = self.context.saturating_mul(16).saturating_add(4 << 20);
        if self.tokenizer.vision().is_some() || self.tokenizer.reasoning_vision().is_some() {
            text.max(VISION_BODY_BYTES)
        } else if self.tokenizer.is_inkling() || self.tokenizer.uses_reasoning_chat() {
            text
        } else {
            2 << 20
        }
    }

    pub fn router(self) -> Router {
        let inkling = self.tokenizer.is_inkling();
        let hybrid = self.tokenizer.uses_reasoning_chat();
        let chat_route = if inkling {
            post(chat_inkling)
        } else if hybrid {
            post(chat_reasoning)
        } else {
            post(chat)
        };
        let body_limit = self.body_limit();
        Router::new()
            .route("/healthz", get(|| async { StatusCode::OK }))
            .route("/health", get(health))
            .route("/readyz", get(ready))
            .route("/metrics", get(metrics))
            .route("/v1/models", get(models))
            .route("/v1/chat/completions", chat_route)
            .route("/v1/completions", post(rendered))
            .route("/v1/responses", post(respond))
            .layer(DefaultBodyLimit::max(body_limit))
            .with_state(Arc::new(self))
    }

    fn auth(&self, headers: &HeaderMap) -> bool {
        auth(self.api_key.as_ref(), headers)
    }

    fn is_ready(&self) -> bool {
        self.metrics.ready() && !self.commands.is_closed()
    }

    fn lifecycle(&self) -> Lifecycle {
        if self.commands.is_closed() {
            Lifecycle::Stopped
        } else {
            self.metrics.lifecycle()
        }
    }
}

pub(crate) fn auth(key: Option<&[u8; 32]>, headers: &HeaderMap) -> bool {
    let Some(key) = key else {
        return true;
    };
    let Some(token) = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
    else {
        return false;
    };
    let actual = ampweave_core::sha_bytes(token.as_bytes());
    key.iter()
        .zip(actual)
        .fold(0, |diff, (a, b)| diff | (*a ^ b))
        == 0
}

pub(crate) fn error(status: StatusCode, message: impl Into<String>) -> Response {
    let kind = match status {
        StatusCode::UNPROCESSABLE_ENTITY => "invalid_model_output",
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
        StatusCode::BAD_REQUEST | StatusCode::REQUEST_TIMEOUT | StatusCode::PAYLOAD_TOO_LARGE => {
            "invalid_request_error"
        }
        StatusCode::UNAUTHORIZED => "authentication_error",
        _ => "server_error",
    };
    (
        status,
        Json(json!({"error":{"message":message.into(),"type":kind}})),
    )
        .into_response()
}

async fn ready(State(s): State<Arc<Http>>) -> StatusCode {
    if s.is_ready() {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

async fn health(State(s): State<Arc<Http>>) -> Response {
    match s.lifecycle() {
        Lifecycle::Serving => Json(json!({"status":"ready"})).into_response(),
        Lifecycle::Starting(startup) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status":"loading","startup":startup})),
        )
            .into_response(),
        Lifecycle::Stopped => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status":"stopped"})),
        )
            .into_response(),
    }
}

async fn models(State(s): State<Arc<Http>>, h: HeaderMap) -> Response {
    if !s.auth(&h) {
        return error(StatusCode::UNAUTHORIZED, "API token required");
    }
    let supports_vision =
        s.tokenizer.reasoning_vision().is_some() || s.tokenizer.vision().is_some();
    let capabilities = json!({
        "text": true,
        "tools": true,
        "json_object": true,
        "json_schema": true,
        "image": supports_vision,
        "vision_device": if s.tokenizer.cpu_vision.is_some() { Some("cpu") }
            else if supports_vision { Some("cuda") }
            else { None },
        "video": false,
        "audio": false
    });
    let context = s.metrics.context_limit(s.context);
    let data = std::iter::once(json!({"id":s.model,"object":"model","owned_by":"ampweave",
        "max_model_len":context,
        "supports_vision":supports_vision, "capabilities":capabilities.clone()}))
    .chain(s.aliases.iter().map(|id| {
        json!({"id":id,"object":"model","owned_by":"ampweave",
                    "root":s.model,"max_model_len":context,"supports_vision":supports_vision,"capabilities":capabilities})
    }))
    .collect::<Vec<_>>();
    Json(json!({"object":"list","data":data})).into_response()
}

async fn metrics(State(s): State<Arc<Http>>, h: HeaderMap) -> Response {
    if !s.auth(&h) {
        return error(StatusCode::UNAUTHORIZED, "API token required");
    }
    let m = &s.metrics;
    let lifecycle = s.lifecycle();
    let mut out = Prometheus::new(matches!(lifecycle, Lifecycle::Serving));
    out.scalar(
        "cpu_vision_inflight",
        (CPU_IMAGE_INTAKE - s.image_intake.available_permits()) as u64,
    );
    if let Lifecycle::Starting(startup) = lifecycle {
        out.family(
            "startup_stage",
            [(format!("{{stage=\"{}\"}}", startup.stage), 1)],
        );
        out.scalar(
            "startup_seconds_since_progress",
            startup.seconds_since_progress,
        );
        if let Some(layers) = startup.layers {
            out.scalar("startup_layers_staged", layers.staged as u64);
            out.scalar("startup_layers_expected", layers.expected as u64);
        }
    }
    for (name, number) in [
        ("requests_total", &m.requests),
        ("completed_total", &m.completed),
        ("failed_total", &m.failed),
        ("queued", &m.queued),
        ("active", &m.active),
        ("tokenization_us_total", &m.tokenization_us),
        ("tokenization_cache_hits_total", &m.tokenization_cache_hits),
        (
            "tokenization_prefix_tokens_total",
            &m.tokenization_prefix_tokens,
        ),
        ("queue_us_total", &m.queue_us),
        ("prefill_wait_us_total", &m.prefill_wait_us),
        ("prefill_us_total", &m.prefill_us),
        ("decode_us_total", &m.decode_us),
        ("delivery_events_total", &m.delivery_events),
        ("delivery_wait_us_total", &m.delivery_wait_us),
        ("cached_prompt_tokens_total", &m.cached),
        ("computed_prompt_tokens_total", &m.computed),
        ("generated_tokens_total", &m.generated),
        ("encoded_images_total", &m.encoded_images),
        ("cpu_vision_images_total", &m.cpu_vision_images),
        ("cpu_vision_cache_hits_total", &s.vision_hits),
        ("cpu_vision_us_total", &m.cpu_vision_us),
        ("cpu_vision_failures_total", &m.cpu_vision_failures),
        (
            "draft_proposal_budget_tokens_total",
            &m.draft_proposal_budget,
        ),
        ("draft_proposed_tokens_total", &m.draft_proposed),
        (
            "prompt_lookup_proposed_tokens_total",
            &m.prompt_lookup_proposed,
        ),
        (
            "generated_lookup_proposed_tokens_total",
            &m.generated_lookup_proposed,
        ),
        ("draft_accepted_tokens_total", &m.draft_accepted),
        ("draft_rounds_total", &m.draft_rounds),
        ("exl3_wide_prefill_batches_total", &m.wide_prefill_batches),
        (
            "exl3_resident_prefill_batches_total",
            &m.resident_prefill_batches,
        ),
    ] {
        out.scalar(name, number.load(Relaxed));
    }
    out.scalar("draft_depth_tokens", m.draft_depth() as u64);
    let links = m.transport_links();
    if links.iter().next().is_some() {
        use ampweave_core::transport::Route;
        let mut peer_edges = 0;
        let mut fallbacks = 0;
        let mut peer_bytes = 0u64;
        let mut host_bytes = 0u64;
        let samples = links.iter().map(|((src, dst), link)| {
            let bytes = link.bytes();
            let route = match link.route() {
                Route::Peer => {
                    peer_edges += 1;
                    peer_bytes = peer_bytes.saturating_add(bytes);
                    "peer"
                }
                Route::Host | Route::HostFallback => {
                    host_bytes = host_bytes.saturating_add(bytes);
                    if link.route() == Route::HostFallback {
                        fallbacks += 1;
                        "unavailable"
                    } else {
                        "host"
                    }
                }
            };
            (
                format!("{{source=\"{src}\",destination=\"{dst}\",route=\"{route}\"}}"),
                bytes,
            )
        });
        out.family("transport_link_bytes_total", samples);
        out.scalar("transport_peer_edges", peer_edges);
        out.scalar("transport_fallback_edges", fallbacks);
        out.scalar("transport_peer_bytes_total", peer_bytes);
        out.scalar("transport_host_bytes_total", host_bytes);
    }
    let (page_size, pages_by_state) = m.kv_pages();
    out.family(
        "length_stops_total",
        m.length_stops()
            .map(|(cause, count)| (format!("{{cause=\"{cause}\"}}"), count)),
    );
    out.scalar("kv_page_size_tokens", page_size);
    let [(_, live), (_, cached), (_, free)] = pages_by_state;
    out.scalar("kv_budget_tokens", page_size * (live + cached + free));
    out.scalar("kv_used_tokens", page_size * live);
    out.scalar("kv_cached_tokens", page_size * cached);
    if m.ready() {
        out.scalar("max_running_requests", m.slots() as u64);
        out.scalar("context_limit_tokens", m.context_limit(s.context) as u64);
    }
    out.family(
        "kv_pages",
        pages_by_state.map(|(state, pages)| (format!("{{state=\"{state}\"}}"), pages)),
    );
    for (name, time) in [("forward_batches_total", false), ("forward_us_total", true)] {
        let samples = [false, true]
            .into_iter()
            .zip(&m.forward)
            .flat_map(|(prefill, widths)| {
                widths.iter().enumerate().skip(usize::from(!prefill)).map(
                    move |(width, counter)| {
                        let number = if time { &counter.us } else { &counter.batches };
                        (
                            format!("{{prefill=\"{prefill}\",decode_width=\"{width}\"}}"),
                            number.load(Relaxed),
                        )
                    },
                )
            });
        out.family(name, samples);
    }
    out.response()
}

enum Input {
    Chat(Vec<Message>),
    HybridImages(Vec<Message>, Vec<String>),
    Inkling { messages: Vec<Value>, effort: Value },
    Rendered(String),
}

impl Input {
    fn has_images(&self) -> bool {
        match self {
            Self::HybridImages(_, _) => true,
            Self::Inkling { messages, .. } => messages.iter().any(|m| {
                m["content"].as_array().is_some_and(|parts| {
                    parts.iter().any(|part| {
                        matches!(
                            part["type"].as_str(),
                            Some("image_url" | "input_image" | "image")
                        )
                    })
                })
            }),
            Self::Chat(_) | Self::Rendered(_) => false,
        }
    }
}

async fn read_submission<T: DeserializeOwned>(
    s: &Arc<Http>,
    request: Request,
) -> Result<(OwnedSemaphorePermit, T), Response> {
    if !s.auth(request.headers()) {
        return Err(error(StatusCode::UNAUTHORIZED, "API token required"));
    }
    if !s.is_ready() {
        return Err(error(StatusCode::SERVICE_UNAVAILABLE, "model is not ready"));
    }
    // Bound buffered bytes as well as request count. Reserve the endpoint
    // maximum before reading a chunked body whose size is not yet known.
    let limit = s.body_limit() as u64;
    let length = request.body().size_hint().upper().unwrap_or(limit);
    if length > limit {
        return Err(error(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("request body exceeds {limit} bytes"),
        ));
    }
    let units = length
        .div_ceil(INTAKE_UNIT as u64)
        .clamp(1, (MAX_QUEUE + TOKEN_WORKERS) as u64);
    let Ok(permit) = s.intake.clone().try_acquire_many_owned(units as u32) else {
        return Err(error(
            StatusCode::TOO_MANY_REQUESTS,
            "request intake is full",
        ));
    };
    match tokio::time::timeout(BODY_TIMEOUT, Json::<T>::from_request(request, s)).await {
        Ok(Ok(Json(body))) => Ok((permit, body)),
        Ok(Err(e)) if e.status() == StatusCode::PAYLOAD_TOO_LARGE => Err(error(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("request body exceeds {limit} bytes"),
        )),
        Ok(Err(e)) => Err(error(StatusCode::BAD_REQUEST, e.body_text())),
        Err(_) => Err(error(StatusCode::REQUEST_TIMEOUT, "request body deadline")),
    }
}

async fn chat_inkling(State(s): State<Arc<Http>>, request: Request) -> Response {
    let (intake, body) = match read_submission::<Value>(&s, request).await {
        Ok(body) => body,
        Err(response) => return response,
    };
    match checked_inkling(body, &s.model, |model| s.accepts_model(model)) {
        Ok((input, options)) => submit(s, intake, input, options, None).await,
        Err(e) => error(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

fn checked_inkling(
    body: Value,
    primary: &str,
    accepts_model: impl FnOnce(&str) -> bool,
) -> anyhow::Result<(Input, Options)> {
    ensure_no_video_parts(&body)?;
    let Value::Object(mut object) = body else {
        anyhow::bail!("expected JSON object");
    };
    let template = object.remove("chat_template_kwargs").unwrap_or_default();
    let thinking = object
        .remove("enable_thinking")
        .and_then(|v| v.as_bool())
        .or_else(|| template["enable_thinking"].as_bool());
    let effort = object
        .remove("reasoning_effort")
        .filter(|v| !v.is_null())
        .unwrap_or_else(|| template["reasoning_effort"].clone());
    let effort = if thinking == Some(false) || effort == "no_think" {
        json!("none")
    } else if let Some(level) = effort.as_f64() {
        json!(level.clamp(0.0, 0.99))
    } else if matches!(
        effort.as_str(),
        Some("none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max")
    ) {
        effort
    } else {
        Value::Null
    };
    object.entry("model").or_insert_with(|| json!(primary));
    object.entry("temperature").or_insert_with(|| json!(1.0));
    let Some(Value::Array(messages)) = object.remove("messages") else {
        anyhow::bail!("expected a message array");
    };
    // Validation needs content presence and type. Keep the payloads for rendering.
    let validation = messages.iter().map(|message| {
        let Value::Object(fields) = message else {
            return message.clone();
        };
        Value::Object(
            fields
                .iter()
                .map(|(key, value)| {
                    let value = if key == "content" && (value.is_string() || value.is_array()) {
                        Value::String(String::new())
                    } else {
                        value.clone()
                    };
                    (key.clone(), value)
                })
                .collect(),
        )
    });
    object.insert("messages".into(), Value::Array(validation.collect()));
    let decoded: ChatRequest = serde_json::from_value(Value::Object(object))?;
    anyhow::ensure!(accepts_model(&decoded.model), "unknown model");
    let (_, options) = decoded.checked()?;
    let effort = if effort.is_null()
        && thinking.is_none()
        && !matches!(options.output_format, OutputFormat::Text)
    {
        json!("none")
    } else {
        effort
    };
    Ok((Input::Inkling { messages, effort }, options))
}

fn encode_inkling<'a>(
    tokenizer: &'a ChatTokenizer,
    context: usize,
    mut messages: Vec<Value>,
    tools: &[Value],
    effort: &Value,
    encode_text: impl FnOnce(&str) -> anyhow::Result<PromptTokens>,
) -> anyhow::Result<(PromptTokens, Vec<PlannedImage<'a>>)> {
    use anyhow::{Context, ensure};
    let mut images = Vec::new();
    for msg in &mut messages {
        let role = msg["role"].as_str().unwrap_or("").to_owned();
        if let Some(parts) = msg["content"].as_array_mut() {
            for part in parts {
                match part.get("type").and_then(Value::as_str) {
                    Some("image_url" | "input_image" | "image") => {
                        ensure!(
                            matches!(role.as_str(), "user" | "tool"),
                            "images require a user or tool message"
                        );
                        let url = part
                            .get("image_url")
                            .and_then(|u| u.as_str().or_else(|| u.get("url")?.as_str()))
                            .or_else(|| part.get("image").and_then(Value::as_str))
                            .context("missing image URL")?;
                        let img = ImageInput::plan(
                            url,
                            tokenizer.vision().context("model has no vision tower")?,
                        )?;
                        images.push(img);
                        *part = json!({"type":"image"});
                    }
                    Some("text" | "input_text" | "output_text") => {
                        let text = text_part(part).context("missing image-message text")?;
                        *part = json!({"type":"text","text":text});
                    }
                    None if part.is_string() => (),
                    _ => anyhow::bail!("unsupported content part"),
                }
            }
        }
    }
    let mut rendered = tokenizer.render_inkling(&mut messages, tools, effort)?;
    // A completed assistant turn must remain an exact prefix of the next
    // request. Only open the visible channel when a new answer is due.
    if images.is_empty()
        && tools.is_empty()
        && messages.last().is_some_and(|m| m["role"] != "assistant")
        && (effort == "none" || effort.as_f64() == Some(0.0))
    {
        rendered.push_str("<|message_model|><|content_text|>");
    }
    let marker = tokenizer.id(IMAGE_TOKEN);
    if images.is_empty() {
        let ids = encode_text(&rendered)?;
        ensure!(
            marker.is_none_or(|m| !ids.contains(&m)),
            "unexpected image placeholder"
        );
        return Ok((ids, images));
    }
    let encoded = tokenizer.encode(&rendered)?;
    expand_images(
        encoded,
        marker.context("missing image token")?,
        images,
        context,
        false,
    )
}

async fn chat(State(s): State<Arc<Http>>, request: Request) -> Response {
    // Read the raw value first so text-only models can explain media failures
    // instead of exposing the generic Message deserialization error.
    let (intake, value) = match read_submission::<Value>(&s, request).await {
        Ok(body) => body,
        Err(response) => return response,
    };
    if let Err(cause) =
        ensure_no_video_parts(&value).and_then(|_| ensure_no_image_parts_without_vision(&value))
    {
        return error(StatusCode::BAD_REQUEST, cause.to_string());
    }
    let body = match serde_json::from_value::<ChatRequest>(value) {
        Ok(body) => body,
        Err(cause) => return error(StatusCode::BAD_REQUEST, cause.to_string()),
    };
    if !s.accepts_model(&body.model) {
        return error(StatusCode::BAD_REQUEST, "unknown model");
    }
    match body.checked() {
        Ok((messages, options)) => submit(s, intake, Input::Chat(messages), options, None).await,
        Err(e) => error(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

async fn chat_reasoning(State(s): State<Arc<Http>>, request: Request) -> Response {
    let (intake, body) = match read_submission::<Value>(&s, request).await {
        Ok(body) => body,
        Err(response) => return response,
    };
    match checked_hybrid_chat(&s, body) {
        Ok((input, options)) => submit(s, intake, input, options, None).await,
        Err(e) => error(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

fn checked_hybrid_chat(s: &Http, mut body: Value) -> anyhow::Result<(Input, Options)> {
    ensure_no_video_parts(&body)?;
    let images = if let Some(vision) = s.tokenizer.reasoning_vision() {
        take_hybrid_images(&mut body, vision.tag(), s.tokenizer.is_glm5())?
    } else {
        ensure_no_image_parts_without_vision(&body)?;
        Vec::new()
    };
    let dialect = if s.tokenizer.is_mistral5() {
        ToolDialect::Mistral5
    } else if s.tokenizer.is_glm5() {
        ToolDialect::Glm
    } else if s.tokenizer.is_deepseek41() {
        ToolDialect::Deepseek41
    } else if s.tokenizer.is_hy4() {
        ToolDialect::Hy4
    } else if s.tokenizer.is_qwen4() {
        ToolDialect::Qwen4
    } else {
        ToolDialect::Qwen
    };
    let (messages, options) =
        checked_reasoning_chat(body, dialect, s.thinking_sampling, |model| {
            s.accepts_model(model)
        })?;
    let input = if images.is_empty() {
        Input::Chat(messages)
    } else {
        Input::HybridImages(messages, images)
    };
    Ok((input, options))
}

fn ensure_no_video_parts(body: &Value) -> anyhow::Result<()> {
    let has_video = has_content_part(body, &["video", "input_video", "video_url"]);
    anyhow::ensure!(
        !has_video,
        "video input is not implemented for this model; use text or supported image input"
    );
    Ok(())
}

fn ensure_no_image_parts_without_vision(body: &Value) -> anyhow::Result<()> {
    let has_image = has_content_part(body, &["image_url", "input_image", "image"]);
    anyhow::ensure!(
        !has_image,
        "this model does not support image input; use a vision-enabled model"
    );
    Ok(())
}

/// Search only request content containers. Tool schemas may legitimately have
/// a property named `image`, so scanning the entire JSON body would reject
/// valid text requests.
fn has_content_part(body: &Value, types: &[&str]) -> bool {
    fn scan(value: &Value, types: &[&str]) -> bool {
        match value {
            Value::Array(items) => items.iter().any(|item| scan(item, types)),
            Value::Object(object) => {
                object
                    .get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|kind| types.contains(&kind))
                    || object
                        .get("content")
                        .is_some_and(|content| scan(content, types))
                    || object.get("input").is_some_and(|input| scan(input, types))
            }
            _ => false,
        }
    }

    body.get("messages")
        .is_some_and(|messages| scan(messages, types))
        || body.get("input").is_some_and(|input| scan(input, types))
}

async fn respond(State(s): State<Arc<Http>>, request: Request) -> Response {
    let (intake, body) = match read_submission::<Value>(&s, request).await {
        Ok(body) => body,
        Err(response) => return response,
    };
    if let Err(cause) = ensure_no_video_parts(&body) {
        return error(StatusCode::BAD_REQUEST, cause.to_string());
    }
    if s.tokenizer.reasoning_vision().is_none()
        && s.tokenizer.vision().is_none()
        && let Err(cause) = ensure_no_image_parts_without_vision(&body)
    {
        return error(StatusCode::BAD_REQUEST, cause.to_string());
    }
    let (chat, format) = match responses::normalize(body) {
        Ok(result) => result,
        Err(e) => return error(StatusCode::BAD_REQUEST, e.to_string()),
    };
    if !chat["model"]
        .as_str()
        .is_some_and(|model| s.accepts_model(model))
    {
        return error(StatusCode::BAD_REQUEST, "unknown model");
    }
    let checked = if s.tokenizer.is_inkling() {
        checked_inkling(chat, &s.model, |model| s.accepts_model(model))
    } else if s.tokenizer.uses_reasoning_chat() {
        checked_hybrid_chat(&s, chat)
    } else {
        serde_json::from_value::<ChatRequest>(chat)
            .map_err(anyhow::Error::from)
            .and_then(ChatRequest::checked)
            .map(|(messages, options)| (Input::Chat(messages), options))
    };
    match checked {
        Ok((input, options)) => submit(s, intake, input, options, Some(format)).await,
        Err(cause) => error(
            StatusCode::BAD_REQUEST,
            format!("invalid Responses input or options for this model: {cause}"),
        ),
    }
}

fn take_hybrid_images(
    body: &mut Value,
    image_tag: &str,
    number_images: bool,
) -> anyhow::Result<Vec<String>> {
    use anyhow::{Context, ensure};
    let mut urls = Vec::new();
    if let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) {
        for msg in messages {
            let can_see = matches!(msg["role"].as_str(), Some("user" | "tool"));
            let Some(content) = msg.get_mut("content") else {
                continue;
            };
            let Some(parts) = content.as_array_mut() else {
                continue;
            };
            // GLM can conflate consecutive, short image spans without an ordinal.
            // Preserve the caller's text order and leave single images unchanged.
            let numbered = number_images
                && parts
                    .iter()
                    .filter(|p| {
                        matches!(
                            p.get("type").and_then(Value::as_str),
                            Some("image_url" | "input_image" | "image")
                        )
                    })
                    .nth(1)
                    .is_some();
            let mut index = 0;
            let mut rendered = String::new();
            for part in parts {
                if let Some(text) = text_part(part) {
                    rendered.push_str(text);
                    continue;
                }
                match part.get("type").and_then(Value::as_str) {
                    Some("image_url" | "input_image" | "image") => {
                        ensure!(can_see, "images require a user or tool message");
                        // Move a potentially large data URL out of the JSON.
                        let url = match part.get_mut("image_url").map(Value::take) {
                            Some(Value::String(url)) => Some(url),
                            Some(Value::Object(mut nested)) => match nested.remove("url") {
                                Some(Value::String(url)) => Some(url),
                                _ => None,
                            },
                            _ => None,
                        }
                        .or_else(|| match part.get_mut("image").map(Value::take) {
                            Some(Value::String(url)) => Some(url),
                            _ => None,
                        })
                        .context("missing image URL")?;
                        if numbered {
                            index += 1;
                            if !rendered.is_empty() && !rendered.ends_with('\n') {
                                rendered.push('\n');
                            }
                            rendered.push_str(&format!("Image {index}: "));
                        }
                        rendered.push_str(image_tag);
                        if numbered {
                            rendered.push('\n');
                        }
                        urls.push(url);
                    }
                    _ => anyhow::bail!("unsupported content part"),
                }
            }
            *content = Value::String(rendered);
        }
    }
    Ok(urls)
}

// Each processor validates one image. Only the expanded prompt, including
// text, image delimiters and any row breaks, shares the request context.
fn expand_images(
    encoded: Vec<u32>,
    marker: u32,
    mut images: Vec<PlannedImage<'_>>,
    context: usize,
    row_breaks: bool,
) -> anyhow::Result<(PromptTokens, Vec<PlannedImage<'_>>)> {
    use anyhow::{Context, ensure};
    ensure!(
        encoded.iter().filter(|&&id| id == marker).count() == images.len(),
        "image placeholders do not match the request"
    );
    let length = images
        .iter()
        .try_fold(encoded.len() - images.len(), |n, image| {
            n.checked_add(image.input.tokens)
                .context("image span overflow")
        })?;
    ensure!(
        length < context,
        "prompt leaves no room for output in the context"
    );
    let mut next = images.iter_mut();
    let mut ids = Vec::with_capacity(length);
    for id in encoded {
        if id != marker {
            ids.push(id);
            continue;
        }
        let image = &mut next.next().context("missing image input")?.input;
        image.first_token = ids.len();
        if row_breaks {
            ampweave_core::vision_cpu::mistral5::append_tokens(&mut ids, image);
        } else {
            ids.extend(std::iter::repeat_n(id, image.tokens));
        }
    }
    ensure!(ids.len() == length, "inconsistent image positions");
    Ok((ids.into(), images))
}

fn checked_reasoning_chat(
    mut body: Value,
    dialect: ToolDialect,
    thinking_sampling: ThinkingSamplingDefaults,
    accepts_model: impl FnOnce(&str) -> bool,
) -> anyhow::Result<(Vec<Message>, Options)> {
    use anyhow::{Context, ensure};

    #[derive(Default, serde::Deserialize)]
    #[serde(default)]
    struct TemplateArgs {
        enable_thinking: Option<bool>,
        thinking: Option<bool>,
        reasoning_effort: Option<Value>,
    }
    fn take<T: DeserializeOwned>(value: Option<Value>) -> anyhow::Result<Option<T>> {
        Ok(value
            .filter(|v| !v.is_null())
            .map(serde_json::from_value)
            .transpose()?)
    }
    let object = body.as_object_mut().context("expected JSON object")?;
    let hy4 = if dialect == ToolDialect::Hy4 {
        Some(hy4_options(object)?)
    } else {
        None
    };
    let tpl: TemplateArgs = take(object.remove("template_vars"))?.unwrap_or_default();
    let kwargs: TemplateArgs = take(object.remove("chat_template_kwargs"))?.unwrap_or_default();
    let deepseek = dialect == ToolDialect::Deepseek41;
    let enable = tpl
        .enable_thinking
        .or(tpl.thinking)
        .or(kwargs.enable_thinking)
        .or(kwargs.thinking)
        .or(take(object.remove("enable_thinking"))?)
        .or(take(object.remove("thinking"))?);
    let requested = tpl
        .reasoning_effort
        .or(kwargs.reasoning_effort)
        .or(take(object.remove("reasoning_effort"))?);
    // A short structured reply should have its token budget available for JSON.
    // Explicit reasoning controls still take precedence.
    let structured = matches!(
        object
            .get("response_format")
            .and_then(|f| f["type"].as_str()),
        Some("json_object" | "json_schema")
    );
    let effort = if structured && enable.is_none() && requested.is_none() {
        None
    } else if dialect == ToolDialect::Mistral5 {
        match requested
            .as_ref()
            .map(|v| v.as_str().context("invalid Mistral reasoning effort"))
            .transpose()?
        {
            Some("none" | "no_think" | "off") => None,
            Some("minimal" | "low") => Some("low".to_owned()),
            Some("xhigh" | "max") => Some("max".to_owned()),
            _ => Some("high".to_owned()),
        }
    } else if hy4.is_some() {
        match requested
            .as_ref()
            .map(|v| v.as_str().context("invalid HY4 reasoning effort"))
            .transpose()?
        {
            Some("no_think" | "none") => None,
            Some("minimal" | "low" | "medium" | "high") => Some("high".to_owned()),
            Some("xhigh" | "max") => Some("max".to_owned()),
            None if enable == Some(true) => Some("high".to_owned()),
            _ => None,
        }
    } else {
        match requested {
            Some(Value::Number(n))
                if deepseek && n.as_u64().is_some_and(|n| (1..=100).contains(&n)) =>
            {
                Some(n.to_string())
            }
            other => match other
                .as_ref()
                .map(|v| v.as_str().context("invalid reasoning effort"))
                .transpose()?
            {
                Some("none" | "no_think" | "off") => None,
                Some("minimal" | "low") => Some("low"),
                Some("medium") => Some("medium"),
                Some("high")
                    if matches!(dialect, ToolDialect::Glm | ToolDialect::Qwen4) || deepseek =>
                {
                    Some("high")
                }
                Some("max") if deepseek => Some("max"),
                _ => Some("xhigh"),
            }
            .map(str::to_owned),
        }
    };
    if enable != Some(false) && effort.is_some() {
        thinking_sampling.fill_missing(object);
    }
    if let Some(messages) = object.get_mut("messages").and_then(Value::as_array_mut) {
        for message in messages.iter_mut() {
            if dialect == ToolDialect::Qwen4
                && message["role"] == "assistant"
                && message.get("reasoning_content").is_none_or(Value::is_null)
                && let Some(reasoning) = message.get("reasoning").and_then(Value::as_str)
            {
                message["reasoning_content"] = json!(reasoning);
            }
            let Some(content) = message.get_mut("content") else {
                continue;
            };
            if let Some(parts) = content.as_array() {
                let mut text = String::new();
                for (i, part) in parts.iter().enumerate() {
                    if deepseek && i > 0 {
                        text.push_str("\n\n");
                    }
                    text.push_str(text_part(part).context("this model accepts only text content")?);
                }
                *content = Value::String(text);
            }
        }
    }
    let mut decoded: ChatRequest = serde_json::from_value(body)?;
    ensure!(accepts_model(&decoded.model), "unknown model");
    if !deepseek && hy4.is_none() && dialect != ToolDialect::Qwen4 {
        let mut instructions = Vec::new();
        decoded.messages.retain_mut(|msg| {
            if matches!(msg.role.as_str(), "system" | "developer")
                && msg.tool_calls.is_empty()
                && msg.tool_call_id.is_none()
                && msg.reasoning_content.is_none()
                && let Some(content) = msg.content.take()
            {
                instructions.push(content);
                false
            } else {
                true
            }
        });
        if !instructions.is_empty() {
            decoded
                .messages
                .insert(0, Message::text("system", instructions.join("\n\n")));
        }
    }
    let (messages, mut options) = decoded.checked()?;
    options.tool_dialect = dialect;
    options.qwen_effort = if enable == Some(false) { None } else { effort };
    options.hy4 = hy4;
    Ok((messages, options))
}

fn hy4_options(object: &mut serde_json::Map<String, Value>) -> anyhow::Result<Hy4Options> {
    use anyhow::{Context, ensure};
    fn field<T: DeserializeOwned>(
        object: &mut serde_json::Map<String, Value>,
        key: &str,
    ) -> anyhow::Result<Option<T>> {
        object
            .remove(key)
            .filter(|v| !v.is_null())
            .map(serde_json::from_value)
            .transpose()
            .with_context(|| format!("invalid {key}"))
    }
    let context = field::<usize>(object, "max_context_tokens")?;
    ensure!(context.is_none_or(|n| n > 0), "invalid max_context_tokens");
    let dfly2 = field::<bool>(object, "dfly2")?.unwrap_or(true);
    Ok(Hy4Options { context, dfly2 })
}

#[test]
fn hy4_preserves_effort_context_and_instruction_order() -> anyhow::Result<()> {
    let mut request = json!({
        "model":"hy4", "max_context_tokens":4096, "cache_salt":"independent",
        "parallel_tool_calls":false,
        "messages":[{"role":"user","content":[{"type":"text","text":"one"}]},
                    {"role":"system","content":"mid transcript"},
                    {"role":"user","content":"two"}]
    });
    let (messages, options) = checked_reasoning_chat(
        request.clone(),
        ToolDialect::Hy4,
        Default::default(),
        |_| true,
    )?;
    assert_eq!(messages[1].role, "system");
    assert!(options.qwen_effort.is_none());
    let scope = options.hy4.unwrap();
    assert_eq!(scope.context, Some(4096));
    assert!(scope.dfly2);
    assert_eq!(
        options.cache_salt,
        Some(ampweave_core::sha_bytes(b"independent"))
    );
    assert!(!options.parallel_tool_calls);
    request["reasoning_effort"] = json!("max");
    let (_, options) = checked_reasoning_chat(
        request.clone(),
        ToolDialect::Hy4,
        Default::default(),
        |_| true,
    )?;
    assert_eq!(options.qwen_effort.as_deref(), Some("max"));
    request["dfly2"] = json!(false);
    let (_, options) = checked_reasoning_chat(
        request.clone(),
        ToolDialect::Hy4,
        Default::default(),
        |_| true,
    )?;
    assert!(!options.hy4.unwrap().dfly2);
    request["dfly2"] = json!(3);
    assert!(
        checked_reasoning_chat(request, ToolDialect::Hy4, Default::default(), |_| true).is_err()
    );
    Ok(())
}

async fn rendered(State(s): State<Arc<Http>>, request: Request) -> Response {
    let (intake, mut value) = match read_submission::<Value>(&s, request).await {
        Ok(body) => body,
        Err(response) => return response,
    };
    let hy4 = if s.tokenizer.is_hy4() {
        let Some(object) = value.as_object_mut() else {
            return error(StatusCode::BAD_REQUEST, "expected JSON object");
        };
        match hy4_options(object) {
            Ok(options) => Some(options),
            Err(e) => return error(StatusCode::BAD_REQUEST, e.to_string()),
        }
    } else {
        None
    };
    let body = match serde_json::from_value::<CompletionRequest>(value) {
        Ok(body) => body,
        Err(_) => return error(StatusCode::BAD_REQUEST, "invalid request body"),
    };
    if !s.accepts_model(&body.model) {
        return error(StatusCode::BAD_REQUEST, "unknown model");
    }
    match body.checked() {
        Ok((prompt, mut options)) => {
            options.hy4 = hy4;
            submit(s, intake, Input::Rendered(prompt), options, None).await
        }
        Err(e) => error(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

async fn submit(
    s: Arc<Http>,
    intake: OwnedSemaphorePermit,
    mut input: Input,
    mut options: Options,
    responses: Option<responses::Format>,
) -> Response {
    let received = Instant::now();
    if !s.is_ready() {
        return error(StatusCode::SERVICE_UNAVAILABLE, "model is not ready");
    }
    if let Some(hy4) = &options.hy4 {
        options.speculative_decoding &= hy4.dfly2 && s.metrics.draft_depth() != 0;
    }
    // One CPU tower runs at a time. Wait asynchronously, before decoding
    // pixels, without occupying the tokenizer pool or blocking a text request.
    let cpu_images = s.tokenizer.cpu_vision.is_some() && input.has_images();
    let (workers, ticket) = if cpu_images {
        let Ok(ticket) = s.image_intake.clone().try_acquire_owned() else {
            return error(
                StatusCode::TOO_MANY_REQUESTS,
                "image processing queue is full",
            );
        };
        (&s.image_worker, Some(ticket))
    } else {
        (&s.token_workers, None)
    };
    let Ok(permit) = workers.clone().acquire_owned().await else {
        return error(StatusCode::SERVICE_UNAVAILABLE, "model is not ready");
    };
    if !s.is_ready() {
        return error(StatusCode::SERVICE_UNAVAILABLE, "model is not ready");
    }
    let chat = matches!(
        &input,
        Input::Chat(_) | Input::HybridImages(..) | Input::Inkling { .. }
    );
    let scope = match options.cache_salt {
        Some(salt) => Sha256::new()
            .chain_update(s.scope)
            .chain_update(salt)
            .finalize()
            .into(),
        None => s.scope,
    };
    let route = Arc::clone(&s);
    let tools = options.tools.clone();
    let qwen_effort = options.qwen_effort.clone();
    let hint = if options.prefer_tool {
        Some("Respond by calling an available function.".to_owned())
    } else {
        let prefix = if options.tools.is_empty() {
            ""
        } else {
            "Unless calling a tool, "
        };
        match &options.output_format {
            OutputFormat::Text => None,
            OutputFormat::JsonObject => Some(format!("{prefix}return only a valid JSON object.")),
            OutputFormat::JsonSchema { schema, .. } => {
                // The schema can contain caller-controlled descriptions. Keep it
                // with the user's input, never in the system instructions.
                let suffix = format!("\n\nJSON output schema: {schema}");
                match &mut input {
                    Input::Chat(messages) | Input::HybridImages(messages, _) => {
                        if let Some(m) = messages.iter_mut().rev().find(|m| m.role == "user") {
                            m.content.get_or_insert_default().push_str(&suffix);
                        }
                    }
                    Input::Inkling { messages, .. } => {
                        if let Some(m) = messages.iter_mut().rev().find(|m| m["role"] == "user") {
                            match &mut m["content"] {
                                Value::String(s) => s.push_str(&suffix),
                                Value::Array(a) => a.push(json!({"type":"text","text":suffix})),
                                _ => {}
                            }
                        }
                    }
                    Input::Rendered(_) => {}
                }
                Some(format!(
                    "{prefix}return only JSON matching the requested schema."
                ))
            }
        }
    };
    if let Some(hint) = hint {
        match &mut input {
            Input::Inkling { messages, .. } => {
                messages.push(json!({"role":"system","content":hint}));
            }
            Input::Chat(messages) | Input::HybridImages(messages, _) => {
                if matches!(
                    options.tool_dialect,
                    ToolDialect::Deepseek41 | ToolDialect::Hy4 | ToolDialect::Qwen4
                ) {
                    messages.push(Message::text("system", &hint));
                } else if let Some(system) = messages.first_mut().filter(|m| m.role == "system") {
                    // Some templates allow a system message only at the start.
                    let content = system.content.get_or_insert_default();
                    if !content.is_empty() {
                        content.push_str("\n\n");
                    }
                    content.push_str(&hint);
                } else {
                    messages.insert(0, Message::text("system", &hint));
                }
            }
            Input::Rendered(_) => {}
        }
    }
    let stops = std::mem::take(&mut options.stops);
    // Dropping the handler cannot abort a started spawn_blocking closure.
    // Keep its permits until it observes the disconnect at a layer boundary.
    let (cancel, observer) = oneshot::channel::<()>();
    let computed = tokio::task::spawn_blocking(move || {
        let _keep = (intake, permit, ticket);
        if cancel.is_closed() {
            return Ok(None);
        }
        let token_start = Instant::now();
        let tokenizer = &route.tokenizer;
        let encode = |rendered: &str| route.encode_text(scope, rendered);
        let qwen_effort = qwen_effort.as_deref();
        let context = route.metrics.context_limit(route.context);
        let encoded = match input {
            Input::Inkling { messages, effort } => {
                encode_inkling(tokenizer, context, messages, &tools, &effort, encode)
            }
            Input::Chat(messages) if tokenizer.is_deepseek41_1214() => tokenizer
                .encode_deepseek41_1214(&messages, &tools, qwen_effort)
                .map(|(_, ids)| (ids.into(), Vec::new())),
            Input::Chat(messages) => Ok((
                encode(&tokenizer.render_chat(&messages, &tools, qwen_effort)?)?,
                Vec::new(),
            )),
            Input::HybridImages(messages, urls) => {
                let encoded = if tokenizer.is_deepseek41_1214() {
                    tokenizer
                        .encode_deepseek41_parts(&messages, &tools, qwen_effort, true)?
                        .1
                } else {
                    tokenizer.encode(&tokenizer.render_chat(&messages, &tools, qwen_effort)?)?
                };
                let processor = tokenizer
                    .reasoning_vision()
                    .ok_or_else(|| anyhow::anyhow!("model has no vision tower"))?;
                let images = urls
                    .into_iter()
                    .map(|url| processor.plan(&url))
                    .collect::<anyhow::Result<Vec<_>>>()?;
                expand_images(
                    encoded,
                    processor.marker(),
                    images,
                    context,
                    tokenizer.is_mistral5(),
                )
            }
            Input::Rendered(raw) => Ok((encode(&raw)?, Vec::new())),
        };
        let (ids, plans) = encoded?;
        route
            .metrics
            .tokenization_us
            .fetch_add(token_start.elapsed().as_micros() as u64, Relaxed);
        let rows = plans.iter().map(|p| p.input.tokens).sum::<usize>();
        let reservation = if rows == 0 {
            None
        } else {
            Some(
                route
                    .image_rows
                    .clone()
                    .try_acquire_many_owned(rows.try_into()?)?,
            )
        };
        let check = || {
            anyhow::ensure!(
                !cancel.is_closed() && route.is_ready(),
                "image request abandoned"
            );
            Ok(())
        };
        let mut images = Vec::with_capacity(plans.len());
        let mut misses = Vec::new();
        // Consume hits before a long replay can evict them. Project one image
        // at a time and fill its original position, independent of cache order.
        for plan in plans {
            if tokenizer.cpu_vision.is_some() {
                let mut plan = plan;
                let started = Instant::now();
                let Ok(hit) = route.vision_memo.restore(scope, &mut plan.input, &check) else {
                    return Ok(None);
                };
                route
                    .metrics
                    .cpu_vision_us
                    .fetch_add(started.elapsed().as_micros() as u64, Relaxed);
                if hit {
                    route.vision_hits.fetch_add(1, Relaxed);
                    images.push(Some(plan.input));
                } else {
                    misses.push((images.len(), plan));
                    images.push(None);
                }
            } else {
                if check().is_err() {
                    return Ok(None);
                }
                images.push(Some(plan.prepare()?));
            }
        }
        if let Some(encoder) = &tokenizer.cpu_vision {
            for (index, plan) in misses {
                if check().is_err() {
                    return Ok(None);
                }
                let mut image = plan.prepare()?;
                let started = Instant::now();
                let result = route
                    .vision_memo
                    .project(scope, &mut image, encoder, &check);
                route
                    .metrics
                    .cpu_vision_us
                    .fetch_add(started.elapsed().as_micros() as u64, Relaxed);
                if result.is_err() {
                    if check().is_ok() {
                        route.metrics.cpu_vision_failures.fetch_add(1, Relaxed);
                    }
                    return Ok(None);
                }
                route.metrics.cpu_vision_images.fetch_add(1, Relaxed);
                images[index] = Some(image);
            }
        }
        let images = images
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| anyhow::anyhow!("missing image projection"))?;
        Ok::<_, anyhow::Error>(Some((ids, images, StopFilter::new(stops), reservation)))
    });
    let result = computed.await;
    drop(observer);
    let (ids, images, stop, reservation) = match result {
        Ok(Ok(Some(result))) => result,
        Ok(Ok(None)) => return error(StatusCode::SERVICE_UNAVAILABLE, "image encoder unavailable"),
        Ok(Err(cause)) if cause.is::<tokio::sync::TryAcquireError>() => {
            return error(StatusCode::TOO_MANY_REQUESTS, "image staging queue is full");
        }
        Ok(Err(cause)) => {
            return error(
                StatusCode::BAD_REQUEST,
                format!("prompt rendering or tokenization failed: {cause}"),
            );
        }
        Err(_) => {
            if cpu_images {
                s.metrics.cpu_vision_failures.fetch_add(1, Relaxed);
            }
            return error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "prompt processing failed",
            );
        }
    };
    let (streaming, include_usage) = (options.stream, options.usage);
    let serving_context = s.metrics.context_limit(s.context);
    let context = options
        .hy4
        .as_ref()
        .and_then(|o| o.context)
        .map_or(serving_context, |n| n.min(serving_context));
    if ids.is_empty() || ids.len() >= context {
        return error(
            StatusCode::BAD_REQUEST,
            "prompt leaves no room for output in the context",
        );
    }
    let elastic_output = options.max_output == 0;
    let remaining = u32::try_from(context - ids.len()).unwrap_or(u32::MAX);
    let length_limit = if !elastic_output && options.max_output <= remaining {
        LengthLimit::Client
    } else {
        LengthLimit::Context
    };
    options.max_output = if elastic_output {
        remaining
    } else {
        options.max_output.min(remaining)
    };
    let count = options.choices.get();
    let id = s.next_id.fetch_add(u64::from(count), Relaxed);
    let scope = if images.is_empty() {
        scope
    } else {
        let mut key = Sha256::new();
        key.update(scope);
        for image in &images {
            key.update(image.digest);
            // Image placeholders repeat; a different insertion point or geometry
            // must never restore position-dependent state from a previous request.
            for value in [
                image.first_token,
                image.tokens,
                image.patch_rows,
                image.patch_cols,
            ] {
                key.update(value.to_le_bytes());
            }
        }
        key.finalize().into()
    };
    let output_format = options.output_format.clone();
    let prompt = choices::Prompt {
        tokens: ids,
        scope,
        elastic_output,
        length_limit,
        options: Arc::new(options),
        stop,
        images: crate::worker::QueuedImages::new(images, reservation),
    };
    let (notice, more) = if count > 1 {
        // Short prompts cannot share a complete page before the final prompt token.
        if prompt.tokens.len() as u64 > s.metrics.kv_pages().0 {
            let (notice, prefilled) = oneshot::channel();
            (Some(notice), Some((prompt.clone(), Some(prefilled))))
        } else {
            (None, Some((prompt.clone(), None)))
        }
    } else {
        (None, None)
    };
    let (admit, rx) = match prompt.launch(&s, id, 0, received, notice) {
        Ok(reader) => reader,
        Err(StatusCode::TOO_MANY_REQUESTS) => {
            return error(StatusCode::TOO_MANY_REQUESTS, "admission queue is full");
        }
        Err(status) => return error(status, "model worker stopped"),
    };
    match admit.await {
        Ok(Ok(())) => {}
        Ok(Err(AdmissionError::Scheduler(Reject::Context | Reject::Pool))) => {
            return error(
                StatusCode::BAD_REQUEST,
                "request exceeds context or KV budget",
            );
        }
        Ok(Err(AdmissionError::Scheduler(Reject::Queue))) => {
            return error(StatusCode::TOO_MANY_REQUESTS, "admission queue is full");
        }
        Ok(Err(AdmissionError::Image(reason))) => {
            let status = match reason {
                ImageRejection::Unsupported => StatusCode::BAD_REQUEST,
                ImageRejection::DeviceMemory => StatusCode::SERVICE_UNAVAILABLE,
            };
            return error(status, reason.to_string());
        }
        _ => return error(StatusCode::SERVICE_UNAVAILABLE, "model worker stopped"),
    }
    let meta = Meta {
        id: format!("{}-ampweave-{id}", if chat { "chatcmpl" } else { "cmpl" }),
        created: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
        model: s.model.clone(),
        chat,
        count,
        output_format,
    };
    let feed = match more {
        Some((prompt, prefilled)) => ChoiceFeed::Group(Box::new(choices::Group::new(
            s.clone(),
            id,
            prompt,
            prefilled,
            rx,
        ))),
        None => ChoiceFeed::Single(rx),
    };
    if let Some(format) = responses {
        responses::reply(format, meta, feed, streaming, s.metrics.clone()).await
    } else if streaming {
        stream(meta, feed, include_usage, s.metrics.clone())
    } else {
        collect(meta, feed).await
    }
}

struct Meta {
    id: String,
    created: u64,
    model: String,
    chat: bool,
    count: u32,
    output_format: OutputFormat,
}

fn json_candidate(text: &str) -> Option<Value> {
    let text = text.trim();
    let text = text
        .strip_prefix("```")
        .and_then(|v| v.find('\n').map(|at| &v[at + 1..]))
        .and_then(|v| v.strip_suffix("```").map(str::trim))
        .unwrap_or(text);
    serde_json::from_str(text).ok().or_else(|| {
        // Allow surrounding prose, but never turn an incomplete outer
        // object into a successful reply by extracting a nested value.
        let start = text.find(['{', '['])?;
        let end = text.rfind(['}', ']'])?;
        serde_json::from_str(text.get(start..=end)?).ok()
    })
}

const INVALID_OUTPUT: &str = "model output did not match the requested JSON format";

fn normalize_output(text: &str, format: &OutputFormat) -> Option<String> {
    let value = match format {
        OutputFormat::Text => return Some(text.to_owned()),
        OutputFormat::JsonObject => json_candidate(text).filter(Value::is_object)?,
        OutputFormat::JsonSchema { validator, .. } => {
            json_candidate(text).filter(|value| validator.is_valid(value))?
        }
    };
    Some(value.to_string())
}

impl Meta {
    fn body(&self, chunk: bool, choices: Value) -> Value {
        json!({"id":self.id,"created":self.created,"model":self.model,"choices":choices,
            "object":if self.chat {
                if chunk { "chat.completion.chunk" } else { "chat.completion" }
            } else { "text_completion" }
        })
    }
}

#[derive(Default)]
struct Usage {
    prompt: usize,
    completion: u64,
    cached: usize,
    choices: u32,
    timings: Times,
}

impl Usage {
    fn record(&mut self, index: u32, done: &Done) {
        self.choices += 1;
        self.completion += u64::from(done.completion);
        if index == 0 {
            self.prompt = done.prompt;
            self.cached = done.cached;
            self.timings = done.times.clone();
        }
    }

    fn attach(&self, body: &mut Value) {
        body["usage"] = json!({
            "prompt_tokens":self.prompt,
            "completion_tokens":self.completion,
            "total_tokens":self.prompt as u64 + self.completion,
            "prompt_tokens_details":{"cached_tokens":self.cached}
        });
        body["timings"] = json!(self.timings);
    }
}

fn text(meta: &Meta, index: u32, piece: String) -> Value {
    meta.body(
        true,
        if meta.chat {
            json!([{"index":index,"delta":{"content":piece},"finish_reason":null}])
        } else {
            json!([{"index":index,"text":piece,"finish_reason":null}])
        },
    )
}

fn role(meta: &Meta, index: u32) -> String {
    meta.body(
        true,
        json!([{"index":index,"delta":{"role":"assistant"},"finish_reason":null}]),
    )
    .to_string()
}

fn stream(meta: Meta, rx: ChoiceFeed, include_usage: bool, m: Arc<Metrics>) -> Response {
    struct State {
        meta: Meta,
        rx: Option<ChoiceFeed>,
        include_usage: bool,
        usage: Usage,
        m: Arc<Metrics>,
        pending: VecDeque<String>,
        buffered_text: BTreeMap<u32, String>,
        last_poll: Instant,
    }
    let initial_role = meta.chat.then(|| role(&meta, 0));
    let initial = State {
        meta,
        rx: Some(rx),
        include_usage,
        usage: Usage::default(),
        m,
        pending: initial_role.into_iter().collect(),
        buffered_text: BTreeMap::new(),
        last_poll: Instant::now(),
    };
    let items = futures_util::stream::unfold(initial, |mut s| async move {
        s.m.delivery_wait_us
            .fetch_add(s.last_poll.elapsed().as_micros() as u64, Relaxed);
        while s.pending.is_empty()
            && let Some(rx) = s.rx.as_mut()
        {
            let (index, item) = rx
                .recv()
                .await
                .unwrap_or((0, ChoiceEvent::Output(Frame::Failure)));
            match item {
                ChoiceEvent::Started => {
                    if s.meta.chat {
                        s.pending.push_back(role(&s.meta, index));
                    }
                }
                ChoiceEvent::Output(Frame::Text(t)) => {
                    if matches!(&s.meta.output_format, OutputFormat::Text) {
                        s.pending.push_back(text(&s.meta, index, t).to_string());
                    } else {
                        s.buffered_text.entry(index).or_default().push_str(&t);
                    }
                }
                ChoiceEvent::Output(Frame::Reasoning(t)) if s.meta.chat => s.pending.push_back(
                    s.meta.body(true, json!([{"index":index,"delta":{"reasoning_content":t},"finish_reason":null}])).to_string(),
                ),
                ChoiceEvent::Output(Frame::Reasoning(_)) => {}
                ChoiceEvent::Output(Frame::Done(done)) => {
                    s.usage.record(index, &done);
                    let buffered = s.buffered_text.remove(&index).unwrap_or_default();
                    if !buffered.is_empty() || done.tools.is_empty() {
                        let output = if done.tools.is_empty() {
                            let Some(output) = normalize_output(&buffered, &s.meta.output_format) else {
                                s.pending.push_back(json!({"error":{"type":"invalid_model_output","message":INVALID_OUTPUT}}).to_string());
                                s.rx = None;
                                continue;
                            };
                            output
                        } else {
                            buffered
                        };
                        if !output.is_empty() {
                            s.pending.push_back(text(&s.meta, index, output).to_string());
                        }
                    }
                    if s.meta.chat && !done.tools.is_empty() {
                        let calls = done.tools.iter().enumerate().map(|(i,t)|
                            json!({"index":i,"id":t.id,"type":t.kind,"function":t.function})).collect::<Vec<_>>();
                        s.pending.push_back(s.meta.body(true, json!([{"index":index,"delta":{"tool_calls":calls},"finish_reason":null}])).to_string());
                    }
                    s.pending.push_back(
                        s.meta
                            .body(
                                true,
                                if s.meta.chat {
                                    json!([{"index":index,"delta":{},"finish_reason":done.reason}])
                                } else {
                                    json!([{"index":index,"text":"","finish_reason":done.reason}])
                                },
                            )
                            .to_string(),
                    );
                    if s.usage.choices == s.meta.count {
                        if s.include_usage {
                            let mut body = s.meta.body(true, json!([]));
                            s.usage.attach(&mut body);
                            s.pending.push_back(body.to_string());
                        }
                        s.pending.push_back("[DONE]".to_owned());
                        s.rx = None;
                    }
                }
                ChoiceEvent::Output(Frame::Failure) => {
                    s.pending.push_back(
                        json!({"error":{"message":"request failed during execution"}}).to_string(),
                    );
                    s.rx = None;
                }
            }
        }
        let data = s.pending.pop_front()?;
        s.m.delivery_events.fetch_add(1, Relaxed);
        s.last_poll = Instant::now();
        Some((Ok::<_, Infallible>(Event::default().data(data)), s))
    });
    Sse::new(items)
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn collect(meta: Meta, mut rx: ChoiceFeed) -> Response {
    #[derive(Default)]
    struct Reply {
        text: String,
        reasoning: String,
    }
    let mut primary = Reply::default();
    let mut partial = BTreeMap::<u32, Reply>::new();
    let mut choices = BTreeMap::new();
    let mut usage = Usage::default();
    while let Some((index, item)) = rx.recv().await {
        let ChoiceEvent::Output(frame) = item else {
            continue;
        };
        match frame {
            Frame::Text(t) if index == 0 => primary.text.push_str(&t),
            Frame::Text(t) => partial.entry(index).or_default().text.push_str(&t),
            Frame::Reasoning(t) if meta.chat && index == 0 => primary.reasoning.push_str(&t),
            Frame::Reasoning(t) if meta.chat => {
                partial.entry(index).or_default().reasoning.push_str(&t)
            }
            Frame::Reasoning(_) => {}
            Frame::Done(done) => {
                usage.record(index, &done);
                let Reply { text, reasoning } = if index == 0 {
                    std::mem::take(&mut primary)
                } else {
                    partial.remove(&index).unwrap_or_default()
                };
                let text = if done.tools.is_empty() {
                    let Some(output) = normalize_output(&text, &meta.output_format) else {
                        return error(StatusCode::UNPROCESSABLE_ENTITY, INVALID_OUTPUT);
                    };
                    output
                } else {
                    text
                };
                choices.insert(
                    index,
                    if meta.chat {
                        let mut message = json!({"role":"assistant","content":text});
                        if !reasoning.is_empty() {
                            message["reasoning_content"] = json!(reasoning);
                        }
                        if !done.tools.is_empty() {
                            message["tool_calls"] = json!(done.tools);
                        }
                        json!({"index":index,"message":message,"finish_reason":done.reason})
                    } else {
                        json!({"index":index,"text":text,"finish_reason":done.reason})
                    },
                );
                if usage.choices == meta.count {
                    let mut body = meta.body(false, Value::Array(choices.into_values().collect()));
                    usage.attach(&mut body);
                    return Json(body).into_response();
                }
            }
            Frame::Failure => break,
        }
    }
    error(
        StatusCode::INTERNAL_SERVER_ERROR,
        "request failed during execution",
    )
}

#[cfg(test)]
#[test]
fn inkling_message_validation_preserves_payloads_and_tool_history() -> anyhow::Result<()> {
    let messages = json!([
        {"role":"system","content":"Use the provided tools."},
        {"role":"user","content":[{"type":"text","text":"Describe this image."},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]},
        {"role":"assistant","tool_calls":[{"id":"call_1","type":"function","index":0,
            "function":{"name":"inspect","arguments":"{}","extra":true}}]},
        {"role":"tool","tool_call_id":"call_1","content":"square"},
        {"role":"developer","content":"Use the latest result."},
        {"role":"system","content":"Reply briefly."},
        {"role":"user","content":"What shape was found?"}
    ]);
    let body = json!({"model":"inkling","messages":messages,"max_completion_tokens":32,
                      "reasoning_effort":"low","parallel_tool_calls":false,
                      "chat_template_kwargs":{"extra":true},"metadata":{"source":"fixture"}});
    let model = |name: &str| matches!(name, "inkling" | "inkling-alias");
    let mut aliased = body.clone();
    aliased["model"] = json!("inkling-alias");
    let (
        Input::Inkling {
            messages: ready,
            effort,
            ..
        },
        options,
    ) = checked_inkling(aliased, "inkling", model)?
    else {
        anyhow::bail!("expected Inkling request");
    };
    assert_eq!(Value::Array(ready), messages);
    assert_eq!(effort, "low");
    assert_eq!(options.max_output, 32);
    assert!(!options.parallel_tool_calls);
    let mut invalid = body.clone();
    invalid["messages"][1]["content"] = json!(7);
    assert!(checked_inkling(invalid, "inkling", model).is_err());
    let mut trimmed = body;
    trimmed["messages"].as_array_mut().unwrap().remove(2);
    let (
        Input::Inkling {
            messages: ready, ..
        },
        _,
    ) = checked_inkling(trimmed.clone(), "inkling", model)?
    else {
        anyhow::bail!("expected Inkling request");
    };
    assert_eq!(Value::Array(ready), trimmed["messages"]);
    let (Input::Inkling { effort, .. }, options) = checked_inkling(
        json!({"messages":[{"role":"user","content":"hello"}],
               "enable_thinking":false, "max_output_tokens":64, "cache_salt":"fixture"}),
        "inkling",
        model,
    )?
    else {
        anyhow::bail!("expected Inkling request");
    };
    assert_eq!(effort, "none");
    assert_eq!(
        options.cache_salt,
        Some(ampweave_core::sha_bytes(b"fixture"))
    );
    assert_eq!(options.max_output, 64);
    assert_eq!(options.temperature, 1.0);
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires the original Inkling tokenizer and template"]
fn inkling_instruction_roles_keep_prefix_tokens() -> anyhow::Result<()> {
    let root = std::env::var_os("AMPWEAVE_TEST_INKLING_MODEL")
        .map(std::path::PathBuf::from)
        .ok_or_else(|| anyhow::anyhow!("set AMPWEAVE_TEST_INKLING_MODEL"))?;
    let tokenizer = ChatTokenizer::load_inkling(&root)?;
    let render = |messages: &[Value]| -> anyhow::Result<Vec<u32>> {
        let (input, options) = checked_inkling(
            json!({"messages": messages, "reasoning_effort": "none"}),
            "inkling",
            |_| true,
        )?;
        let Input::Inkling { messages, effort } = input else {
            anyhow::bail!("expected Inkling request");
        };
        Ok(encode_inkling(
            &tokenizer,
            usize::MAX,
            messages,
            &options.tools,
            &effort,
            |text| tokenizer.encode(text).map(Into::into),
        )?
        .0
        .to_vec())
    };
    let mut messages = vec![
        json!({"role":"system","content":"This is an archive."}),
        json!({"role":"user","content":"Read this archive entry. ".repeat(160)}),
        json!({"role":"assistant","content":"I read it."}),
    ];
    let prefix = render(&messages)?;
    assert!(prefix.len() > 256);
    messages.extend([
        json!({"role":"developer","content":"Answer in one word."}),
        json!({"role":"system","content":"Use the name Fern."}),
        json!({"role":"user","content":"What is the name?"}),
    ]);
    let extended = render(&messages)?;
    assert!(extended.starts_with(&prefix));
    messages[3]["role"] = json!("system");
    assert!(render(&messages)? == extended);
    messages.truncate(3);
    messages[0]["role"] = json!("developer");
    assert!(render(&messages)? == prefix);
    println!("preserved_prefix_tokens={}", prefix.len());
    Ok(())
}

#[test]
fn text_models_reject_image_parts_with_explicit_error() {
    assert!(
        ensure_no_image_parts_without_vision(&json!({
            "messages": [{"role":"user", "content":[
                {"type":"text", "text":"look"},
                {"type":"image_url", "image_url":{"url":"data:image/png;base64,AAAA"}}
            ]}]
        }))
        .is_err()
    );
    assert!(
        ensure_no_image_parts_without_vision(&json!({
            "messages": [{"role":"user", "content":[
                {"type":"text", "text":"text only"}
            ]}]
        }))
        .is_ok()
    );
}

#[test]
fn chat_rejects_video_parts_until_temporal_transport_exists() {
    assert!(
        ensure_no_video_parts(&json!({
            "messages": [{"role":"user", "content":[
                {"type":"video_url", "video_url":{"url":"data:video/mp4;base64,AAAA"}}
            ]}]
        }))
        .is_err()
    );
    assert!(
        ensure_no_video_parts(&json!({
            "messages": [{"role":"user", "content":"text only"}]
        }))
        .is_ok()
    );
}

#[test]
fn media_capability_scan_covers_responses_and_ignores_tool_schemas() {
    assert!(
        ensure_no_video_parts(&json!({
            "input": [{"type":"input_video", "video_url":"data:video/mp4;base64,AAAA"}]
        }))
        .is_err()
    );
    assert!(
        ensure_no_image_parts_without_vision(&json!({
            "input": [{"type":"message", "content":[
                {"type":"input_image", "image_url":"data:image/png;base64,AAAA"}
            ]}]
        }))
        .is_err()
    );
    assert!(
        ensure_no_image_parts_without_vision(&json!({
            "messages": [{"role":"user", "content":"text"}],
            "tools": [{"type":"function", "function":{"parameters":{
                "type":"object", "properties":{"image":{"type":"string"}}
            }}}]
        }))
        .is_ok()
    );
}

#[cfg(test)]
#[test]
fn qwen_hybrid_preserves_reasoning_history_and_resolves_effort() -> anyhow::Result<()> {
    let mut req = json!({
        "model":"qwen", "reasoning_effort":"high",
        "messages":[{"role":"developer","content":"First."},
                    {"role":"system","content":"Second."},
                    {"role":"user","content":[{"type":"text","text":"Hel"},{"type":"text","text":"lo."}]},
                    {"role":"assistant","reasoning_content":"Think.","content":"Answer."},
                    {"role":"user","content":"Continue."}]
    });
    let accepts = |id: &str| id == "qwen";
    let (msgs, opts) =
        checked_reasoning_chat(req.clone(), ToolDialect::Qwen, Default::default(), accepts)?;
    assert_eq!(msgs[0].content.as_deref(), Some("First.\n\nSecond."));
    assert_eq!(msgs[1].content.as_deref(), Some("Hello."));
    assert_eq!(msgs[2].reasoning_content.as_deref(), Some("Think."));
    assert_eq!(opts.qwen_effort.as_deref(), Some("xhigh"));
    assert!(opts.speculative_decoding);
    let (qwen4, opts) =
        checked_reasoning_chat(req.clone(), ToolDialect::Qwen4, Default::default(), accepts)?;
    assert_eq!(qwen4[0].role, "developer");
    assert_eq!(qwen4[1].content.as_deref(), Some("Second."));
    assert_eq!(qwen4[3].reasoning_content.as_deref(), Some("Think."));
    let mut alias = req.clone();
    alias["messages"][3]["reasoning"] = json!("Alternative.");
    alias["messages"][3]["reasoning_content"] = Value::Null;
    let (history, _) =
        checked_reasoning_chat(alias, ToolDialect::Qwen4, Default::default(), accepts)?;
    assert_eq!(
        history[3].reasoning_content.as_deref(),
        Some("Alternative.")
    );
    assert_eq!(opts.qwen_effort.as_deref(), Some("high"));
    let mut off = req.clone();
    off["reasoning_effort"] = json!("off");
    assert!(
        checked_reasoning_chat(off, ToolDialect::Qwen4, Default::default(), accepts)?
            .1
            .qwen_effort
            .is_none()
    );
    req["chat_template_kwargs"] = json!({"enable_thinking":false,"extra":true});
    req["speculative_decoding"] = json!(false);
    let (_, glm) =
        checked_reasoning_chat(req.clone(), ToolDialect::Glm, Default::default(), accepts)?;
    assert_eq!(glm.qwen_effort, None);
    assert!(!glm.speculative_decoding);
    let (_, opts) =
        checked_reasoning_chat(req.clone(), ToolDialect::Qwen, Default::default(), accepts)?;
    assert_eq!(opts.qwen_effort, None);
    req["template_vars"] = json!({"enable_thinking":true, "reasoning_effort":"medium"});
    let (_, opts) = checked_reasoning_chat(req, ToolDialect::Qwen, Default::default(), accepts)?;
    assert_eq!(opts.qwen_effort.as_deref(), Some("medium"));
    Ok(())
}

#[cfg(test)]
#[tokio::test]
async fn json_output_is_normalized_for_non_streaming_and_streaming() -> anyhow::Result<()> {
    use crate::worker::output_channel;

    let meta = || Meta {
        id: "json-test".into(),
        created: 0,
        model: "qwen".into(),
        chat: true,
        count: 1,
        output_format: OutputFormat::JsonObject,
    };
    let frames = |text: &str| {
        let (commands, _) = mpsc::channel(1);
        let (mut tx, rx) = output_channel(&commands, 3);
        assert!(tx.send(Frame::Text(text.into())));
        assert!(tx.send(Frame::Done(Done {
            reason: "stop",
            tools: vec![],
            prompt: 3,
            completion: 4,
            cached: 0,
            times: Default::default(),
        })));
        ChoiceFeed::Single(rx)
    };
    let bytes = |response: Response| axum::body::to_bytes(response.into_body(), 4096);
    let body: Value = serde_json::from_slice(
        &bytes(collect(meta(), frames(r#"prefix {"ok":true} suffix"#)).await).await?,
    )?;
    assert_eq!(body["choices"][0]["message"]["content"], "{\"ok\":true}");

    let metrics = Arc::new(Metrics::default());
    let sse = String::from_utf8(
        bytes(stream(
            meta(),
            frames(r#"prefix {"ok":true} suffix"#),
            false,
            metrics,
        ))
        .await?
        .to_vec(),
    )?;
    assert!(sse.contains("{\\\"ok\\\":true}"));
    assert!(sse.ends_with("data: [DONE]\n\n"));
    let bad = collect(meta(), frames("incomplete {")).await;
    assert_eq!(bad.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let sse = String::from_utf8(
        bytes(stream(
            meta(),
            frames("incomplete {"),
            false,
            Arc::new(Metrics::default()),
        ))
        .await?
        .to_vec(),
    )?;
    assert!(sse.contains("invalid_model_output") && !sse.contains("[DONE]"));
    Ok(())
}

#[cfg(test)]
#[test]
fn qwen4_image_parts_become_ordered_vision_markers() -> anyhow::Result<()> {
    let mut body = json!({
        "messages": [
            {"role":"system", "content":"Ignore image parts here."},
            {"role":"user", "content":[
                {"type":"text", "text":"First "},
                {"type":"input_image", "image_url":{"url":"data:image/png;base64,AAAA"}},
                {"type":"image_url", "image_url":"data:image/jpeg;base64,BBBB"},
                {"type":"text", "text":"last"}
            ]}
        ]
    });
    let urls = take_hybrid_images(&mut body, "<|image_pad|>", false)?;
    assert_eq!(
        urls,
        ["data:image/png;base64,AAAA", "data:image/jpeg;base64,BBBB",]
    );
    assert_eq!(
        body["messages"][1]["content"],
        "First <|image_pad|><|image_pad|>last"
    );
    Ok(())
}

#[cfg(test)]
#[test]
fn glm_image_ordinals_preserve_part_order_and_reset_per_turn() -> anyhow::Result<()> {
    let mut body = json!({"messages":[
        {"role":"user","content":[{"type":"image_url","image_url":"a"}]},
        {"role":"user","content":[{"type":"text","text":"Compare"},
            {"type":"image","image":"b"},{"type":"input_image","image_url":"c"},
            {"type":"text","text":"in order"}]},
        {"role":"tool","content":[{"type":"image","image":"d"},{"type":"image","image":"e"}]}
    ]});
    let urls = take_hybrid_images(&mut body, "<img>", true)?;
    assert_eq!(urls, ["a", "b", "c", "d", "e"]);
    assert_eq!(body["messages"][0]["content"], "<img>");
    assert_eq!(
        body["messages"][1]["content"],
        "Compare\nImage 1: <img>\nImage 2: <img>\nin order"
    );
    assert_eq!(
        body["messages"][2]["content"],
        "Image 1: <img>\nImage 2: <img>\n"
    );
    Ok(())
}

#[cfg(test)]
#[test]
fn thinking_sampling_fills_missing_options_for_chat_and_responses() -> anyhow::Result<()> {
    let defaults = ThinkingSamplingDefaults::new(Some(0.6), Some(0.95))?.with_top_k(Some(20));
    let check = |body| {
        checked_reasoning_chat(body, ToolDialect::Qwen4, defaults, |id| id == "qwen")
            .map(|(_, options)| (options.temperature, options.top_p, options.top_k))
    };
    let chat = json!({
        "model":"qwen",
        "messages":[{"role":"user","content":"Continue."}],
        "reasoning_effort":"high",
    });
    assert_eq!(check(chat.clone())?, (0.6, 0.95, Some(20)));
    let mut override_chat = chat.clone();
    override_chat["temperature"] = json!(0.0);
    override_chat["top_k"] = json!(-1);
    assert_eq!(check(override_chat)?, (0.0, 0.95, None));
    let mut nonthinking = chat;
    nonthinking["enable_thinking"] = json!(false);
    assert_eq!(check(nonthinking)?, (0.0, 1.0, None));
    let (responses_chat, _) = responses::normalize(json!({
        "model":"qwen", "input":"Continue.", "store":false,
        "reasoning":{"effort":"xhigh"}, "temperature":null, "top_p":0.8, "top_k":40,
    }))?;
    assert_eq!(check(responses_chat)?, (0.6, 0.8, Some(40)));
    let (responses_default, _) = responses::normalize(json!({
        "model":"qwen", "input":"Continue.", "store":false,
        "reasoning":{"effort":"xhigh"},
    }))?;
    assert_eq!(check(responses_default)?, (0.6, 0.95, Some(20)));
    let (responses_off, _) = responses::normalize(json!({
        "model":"qwen", "input":"Continue.", "store":false,
        "reasoning":{"effort":"none"},
    }))?;
    assert_eq!(check(responses_off)?, (0.0, 1.0, None));
    assert!(ThinkingSamplingDefaults::new(Some(f64::NAN), None).is_err());
    assert!(ThinkingSamplingDefaults::new(None, Some(0.0)).is_err());
    Ok(())
}

#[test]
fn structured_requests_default_to_visible_output_and_respect_explicit_effort() -> anyhow::Result<()>
{
    let mut request = json!({"model":"fixture", "messages":[{"role":"user","content":"reply"}],
                              "response_format":{"type":"json_object"},"max_tokens":60});
    let checked = |v| checked_reasoning_chat(v, ToolDialect::Qwen4, Default::default(), |_| true);
    assert!(checked(request.clone())?.1.qwen_effort.is_none());
    request["reasoning_effort"] = json!("high");
    assert_eq!(checked(request)?.1.qwen_effort.as_deref(), Some("high"));
    Ok(())
}

#[test]
fn output_formats_validate_and_normalize_chat_and_responses() -> anyhow::Result<()> {
    let parse = |body| {
        serde_json::from_value::<ChatRequest>(body)
            .map_err(anyhow::Error::from)
            .and_then(|request| request.checked())
            .map(|(_, options)| options.output_format)
    };
    let request = |format: Value| {
        parse(json!({"model":"qwen",
        "messages":[{"role":"user","content":"x"}],"response_format":format}))
    };
    assert!(matches!(
        request(json!({"type":"text"}))?,
        OutputFormat::Text
    ));
    assert!(matches!(
        request(json!({"type":"json_object"}))?,
        OutputFormat::JsonObject
    ));
    let schema_format = |schema: Value| {
        request(json!({"type":"json_schema",
        "json_schema":{"name":"r","strict":true,"schema":schema}}))
    };
    let format = schema_format(
        json!({"type":"object","properties":{"ok":{"type":"boolean"}},
                        "required":["ok"],"additionalProperties":false}),
    )?;
    assert_eq!(
        normalize_output("```json\n{\"ok\":true}\n```", &format).as_deref(),
        Some(r#"{"ok":true}"#)
    );
    for invalid in [
        "not json",
        "{}",
        r#"{"ok":"true"}"#,
        r#"{"ok":true,"x":1}"#,
        r#"{"nested":{"ok":true}"#,
    ] {
        assert!(normalize_output(invalid, &format).is_none());
    }
    let nested = schema_format(json!({
        "type":"object","properties":{"kind":{"enum":["a","b"]},
            "items":{"type":"array","minItems":2,"items":{"type":"integer"}}},
        "required":["kind","items"],"additionalProperties":false
    }))?;
    assert!(normalize_output(r#"{"kind":"a","items":[1,2]}"#, &nested).is_some());
    assert!(normalize_output(r#"{"kind":"a","items":[1]}"#, &nested).is_none());
    assert!(schema_format(json!({"type":"unknown"})).is_err());
    assert!(schema_format(json!({"$ref":"https://example.invalid/schema"})).is_err());
    assert!(schema_format(json!({"$ref":"file:///invalid/schema"})).is_err());
    let large = schema_format(json!({"type":"string","minLength":4_294_967_296_u64}))?;
    assert!(normalize_output("invalid", &large).is_none());
    let (responses, _) = responses::normalize(json!({
        "model":"qwen", "input":"x", "text":{"format":{"type":"json_object"}}
    }))?;
    assert_eq!(responses["response_format"]["type"], "json_object");
    Ok(())
}

#[cfg(test)]
#[tokio::test]
async fn keeps_reasoning_separate_from_answer_in_json_and_sse() -> anyhow::Result<()> {
    use crate::worker::output_channel;

    let meta = |chat| Meta {
        id: "test".into(),
        created: 0,
        model: "inkling".into(),
        chat,
        count: 1,
        output_format: OutputFormat::Text,
    };
    let frames = || {
        let (commands, _) = mpsc::channel(1);
        let (mut tx, rx) = output_channel(&commands, 3);
        assert!(tx.send(Frame::Reasoning("thinking".into())));
        assert!(tx.send(Frame::Text("answer".into())));
        assert!(tx.send(Frame::Done(Done {
            reason: "stop",
            tools: vec![],
            prompt: 4,
            completion: 2,
            cached: 0,
            times: Default::default(),
        })));
        ChoiceFeed::Single(rx)
    };
    let bytes = |response: Response| axum::body::to_bytes(response.into_body(), 4096);
    let json: Value = serde_json::from_slice(&bytes(collect(meta(true), frames()).await).await?)?;
    assert_eq!(json["choices"][0]["message"]["content"], "answer");
    assert_eq!(
        json["choices"][0]["message"]["reasoning_content"],
        "thinking"
    );
    assert_eq!(json["usage"]["completion_tokens"], 2);

    let metrics = Arc::new(Metrics::default());
    let sse = String::from_utf8(
        bytes(stream(meta(true), frames(), true, metrics.clone()))
            .await?
            .to_vec(),
    )?;
    let chunks = sse
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .take_while(|line| *line != "[DONE]")
        .map(serde_json::from_str::<Value>)
        .collect::<serde_json::Result<Vec<_>>>()?;
    assert_eq!(
        chunks[1]["choices"][0]["delta"]["reasoning_content"],
        "thinking"
    );
    assert_eq!(chunks[2]["choices"][0]["delta"]["content"], "answer");
    assert!(chunks[1]["choices"][0]["delta"].get("content").is_none());
    assert!(sse.ends_with("data: [DONE]\n\n"));
    let rendered = bytes(stream(meta(false), frames(), true, metrics)).await?;
    let rendered = std::str::from_utf8(&rendered)?;
    assert!(!rendered.contains("thinking"));
    assert!(rendered.contains("answer") && rendered.ends_with("data: [DONE]\n\n"));
    Ok(())
}
