use crate::{
    protocol::{ChatRequest, CompletionRequest, Options},
    worker::{Command, Done, Frame, Metrics, Submission},
};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State, rejection::JsonRejection},
    http::{HeaderMap, StatusCode},
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
    routing::{get, post},
};
use meshify_core::{
    chat::{ChatTokenizer, Message},
    scheduler::{Pending, QUEUE_LIMIT, Reject},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    convert::Infallible,
    sync::{
        Arc,
        atomic::{
            AtomicU64,
            Ordering::{Acquire, Relaxed},
        },
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{Semaphore, mpsc, oneshot};

pub struct Http {
    tokenizer: Arc<ChatTokenizer>,
    commands: mpsc::Sender<Command>,
    token_workers: Arc<Semaphore>,
    token_waiting: Arc<Semaphore>,
    model: String,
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
            commands,
            token_workers: Arc::new(Semaphore::new(4)),
            token_waiting: Arc::new(Semaphore::new(36)),
            model,
            context,
            scope: digest.finalize().into(),
            api_key,
            next_id: AtomicU64::new(1),
            metrics,
        }
    }

    pub fn router(self) -> Router {
        Router::new()
            .route("/healthz", get(|| async { StatusCode::OK }))
            .route("/readyz", get(ready))
            .route("/metrics", get(metrics))
            .route("/v1/models", get(models))
            .route("/v1/chat/completions", post(chat))
            .route("/v1/completions", post(rendered))
            .layer(DefaultBodyLimit::max(2 * 1024 * 1024))
            .with_state(Arc::new(self))
    }

    fn auth(&self, headers: &HeaderMap) -> bool {
        let Some(key) = self.api_key else {
            return true;
        };
        let Some(token) = headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
        else {
            return false;
        };
        let actual: [u8; 32] = Sha256::digest(token.as_bytes()).into();
        key.iter()
            .zip(actual)
            .fold(0, |diff, (a, b)| diff | (*a ^ b))
            == 0
    }
}

fn error(status: StatusCode, message: impl Into<String>) -> Response {
    let kind = match status {
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
        StatusCode::BAD_REQUEST => "invalid_request_error",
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
    if s.metrics.ready.load(Acquire) {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

async fn models(State(s): State<Arc<Http>>, h: HeaderMap) -> Response {
    if !s.auth(&h) {
        return error(StatusCode::UNAUTHORIZED, "API token required");
    }
    Json(json!({"object":"list","data":[{"id":s.model,"object":"model","owned_by":"meshify"}]}))
        .into_response()
}

async fn metrics(State(s): State<Arc<Http>>, h: HeaderMap) -> Response {
    if !s.auth(&h) {
        return error(StatusCode::UNAUTHORIZED, "API token required");
    }
    let m = &s.metrics;
    let mut out = String::new();
    use std::fmt::Write;
    for (name, number) in [
        ("requests_total", &m.requests),
        ("completed_total", &m.completed),
        ("failed_total", &m.failed),
        ("queued", &m.queued),
        ("active", &m.active),
        ("tokenization_us_total", &m.tokenization_us),
        ("queue_us_total", &m.queue_us),
        ("prefill_wait_us_total", &m.prefill_wait_us),
        ("prefill_us_total", &m.prefill_us),
        ("decode_us_total", &m.decode_us),
        ("delivery_events_total", &m.delivery_events),
        ("delivery_wait_us_total", &m.delivery_wait_us),
        ("cached_prompt_tokens_total", &m.cached),
        ("computed_prompt_tokens_total", &m.computed),
        ("exl3_wide_prefill_batches_total", &m.wide_prefill_batches),
        (
            "exl3_resident_prefill_batches_total",
            &m.resident_prefill_batches,
        ),
    ] {
        let _ = writeln!(&mut out, "meshify_{name} {}", number.load(Relaxed));
    }
    for (state, pages) in m.kv_pages() {
        let _ = writeln!(&mut out, "meshify_kv_pages{{state=\"{state}\"}} {pages}");
    }
    for (prefill, widths) in [false, true].into_iter().zip(&m.forward) {
        for (width, counter) in widths.iter().enumerate() {
            if !prefill && width == 0 {
                continue;
            }
            for (name, number) in [("batches", &counter.batches), ("us", &counter.us)] {
                let _ = writeln!(
                    &mut out,
                    "meshify_forward_{name}_total{{prefill=\"{prefill}\",decode_width=\"{width}\"}} {}",
                    number.load(Relaxed)
                );
            }
        }
    }
    ([("content-type", "text/plain; version=0.0.4")], out).into_response()
}

enum Input {
    Chat(Vec<Message>),
    Rendered(String),
}

async fn chat(
    State(s): State<Arc<Http>>,
    h: HeaderMap,
    body: Result<Json<ChatRequest>, JsonRejection>,
) -> Response {
    if !s.auth(&h) {
        return error(StatusCode::UNAUTHORIZED, "API token required");
    }
    let body = match body {
        Ok(Json(b)) => b,
        Err(e) => return error(StatusCode::BAD_REQUEST, e.body_text()),
    };
    if body.model != s.model {
        return error(StatusCode::BAD_REQUEST, "unknown model");
    }
    match body.checked() {
        Ok((messages, options)) => submit(s, Input::Chat(messages), options).await,
        Err(e) => error(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

async fn rendered(
    State(s): State<Arc<Http>>,
    h: HeaderMap,
    body: Result<Json<CompletionRequest>, JsonRejection>,
) -> Response {
    if !s.auth(&h) {
        return error(StatusCode::UNAUTHORIZED, "API token required");
    }
    let body = match body {
        Ok(Json(b)) => b,
        Err(e) => return error(StatusCode::BAD_REQUEST, e.body_text()),
    };
    if body.model != s.model {
        return error(StatusCode::BAD_REQUEST, "unknown model");
    }
    match body.checked() {
        Ok((prompt, options)) => submit(s, Input::Rendered(prompt), options).await,
        Err(e) => error(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

async fn submit(s: Arc<Http>, input: Input, options: Options) -> Response {
    let received = Instant::now();
    if !s.metrics.ready.load(Acquire) {
        return error(StatusCode::SERVICE_UNAVAILABLE, "model is not ready");
    }
    let Ok(queued) = s.token_waiting.clone().try_acquire_owned() else {
        return error(StatusCode::TOO_MANY_REQUESTS, "tokenization queue is full");
    };
    let deadline = tokio::time::Instant::from_std(received + QUEUE_LIMIT);
    let Ok(Ok(permit)) =
        tokio::time::timeout_at(deadline, s.token_workers.clone().acquire_owned()).await
    else {
        return error(StatusCode::TOO_MANY_REQUESTS, "request queue deadline");
    };
    let chat = matches!(&input, Input::Chat(_));
    let tokenizer = s.tokenizer.clone();
    let tools = options.tools.clone();
    let computed = tokio::task::spawn_blocking(move || {
        let _keep = (queued, permit);
        tokenizer.encode(&match input {
            Input::Chat(messages) => tokenizer.render(&messages, &tools)?,
            Input::Rendered(raw) => raw,
        })
    });
    let (ids, streaming, include_usage) = match tokio::time::timeout_at(deadline, computed).await {
        Ok(Ok(Ok(ids))) => (ids, options.stream, options.usage),
        Err(_) => return error(StatusCode::TOO_MANY_REQUESTS, "request queue deadline"),
        _ => {
            return error(
                StatusCode::BAD_REQUEST,
                "prompt rendering or tokenization failed",
            );
        }
    };
    s.metrics
        .tokenization_us
        .fetch_add(received.elapsed().as_micros() as u64, Relaxed);
    if ids.is_empty() || ids.len() + options.max_output as usize > s.context {
        return error(
            StatusCode::BAD_REQUEST,
            "prompt plus maximum output exceeds context",
        );
    }
    let id = s.next_id.fetch_add(1, Relaxed);
    let (tx, rx) = mpsc::channel(64);
    let (ack, admit) = oneshot::channel();
    let request = Command::Submit(Box::new(Submission {
        pending: Pending {
            id,
            prompt: ids.into(),
            max_output: options.max_output,
            scope: s.scope,
            received,
        },
        queued_at: Instant::now(),
        options,
        admitted: ack,
        output: tx,
    }));
    match s.commands.try_send(request) {
        Ok(()) => {}
        Err(mpsc::error::TrySendError::Full(_)) => {
            return error(StatusCode::TOO_MANY_REQUESTS, "admission queue is full");
        }
        Err(mpsc::error::TrySendError::Closed(_)) => {
            return error(StatusCode::SERVICE_UNAVAILABLE, "model worker stopped");
        }
    }
    s.metrics.requests.fetch_add(1, Relaxed);
    match tokio::time::timeout_at(deadline, admit).await {
        Ok(Ok(Ok(()))) => {}
        Ok(Ok(Err(Reject::Context | Reject::Pool))) => {
            return error(
                StatusCode::BAD_REQUEST,
                "request exceeds context or KV budget",
            );
        }
        Ok(Ok(Err(Reject::Queue))) | Err(_) => {
            return error(
                StatusCode::TOO_MANY_REQUESTS,
                "admission queue is full or expired",
            );
        }
        _ => return error(StatusCode::SERVICE_UNAVAILABLE, "model worker stopped"),
    }
    let meta = Meta {
        id: format!("{}-meshify-{id}", if chat { "chatcmpl" } else { "cmpl" }),
        created: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
        model: s.model.clone(),
        chat,
    };
    if streaming {
        stream(meta, rx, include_usage, s.metrics.clone())
    } else {
        collect(meta, rx).await
    }
}

struct Meta {
    id: String,
    created: u64,
    model: String,
    chat: bool,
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

fn usage(done: &Done) -> Value {
    json!({"prompt_tokens":done.prompt,"completion_tokens":done.completion,
        "total_tokens":done.prompt + done.completion as usize,
        "prompt_tokens_details":{"cached_tokens":done.cached}})
}

fn text(meta: &Meta, piece: String) -> Value {
    meta.body(
        true,
        if meta.chat {
            json!([{"index":0,"delta":{"content":piece},"finish_reason":null}])
        } else {
            json!([{"index":0,"text":piece,"finish_reason":null}])
        },
    )
}

fn stream(meta: Meta, rx: mpsc::Receiver<Frame>, include_usage: bool, m: Arc<Metrics>) -> Response {
    use std::collections::VecDeque;
    struct State {
        meta: Meta,
        rx: mpsc::Receiver<Frame>,
        include_usage: bool,
        m: Arc<Metrics>,
        pending: VecDeque<String>,
        finished: bool,
        last_poll: Instant,
    }
    let role = meta.chat.then(|| {
        meta.body(
            true,
            json!([{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]),
        )
        .to_string()
    });
    let initial = State {
        meta,
        rx,
        include_usage,
        m,
        pending: role.into_iter().collect(),
        finished: false,
        last_poll: Instant::now(),
    };
    let items = futures_util::stream::unfold(initial, |mut s| async move {
        s.m.delivery_wait_us
            .fetch_add(s.last_poll.elapsed().as_micros() as u64, Relaxed);
        if s.pending.is_empty() && !s.finished {
            match s.rx.recv().await {
                Some(Frame::Text(t)) => s.pending.push_back(text(&s.meta, t).to_string()),
                Some(Frame::Done(done)) => {
                    if s.meta.chat && !done.tools.is_empty() {
                        let calls = done.tools.iter().enumerate().map(|(i,t)|
                            json!({"index":i,"id":t.id,"type":t.kind,"function":t.function})).collect::<Vec<_>>();
                        s.pending.push_back(s.meta.body(true, json!([{"index":0,"delta":{"tool_calls":calls},"finish_reason":null}])).to_string());
                    }
                    s.pending.push_back(
                        s.meta
                            .body(
                                true,
                                if s.meta.chat {
                                    json!([{"index":0,"delta":{},"finish_reason":done.reason}])
                                } else {
                                    json!([{"index":0,"text":"","finish_reason":done.reason}])
                                },
                            )
                            .to_string(),
                    );
                    if s.include_usage {
                        let mut body = s.meta.body(true, json!([]));
                        body["usage"] = usage(&done);
                        body["timings"] = json!(done.times);
                        s.pending.push_back(body.to_string());
                    }
                    s.pending.push_back("[DONE]".to_owned());
                    s.finished = true;
                }
                _ => {
                    s.pending.push_back(
                        json!({"error":{"message":"request failed during execution"}}).to_string(),
                    );
                    s.finished = true;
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

async fn collect(meta: Meta, mut rx: mpsc::Receiver<Frame>) -> Response {
    let mut text = String::new();
    while let Some(frame) = rx.recv().await {
        match frame {
            Frame::Text(t) => text.push_str(&t),
            Frame::Done(done) => {
                let mut body = meta.body(
                    false,
                    if meta.chat {
                        let mut message = json!({"role":"assistant","content":text});
                        if !done.tools.is_empty() {
                            message["tool_calls"] = json!(done.tools);
                        }
                        json!([{"index":0,"message":message,"finish_reason":done.reason}])
                    } else {
                        json!([{"index":0,"text":text,"finish_reason":done.reason}])
                    },
                );
                body["usage"] = usage(&done);
                body["timings"] = json!(done.times);
                return Json(body).into_response();
            }
            Frame::Failure => break,
        }
    }
    error(
        StatusCode::INTERNAL_SERVER_ERROR,
        "request failed during execution",
    )
}
