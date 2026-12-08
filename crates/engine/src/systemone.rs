//! Native, bounded SystemOne service for Clef's joint decision head.

use crate::{
    http::{auth, error},
    metrics::{Prometheus, jobs},
};
use ampweave_core::{
    gguf::{
        Archive,
        clef::{Contract, Layout, SystemOne},
    },
    sha_bytes,
};
use ampweave_cuda::native::{
    Gpu,
    qwen_hybrid::clef::{Diagnostic, Runner},
};
use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    body::to_bytes,
    extract::{Request, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde_json::{Value, json};
use std::{
    future::Future,
    net::SocketAddr,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    },
    time::Duration,
};
use tokio::sync::{Semaphore, mpsc, oneshot};

pub struct Settings {
    pub model_file: PathBuf,
    pub expected_sha256: String,
    pub device: String,
    pub bind: SocketAddr,
    pub token: Option<String>,
    pub served_name: String,
    pub context: usize,
    pub rows: usize,
    pub vram_limit: Option<u64>,
    pub int8_projections: bool,
}

type Reply = std::result::Result<Value, (StatusCode, String)>;

enum Work {
    Score {
        body: Value,
        cancelled: Arc<AtomicBool>,
        reply: oneshot::Sender<Reply>,
        activity: jobs::Request,
    },
    Shutdown,
}

#[derive(Default)]
struct Counters {
    ready: AtomicBool,
    stopping: AtomicBool,
    activity: Arc<jobs::Activity>,
    tokens: AtomicU64,
}

struct Http {
    model: String,
    key: Option<[u8; 32]>,
    commands: mpsc::Sender<Work>,
    intake: Semaphore,
    body_limit: usize,
    status: Arc<Counters>,
}

struct CancelOnDrop(Arc<AtomicBool>);
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Relaxed);
    }
}

pub async fn serve(
    settings: Settings,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<()> {
    // Validate cheap geometry and file headers before binding. CUDA is owned
    // by the worker so verification and model load don't block HTTP readiness.
    let archive = Archive::open(&settings.model_file)?;
    let layout = Layout::read(&archive)?;
    ensure!(
        (1..=layout.text.max_position_embeddings).contains(&settings.context),
        "invalid SystemOne context"
    );
    let limit = settings.context.saturating_mul(32).saturating_add(64 << 10);
    let listener = tokio::net::TcpListener::bind(settings.bind)
        .await
        .context("bind SystemOne server")?;
    let (tx, rx) = mpsc::channel(4);
    let counters = Arc::new(Counters::default());
    let http = Arc::new(Http {
        model: settings.served_name.clone(),
        key: settings.token.as_ref().map(|key| sha_bytes(key.as_bytes())),
        commands: tx.clone(),
        intake: Semaphore::new(5),
        body_limit: limit,
        status: counters.clone(),
    });
    let (exit, exited) = oneshot::channel();
    let m = counters.clone();
    let owner = std::thread::Builder::new()
        .name("ampweave-systemone-cuda".into())
        .spawn(move || {
            let result = work(settings, archive, layout, rx, &m);
            m.ready.store(false, Relaxed);
            let _ = exit.send(());
            result
        })?;
    let app = Router::new()
        .route("/healthz", get(|| async { StatusCode::OK }))
        .route("/health", get(health))
        .route("/readyz", get(ready))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(models))
        .route("/v1/systemone", post(score))
        .with_state(http);
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            tokio::select! {
                _ = shutdown => {
                    counters.stopping.store(true, Relaxed);
                    counters.ready.store(false, Relaxed);
                    let _ = tx.send(Work::Shutdown).await;
                }
                _ = exited => {},
            }
        })
        .await?;
    tokio::task::spawn_blocking(move || {
        owner
            .join()
            .map_err(|_| anyhow::anyhow!("SystemOne worker panicked"))?
    })
    .await??;
    Ok(())
}

fn work(
    settings: Settings,
    archive: Archive,
    layout: Layout,
    mut rx: mpsc::Receiver<Work>,
    status: &Counters,
) -> Result<()> {
    ensure!(
        archive
            .digest()?
            .eq_ignore_ascii_case(&settings.expected_sha256),
        "SystemOne GGUF digest mismatch"
    );
    let contract = layout.contract;
    let api = SystemOne::load(&archive, &layout)?;
    let mut runner = Runner::load_with_diagnostic(
        Gpu::open_ampweave(&settings.device)?,
        archive,
        layout,
        settings.context,
        settings.rows,
        settings.vram_limit,
        Diagnostic {
            int8_projection: settings.int8_projections,
            ..Diagnostic::default()
        },
    )?;
    if status.stopping.load(Relaxed) {
        return Ok(());
    }
    let example = json!({
        "state": if contract == Contract::SourceHatRlcd { json!({"context":"Ready"}) } else { json!("Ready") },
        "questions": {
            "ready":{"type":"noul","instructions":"Is the state ready?",
                "criteria":{"false":"Not ready","true":"Ready"}}
        },
    });
    let warm = api.prepare(&example, 512)?;
    // Very small context limits can legitimately reject the warmup shape.
    if warm.tokens.len() <= settings.context {
        let scores = runner.score(&warm, || status.stopping.load(Relaxed))?;
        api.answer(&settings.served_name, &warm, &scores)?;
    }
    status.ready.store(true, Relaxed);
    while let Some(work) = rx.blocking_recv() {
        let Work::Score {
            body,
            cancelled,
            reply,
            mut activity,
        } = work
        else {
            break;
        };
        let cancelled = || cancelled.load(Relaxed) || status.stopping.load(Relaxed);
        if cancelled() {
            drop(activity);
            let _ = reply.send(Err((
                StatusCode::SERVICE_UNAVAILABLE,
                "request cancelled".into(),
            )));
            continue;
        }
        activity.start();
        let prompt = match api.prepare(&body, settings.context) {
            Ok(prompt) => prompt,
            Err(e) => {
                drop(activity);
                let _ = reply.send(Err((StatusCode::BAD_REQUEST, e.to_string())));
                continue;
            }
        };
        let result = runner
            .score(&prompt, cancelled)
            .and_then(|scores| api.answer(&settings.served_name, &prompt, &scores));
        if result.is_ok() {
            status.tokens.fetch_add(prompt.tokens.len() as u64, Relaxed);
        }
        activity.finish(result.is_ok());
        match result {
            Ok(answer) => {
                let _ = reply.send(Ok(answer));
            }
            Err(e) if cancelled() => {
                let _ = reply.send(Err((
                    StatusCode::SERVICE_UNAVAILABLE,
                    "request cancelled".into(),
                )));
                // A device failure during an in-flight cancellation must still exit.
                if e.to_string() != "Clef request cancelled" {
                    return Err(e);
                }
            }
            Err(e) if e.to_string() == "Clef decision workspace exceeds available GPU memory" => {
                let _ = reply.send(Err((StatusCode::BAD_REQUEST, e.to_string())));
            }
            Err(e) => {
                let _ = reply.send(Err((
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "decision execution failed".into(),
                )));
                return Err(e);
            }
        }
    }
    Ok(())
}

fn is_ready(http: &Http) -> bool {
    http.status.ready.load(Relaxed)
        && !http.status.stopping.load(Relaxed)
        && !http.commands.is_closed()
}

async fn ready(State(s): State<Arc<Http>>) -> StatusCode {
    if is_ready(&s) {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

async fn health(State(s): State<Arc<Http>>) -> Response {
    if is_ready(&s) {
        Json(json!({"status":"ok"})).into_response()
    } else {
        error(StatusCode::SERVICE_UNAVAILABLE, "model is not ready")
    }
}

async fn models(State(s): State<Arc<Http>>, headers: HeaderMap) -> Response {
    if !auth(s.key.as_ref(), &headers) {
        return error(StatusCode::UNAUTHORIZED, "API token required");
    }
    Json(json!({"object":"list","data":[{"id":s.model,"object":"model","owned_by":"ampweave"}]}))
        .into_response()
}

async fn metrics(State(s): State<Arc<Http>>, headers: HeaderMap) -> Response {
    if !auth(s.key.as_ref(), &headers) {
        return error(StatusCode::UNAUTHORIZED, "API token required");
    }
    let counts = s.status.activity.snapshot();
    let mut out = Prometheus::new(is_ready(&s));
    out.scalar("running_requests", counts.active);
    out.scalar("completed_requests_total", counts.completed);
    out.scalar(
        "computed_prompt_tokens_total",
        s.status.tokens.load(Relaxed),
    );
    counts.report(&mut out);
    out.response()
}

async fn score(State(s): State<Arc<Http>>, request: Request) -> Response {
    if !auth(s.key.as_ref(), request.headers()) {
        return error(StatusCode::UNAUTHORIZED, "API token required");
    }
    if !is_ready(&s) {
        return error(StatusCode::SERVICE_UNAVAILABLE, "model is not ready");
    }
    let Ok(_permit) = s.intake.try_acquire() else {
        return error(StatusCode::TOO_MANY_REQUESTS, "decision queue is full");
    };
    let bytes = match tokio::time::timeout(
        Duration::from_secs(30),
        to_bytes(request.into_body(), s.body_limit),
    )
    .await
    {
        Err(_) => return error(StatusCode::REQUEST_TIMEOUT, "decision upload timed out"),
        Ok(Err(_)) => {
            return error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "decision body exceeds the configured limit",
            );
        }
        Ok(Ok(bytes)) => bytes,
    };
    let Ok(body) = serde_json::from_slice(&bytes) else {
        return error(StatusCode::BAD_REQUEST, "invalid JSON decision");
    };
    let (reply, result) = oneshot::channel();
    let cancel = CancelOnDrop(Arc::new(AtomicBool::new(false)));
    let admit = match s.commands.try_reserve() {
        Ok(admit) => admit,
        Err(mpsc::error::TrySendError::Full(_)) => {
            return error(StatusCode::TOO_MANY_REQUESTS, "decision queue is full");
        }
        Err(mpsc::error::TrySendError::Closed(_)) => {
            return error(
                StatusCode::SERVICE_UNAVAILABLE,
                "decision worker is unavailable",
            );
        }
    };
    admit.send(Work::Score {
        body,
        cancelled: cancel.0.clone(),
        reply,
        activity: s.status.activity.accept(),
    });
    match result.await {
        Ok(Ok(out)) => Json(out).into_response(),
        Ok(Err((code, message))) => error(code, message),
        Err(_) => error(
            StatusCode::SERVICE_UNAVAILABLE,
            "decision worker is unavailable",
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;

    #[tokio::test]
    async fn decision_metrics_count_queued_and_failed_work_without_inventing_tokens() -> Result<()>
    {
        let (commands, mut worker) = mpsc::channel(4);
        let status = Arc::new(Counters::default());
        status.ready.store(true, Relaxed);
        let s = Arc::new(Http {
            model: "fixture".into(),
            key: None,
            commands,
            intake: Semaphore::new(5),
            body_limit: 64,
            status,
        });
        let scrape = || async {
            let response = metrics(State(s.clone()), HeaderMap::new()).await;
            let body = to_bytes(response.into_body(), 4096).await?;
            Ok::<_, anyhow::Error>(String::from_utf8(body.to_vec())?)
        };
        let handler = tokio::spawn(score(State(s.clone()), Request::new(Body::from("{}"))));
        let work = tokio::time::timeout(Duration::from_secs(4), worker.recv()).await?;
        let Some(Work::Score {
            reply,
            mut activity,
            ..
        }) = work
        else {
            anyhow::bail!("missing decision job");
        };
        assert!(scrape().await?.contains("ampweave_queued 1\n"));
        activity.start();
        let running = scrape().await?;
        assert!(running.contains("ampweave_active 1\n"));
        assert!(running.contains("ampweave_running_requests 1\n"));
        activity.finish(false);
        let _ = reply.send(Err((StatusCode::BAD_REQUEST, "invalid decision".into())));
        assert_eq!(handler.await?.status(), 400);
        let finished = scrape().await?;
        for line in [
            "active 0",
            "queued 0",
            "requests_total 1",
            "completed_requests_total 0",
            "failed_total 1",
            "computed_prompt_tokens_total 0",
        ] {
            assert!(finished.contains(&format!("ampweave_{line}\n")));
        }
        assert!(!finished.contains("generated_tokens_total"));
        Ok(())
    }
}
