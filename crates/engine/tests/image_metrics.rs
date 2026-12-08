#![cfg(feature = "native")]

use ampweave::image_http::{self, ImageOutput, Options, Size};
use anyhow::{Context, Result};
use serde_json::json;
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::{net::TcpListener, sync::mpsc, time::timeout};

#[tokio::test]
async fn image_metrics_track_only_accepted_work_until_the_worker_releases_it() -> Result<()> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let base = format!("http://{}", listener.local_addr()?);
    let duration = Duration::from_secs(4);
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(duration)
        .build()?;
    let (jobs, mut worker) = mpsc::channel(1);
    let ready = Arc::new(AtomicBool::new(false));
    let app = image_http::router(
        Options {
            model: "fixture".into(),
            aliases: vec![],
            revision: None,
            default_size: Size {
                width: 32,
                height: 32,
            },
            sizes: vec![],
            default_steps: 1,
            max_steps: 1,
            max_pixels: 1024,
            max_references: 0,
        },
        Some("fixture-key"),
        jobs,
        ready.clone(),
    );
    let server = tokio::spawn(async move { axum::serve(listener, app).await });
    let url = format!("{base}/metrics");
    let scrape = || async {
        let response = client
            .get(&url)
            .bearer_auth("fixture-key")
            .send()
            .await?
            .error_for_status()?;
        assert_eq!(
            response.headers()["content-type"],
            "text/plain; version=0.0.4"
        );
        response.text().await
    };
    let generate = || {
        client
            .post(format!("{base}/v1/images/generations"))
            .bearer_auth("fixture-key")
            .json(&json!({"prompt":"fixture ".repeat(1025)}))
            .send()
    };
    assert_eq!(client.get(&url).send().await?.status(), 401);
    assert!(scrape().await?.contains("ampweave_ready 0\n"));
    assert_eq!(generate().await?.status(), 503);
    ready.store(true, Ordering::Release);

    let response = tokio::spawn(generate());
    let mut job = timeout(duration, worker.recv())
        .await?
        .context("expected a job")?;
    assert_eq!(job.request.prompt.len(), 8200);
    let queued = scrape().await?;
    assert!(queued.contains("ampweave_ready 1\n"));
    assert!(queued.contains("ampweave_queued 1\n"));
    assert!(queued.contains("ampweave_requests_total 1\n"));
    job.start();
    let active = scrape().await?;
    assert!(active.contains("ampweave_queued 0\n"));
    assert!(active.contains("ampweave_active 1\n"));
    assert_eq!(generate().await?.status(), 429);
    job.complete(Ok(ImageOutput {
        png: vec![1],
        mode: "fixture",
        generation_seconds: 0.0,
    }));
    assert_eq!(response.await??.status(), 200);

    let pending = tokio::spawn(generate());
    drop(
        timeout(duration, worker.recv())
            .await?
            .context("expected a second job")?,
    );
    assert_eq!(pending.await??.status(), 503);
    drop(worker);
    let finished = scrape().await?;
    for line in [
        "ready 0",
        "active 0",
        "queued 0",
        "requests_total 2",
        "completed_total 1",
        "failed_total 1",
    ] {
        assert!(finished.contains(&format!("ampweave_{line}\n")));
    }
    assert!(!finished.contains("ampweave_kv_"));
    assert!(!finished.contains("tokens_total"));
    server.abort();
    Ok(())
}
