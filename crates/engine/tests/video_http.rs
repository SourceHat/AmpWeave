#![cfg(feature = "native")]

use ampweave::video_http::{self, Control, Failure, Options, Size, VideoOutput};
use anyhow::{Context, Result};
use axum::body::Bytes;
use reqwest::{Client, StatusCode};
use serde_json::{Value, json};
use std::{sync::Arc, time::Duration};
use tokio::{net::TcpListener, sync::mpsc};

#[tokio::test]
async fn video_job_survives_client_disconnect_and_holds_its_slot_through_cancel() -> Result<()> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let base = format!("http://{}", listener.local_addr()?);
    let client = Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(5))
        .build()?;
    let (tx, mut rx) = mpsc::channel(1);
    let control = Arc::new(Control::default());
    let app = video_http::router(
        Options {
            model: "fixture".into(),
            aliases: vec!["fixture-alias".into()],
            default_size: Size {
                width: 48,
                height: 32,
            },
            sizes: vec![],
            default_seconds: 5,
            fps: 16,
            image_conditioning: true,
            text_conditioning: true,
        },
        Some("fixture-key"),
        tx,
        control.clone(),
    );
    let runner = tokio::spawn(async move { axum::serve(listener, app).await });
    let prompt = "fixture ".repeat(1200);
    let send = || {
        client
            .post(format!("{base}/v1/videos"))
            .bearer_auth("fixture-key")
            .json(&json!({
                "model":"fixture-alias", "prompt":prompt, "seconds":"1", "steps":2,
                "user":"ignored-extra-field",
            }))
            .send()
    };
    let get = |suffix: &str| {
        client
            .get(format!("{base}{suffix}"))
            .bearer_auth("fixture-key")
    };
    assert_eq!(send().await?.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        client.get(format!("{base}/metrics")).send().await?.status(),
        StatusCode::UNAUTHORIZED
    );
    control.loaded(Duration::from_millis(100));
    let first = send().await?;
    assert_eq!(first.status(), StatusCode::ACCEPTED);
    let first = first.json::<Value>().await?;
    let p = format!("/v1/videos/{}", first["id"].as_str().context("missing id")?);
    assert_eq!(first["status"], "queued");
    let mut job = rx.recv().await.context("missing video job")?;
    assert_eq!(job.request.prompt.len(), prompt.len());
    assert_eq!(job.request.frames, 17);
    assert!(job.start());
    job.progress("sampling", 40);
    let info: Value = get(&p).send().await?.json().await?;
    assert_eq!(info["progress"], 40);
    assert_eq!(info["status"], "in_progress");
    assert_eq!(
        get(&format!("{p}/content")).send().await?.status(),
        StatusCode::CONFLICT
    );
    client
        .delete(format!("{base}{p}"))
        .bearer_auth("fixture-key")
        .send()
        .await?
        .error_for_status()?;
    assert!(job.cancelled());
    assert_eq!(send().await?.status(), StatusCode::TOO_MANY_REQUESTS);
    let active = get("/metrics").send().await?.text().await?;
    assert!(active.contains("ampweave_active 1\n"));
    job.complete(Err(Failure::Generation));
    assert_eq!(
        get(&p).send().await?.json::<Value>().await?["status"],
        "cancelled"
    );

    let second: Value = send().await?.error_for_status()?.json().await?;
    let p = format!(
        "/v1/videos/{}",
        second["id"].as_str().context("missing id")?
    );
    let mut job = rx.recv().await.context("missing replacement job")?;
    assert!(job.start());
    let media = Bytes::from_static(b"fixture MP4 body");
    job.complete(Ok(VideoOutput {
        mp4: media.clone(),
        metrics: json!({"frames":17}),
    }));
    let rendered = get(&format!("{p}/content"))
        .send()
        .await?
        .error_for_status()?;
    assert_eq!(rendered.headers()["content-type"], "video/mp4");
    assert_eq!(rendered.headers()["cache-control"], "no-store");
    assert_eq!(rendered.bytes().await?, media);
    let metrics = get("/metrics").send().await?.text().await?;
    assert!(metrics.contains("ampweave_completed_total 1\n"));
    assert!(metrics.contains("ampweave_active 0\n"));
    client
        .post(format!("{base}/v1/drain"))
        .bearer_auth("fixture-key")
        .send()
        .await?
        .error_for_status()?;
    assert_eq!(send().await?.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        get("/health").send().await?.json::<Value>().await?["status"],
        "draining"
    );
    runner.abort();
    Ok(())
}
