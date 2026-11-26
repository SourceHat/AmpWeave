use anyhow::Result;
use meshify_core::{
    chat::ChatTokenizer,
    scheduler::{Batch, RequestId, Scheduler},
};
use meshify_engine::{
    http::Http,
    worker::{self, Command, Forward, Metrics},
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    sync::{Arc, atomic::Ordering::Release},
};
use tokio::sync::mpsc;

#[derive(Default)]
struct Fake(BTreeMap<RequestId, usize>);

impl Forward for Fake {
    fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
        let mut response = vec![];
        for w in batch.items.iter().filter(|w| w.logits) {
            let step = self.0.entry(w.id).or_default();
            let mut logits = vec![0.; 6];
            logits[[2, 3, 5][(*step).min(2)]] = 1.;
            *step += 1;
            response.push((w.id, logits));
        }
        Ok(response)
    }
}

#[tokio::test]
async fn serves_json_sse_usage_stops_and_http_errors() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(
        dir.path().join("tokenizer.json"),
        serde_json::to_vec(&json!({
            "version":"1.0","truncation":null,"padding":null,"added_tokens":[],
            "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
            "model":{"type":"WordLevel","vocab":{"[UNK]":0,"hello":1,"answer":2,"end":3,"other":4,"eos":5},"unk_token":"[UNK]"}
        }))?,
    )?;
    fs::write(
        dir.path().join("tokenizer_config.json"),
        serde_json::to_vec(&json!({
            "chat_template":"{{ messages[-1].content }}"
        }))?,
    )?;
    let tokenizer = Arc::new(ChatTokenizer::load(dir.path())?);
    let mut scheduler = Scheduler::new(16, 256, 2, 160)?;
    scheduler.set_chunks(128, 128)?;
    let (tx, rx) = mpsc::channel(32);
    let metrics = Arc::new(Metrics::default());
    metrics.ready.store(true, Release);
    let m = metrics.clone();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let base = format!("http://{}", listener.local_addr()?);
    let router = Http::new(
        tokenizer.clone(),
        tx.clone(),
        "fixture".into(),
        160,
        "mock",
        Some("fixture-key"),
        metrics,
    )
    .router();
    let owner = std::thread::spawn(move || {
        worker::run(Fake::default(), &tokenizer, &[5], scheduler, rx, m)
    });
    let server = tokio::spawn(async move { axum::serve(listener, router).await });
    let client = reqwest::Client::builder().no_proxy().build()?;
    let endpoint = format!("{base}/v1/chat/completions");
    let body = json!({"model":"fixture","messages":[{"role":"user","content":"hello"}],"max_completion_tokens":4});
    let make = |value: &Value| {
        client
            .post(&endpoint)
            .bearer_auth("fixture-key")
            .json(value)
    };
    assert_eq!(
        client.post(&endpoint).json(&body).send().await?.status(),
        401
    );
    let result = make(&body)
        .send()
        .await?
        .error_for_status()?
        .json::<Value>()
        .await?;
    assert_eq!(result["choices"][0]["message"]["content"], "answer end");
    assert_eq!(result["choices"][0]["finish_reason"], "stop");
    assert_eq!(result["usage"]["prompt_tokens"], 1);
    assert_eq!(result["usage"]["completion_tokens"], 3);
    let first_wait = result["timings"]["first_prefill_wait_ms"].as_f64().unwrap();
    assert!(first_wait >= 0.);
    assert_eq!(
        result["timings"]["prefill_wait_ms"].as_f64(),
        Some(first_wait)
    );

    let mut stream = body.clone();
    stream["messages"][0]["content"] = json!(vec!["hello"; 129].join(" "));
    stream["stream"] = json!(true);
    stream["stream_options"] = json!({"include_usage":true});
    stream["stop"] = json!(" end");
    let sse = make(&stream)
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    assert!(sse.contains("\"content\":\"answer\"") && sse.ends_with("data: [DONE]\n\n"));
    assert!(!sse.contains("\"content\":\"end\""));
    assert!(sse.contains("\"completion_tokens\":2"));
    assert!(sse.contains("\"prompt_tokens\":129"));
    let usage = sse
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .find(|frame| frame.get("timings").is_some())
        .expect("usage timing frame");
    let first_wait = usage["timings"]["first_prefill_wait_ms"].as_f64().unwrap();
    assert!(usage["timings"]["prefill_wait_ms"].as_f64().unwrap() >= first_wait);

    let mut with_tools = body.clone();
    with_tools["stream"] = json!(true);
    with_tools["tools"] = json!([{"type":"function","function":{"name":"read"}}]);
    let sse = make(&with_tools)
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    let text: Vec<String> = sse
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .filter_map(|frame| {
            frame["choices"][0]["delta"]["content"]
                .as_str()
                .map(str::to_owned)
        })
        .collect();
    assert_eq!(text, ["answer", " end"]);
    assert!(sse.ends_with("data: [DONE]\n\n"));

    let metrics = client
        .get(format!("{base}/metrics"))
        .bearer_auth("fixture-key")
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    let pages = ["live", "idle_cached", "free"]
        .into_iter()
        .map(|state| {
            let label = format!("meshify_kv_pages{{state=\"{state}\"}} ");
            metrics
                .lines()
                .find_map(|line| line.strip_prefix(&label))
                .expect("KV page state gauge")
                .parse::<usize>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(pages.into_iter().sum::<usize>(), 256 / 16);

    let mut over = body.clone();
    over["max_completion_tokens"] = json!(160);
    assert_eq!(make(&over).send().await?.status(), 400);
    over = body;
    over["logprobs"] = json!(true);
    assert_eq!(make(&over).send().await?.status(), 400);
    tx.send(Command::Shutdown).await.unwrap();
    owner.join().expect("fake GPU owner panicked")?;
    server.abort();
    Ok(())
}
