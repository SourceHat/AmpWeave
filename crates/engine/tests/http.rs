use ampweave::{
    http::Http,
    worker::{self, Forward, Metrics, StartupStage},
};
use ampweave_core::{
    chat::ChatTokenizer,
    scheduler::{Batch, GenerationRow, RequestId, Scheduler, ScoreRow, SnapshotKey},
};
use anyhow::Result;
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
    },
    time::Duration,
};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    net::TcpStream,
    sync::mpsc,
};

#[derive(Default)]
struct Fake {
    steps: BTreeMap<RequestId, usize>,
    eos_at: Option<usize>,
}

impl Forward for Fake {
    fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
        let mut response = vec![];
        for w in batch.items.iter().filter(|w| w.logits) {
            if w.tokens.contains(&4) {
                anyhow::bail!("test model worker failure");
            }
            let step = self.steps.entry(w.id).or_default();
            let token = if *step + 1 >= self.eos_at.unwrap_or(3) {
                5
            } else if *step == 0 {
                2
            } else {
                3
            };
            let mut logits = vec![0.; 6];
            logits[token] = 1.;
            *step += 1;
            response.push((w.id, logits));
        }
        Ok(response)
    }
}

async fn unfinished_upload(addr: SocketAddr, token: &str) -> Result<TcpStream> {
    let mut client = TcpStream::connect(addr).await?;
    client
        .write_all(
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: 128\r\n\r\n{{"
            )
            .as_bytes(),
        )
        .await?;
    Ok(client)
}

async fn check_intake(client: &reqwest::Client, addr: SocketAddr) -> Result<()> {
    let probe = || {
        client
            .post(format!("http://{addr}/v1/completions"))
            .bearer_auth("fixture-key")
            .header("content-type", "application/json")
            .body("{")
    };
    let mut uploads = Vec::new();
    for _ in 0..36 {
        uploads.push(unfinished_upload(addr, "fixture-key").await?);
    }
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            match probe().send().await?.status().as_u16() {
                429 => return Ok::<_, reqwest::Error>(()),
                400 => tokio::task::yield_now().await,
                status => panic!("unexpected status {status}"),
            }
        }
    })
    .await
    .expect("incomplete bodies must occupy the shared intake slots")?;

    let health = client.get(format!("http://{addr}/readyz")).send().await?;
    assert_eq!(health.status(), 200);
    let mut denied = BufReader::new(unfinished_upload(addr, "wrong-key").await?);
    let mut status = String::new();
    tokio::time::timeout(Duration::from_secs(2), denied.read_line(&mut status)).await??;
    assert!(status.starts_with("HTTP/1.1 401 "));
    drop(uploads);
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            match probe().send().await?.status().as_u16() {
                400 => return Ok::<_, reqwest::Error>(()),
                429 => tokio::task::yield_now().await,
                status => panic!("unexpected status {status}"),
            }
        }
    })
    .await
    .expect("disconnected uploads must release their slots")?;
    Ok(())
}

fn fixture_tokenizer() -> Result<Arc<ChatTokenizer>> {
    let dir = tempfile::tempdir()?;
    fs::write(
        dir.path().join("tokenizer.json"),
        serde_json::to_vec(&json!({
            "version":"1.0","truncation":null,"padding":null,
            "added_tokens":[{"id":6,"content":"<turn>","single_word":false,"lstrip":false,
                "rstrip":false,"normalized":false,"special":true}],
            "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
            "model":{"type":"WordLevel","vocab":{"[UNK]":0,"hello":1,"answer":2,"end":3,"other":4,"eos":5},"unk_token":"[UNK]"}
        }))?,
    )?;
    fs::write(
        dir.path().join("tokenizer_config.json"),
        serde_json::to_vec(&json!({
            "chat_template": concat!(
                "{% for msg in messages %}{% if msg.role == 'system' and not loop.first %}",
                "{{ raise_exception('System message must be at the beginning.') }}{% endif %}{% endfor %}",
                "{% if messages[0].role == 'system' %}{{ messages[0].content }} {% endif %}",
                "{{ messages[-1].content }}{% for tool in tools %} {{ tool.function.name }}{% endfor %}"
            )
        }))?,
    )?;
    Ok(Arc::new(ChatTokenizer::load(dir.path())?))
}

fn image_tokenizer(
    tower: impl ampweave_core::vision_cpu::Tower + 'static,
) -> Result<Arc<ChatTokenizer>> {
    let dir = tempfile::tempdir()?;
    let controls = ["[IMG]", "[IMG_BREAK]", "[IMG_END]"];
    let ids = [10, 12, 13];
    let specials = controls
        .iter()
        .zip(ids)
        .map(|(name, id)| {
            json!({
                "id":id,"content":name,"single_word":false,"lstrip":false,
                "rstrip":false,"normalized":false,"special":true
            })
        })
        .collect::<Vec<_>>();
    fs::write(
        dir.path().join("tokenizer.json"),
        serde_json::to_vec(&json!({
            "version":"1.0","truncation":null,"padding":null,"added_tokens":specials,
            "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
            "model":{"type":"WordLevel","vocab":{"[UNK]":0,"hello":1,"answer":2,"end":3,"other":4,"eos":5,
              "6":6,"7":7,"8":8,"9":9,"[IMG]":10,"11":11,"[IMG_BREAK]":12,"[IMG_END]":13},"unk_token":"[UNK]"}
        }))?,
    )?;
    fs::write(
        dir.path().join("tokenizer_config.json"),
        serde_json::to_vec(&json!({
            "chat_template":"{{ messages[-1].content }}"
        }))?,
    )?;
    Ok(Arc::new(
        ChatTokenizer::load_mistral5(dir.path())?
            .with_mistral5_vision(ampweave_core::vision_cpu::Encoder::new(tower, 1)?)?,
    ))
}

#[tokio::test]
async fn cpu_images_queue_separately_cancel_and_recover() -> Result<()> {
    use ampweave_core::{ampweave::vision::ImageInput, vision_cpu::Tower};
    use std::sync::atomic::AtomicBool;
    use tokio::time::timeout;
    struct Paused(Arc<AtomicBool>);
    impl Tower for Paused {
        fn project(&self, image: &ImageInput) -> Result<Vec<u16>> {
            Ok(vec![image.patches[0]])
        }
        fn project_checked(
            &self,
            image: &ImageInput,
            check: &(dyn Fn() -> Result<()> + Sync),
        ) -> Result<Vec<u16>> {
            if self.0.load(Relaxed) {
                let until = std::time::Instant::now() + Duration::from_secs(8);
                loop {
                    check()?;
                    assert!(
                        std::time::Instant::now() < until,
                        "encoder did not see a disconnect"
                    );
                    std::thread::sleep(Duration::from_millis(2));
                }
            }
            if image.patches[0] > 0x8000 {
                anyhow::bail!("synthetic private encoder detail")
            }
            self.project(image)
        }
    }
    struct VisionFake(Fake);
    impl Forward for VisionFake {
        fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
            self.0.forward(batch)
        }
        fn prepare_images(&mut self, _: RequestId, images: Vec<ImageInput>) -> Result<()> {
            assert_eq!(images.len(), 1);
            assert_eq!(images[0].embeddings.as_ref().unwrap().len(), 1);
            assert!(images[0].patches.is_empty());
            Ok(())
        }
    }
    let paused = Arc::new(AtomicBool::new(true));
    let tokenizer = image_tokenizer(Paused(paused.clone()))?;
    let (tx, rx) = mpsc::channel(32);
    let metrics = Arc::new(Metrics::default());
    let router = Http::new(
        tokenizer.clone(),
        tx.clone(),
        "test".into(),
        160,
        "fixture",
        None,
        metrics.clone(),
    )
    .with_model_aliases(vec!["alias".into()])
    .router();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let base = format!("http://{}", listener.local_addr()?);
    let server = tokio::spawn(async move { axum::serve(listener, router).await });
    let scheduler = Scheduler::new(16, 256, 2, 160)?;
    let owner = std::thread::spawn(move || {
        worker::run(
            VisionFake(Fake::default()),
            &tokenizer,
            &[5],
            scheduler,
            rx,
            metrics,
        )
    });
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(5))
        .build()?;
    let stats = || client.get(format!("{base}/metrics"));
    let wait_for = |expected: &'static str| async move {
        timeout(Duration::from_secs(3), async {
            while !stats().send().await?.text().await?.contains(expected) {
                tokio::task::yield_now().await;
            }
            Ok::<_, reqwest::Error>(())
        })
        .await??;
        Ok::<_, anyhow::Error>(())
    };
    wait_for("ampweave_ready 1\n").await?;
    let listed: Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .await?
        .json()
        .await?;
    assert_eq!(listed["data"].as_array().unwrap().len(), 2);
    for m in listed["data"].as_array().unwrap() {
        assert_eq!(m["supports_vision"], true);
        assert_eq!(m["capabilities"]["image"], true);
        assert_eq!(m["capabilities"]["vision_device"], "cpu");
    }
    // One-pixel test fixtures. Blue simulates an encoder fault.
    const RED: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    const BLUE: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYPgPAAEDAQAIicLsAAAAAElFTkSuQmCC";
    const YELLOW: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4/58BAAT/Af9dfQKHAAAAAElFTkSuQmCC";
    let chat = |content: Value| {
        client
            .post(format!("{base}/v1/chat/completions"))
            .json(&json!({
                "model":"alias", "messages":[{"role":"user","content":content}],
                "temperature":0, "max_tokens":4
            }))
    };
    let image = |png: &str| {
        chat(
            json!([{"type":"image_url","image_url":{"url":format!("data:image/png;base64,{png}")}}]),
        )
    };
    let mut pending = tokio::task::JoinSet::new();
    for _ in 0..4 {
        pending.spawn(image(RED).send());
    }
    wait_for("ampweave_cpu_vision_inflight 4\n").await?;
    assert_eq!(image(RED).send().await?.status(), 429);
    assert_eq!(chat(json!("hello")).send().await?.status(), 200);
    pending.shutdown().await;
    wait_for("ampweave_cpu_vision_inflight 0\n").await?;
    paused.store(false, Relaxed);
    assert_eq!(image("AAAA").send().await?.status(), 400);
    let fault = image(BLUE).send().await?;
    assert_eq!(fault.status(), 503);
    assert!(!fault.text().await?.contains("private"));
    assert_eq!(image(RED).send().await?.status(), 200);
    let report = stats().send().await?.text().await?;
    assert!(report.contains("ampweave_cpu_vision_failures_total 1\n"));
    assert!(report.contains("ampweave_cpu_vision_images_total 1\n"));
    // Keep text and placeholder IDs identical. Only matching image bytes
    // may reuse the prefetched pages.
    for (png, hit) in [(RED, false), (RED, true), (YELLOW, false)] {
        let body = json!({
            "model":"alias","cache_salt":"vision-prefix","input":[{"role":"user","content":[
                {"type":"input_image","image_url":format!("data:image/png;base64,{png}")},
                {"type":"input_text","text":" hello".repeat(40)}
            ]}],"temperature":0,"max_output_tokens":4
        });
        let response: Value = client
            .post(format!("{base}/v1/responses"))
            .json(&body)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        let cached = response["usage"]["input_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap();
        assert_eq!(cached > 0, hit, "red={} cached={cached}", png == RED);
    }
    let report = stats().send().await?.text().await?;
    // Unsalted red, salted red and changed bytes are distinct. The second
    // salted red should hit both the CPU projection and decoder prefix.
    assert!(report.contains("ampweave_cpu_vision_images_total 3\n"));
    assert!(report.contains("ampweave_cpu_vision_cache_hits_total 1\n"));
    assert!(report.contains("ampweave_encoded_images_total 3\n"));
    tx.send(worker::Command::Shutdown).await?;
    owner.join().expect("fixture worker panicked")?;
    server.abort();
    Ok(())
}

#[tokio::test]
async fn serves_json_sse_usage_stops_and_http_errors() -> Result<()> {
    let tokenizer = fixture_tokenizer()?;
    let mut scheduler = Scheduler::new(16, 256, 2, 160)?;
    scheduler.set_chunks(128, 128)?;
    let (tx, rx) = mpsc::channel(32);
    let metrics = Arc::new(Metrics::default());
    let m = metrics.clone();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let base = format!("http://{addr}");
    let router = Http::new(
        tokenizer.clone(),
        tx.clone(),
        "fixture".into(),
        160,
        "mock",
        Some("fixture-key"),
        metrics,
    )
    .with_model_aliases(vec![
        "fixture-legacy".into(),
        "fixture".into(),
        "fixture-legacy".into(),
    ])
    .router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await });
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(3))
        .build()?;
    let listed: Value = client
        .get(format!("{base}/v1/models"))
        .bearer_auth("fixture-key")
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert_eq!(listed["data"][0]["id"], "fixture");
    assert_eq!(listed["data"][0]["owned_by"], "ampweave");
    assert_eq!(listed["data"].as_array().unwrap().len(), 2);
    assert_eq!(listed["data"][1]["id"], "fixture-legacy");
    assert_eq!(listed["data"][1]["root"], "fixture");
    for model in listed["data"].as_array().unwrap() {
        assert_eq!(model["max_model_len"], 160);
        assert_eq!(model["capabilities"]["image"], false);
        assert_eq!(model["supports_vision"], false);
        assert!(model["capabilities"]["vision_device"].is_null());
    }
    let endpoint = format!("{base}/v1/chat/completions");
    let body = json!({
        "model":"fixture-legacy",
        "messages":[{"role":"user","content":"hello","name":"fixture_user"}],
        "max_completion_tokens":4,
        "parallel_tool_calls":false,
        "logprobs":true,
        "user":"claude-session",
        "prompt_cache_key":"claude-session",
        "top_k":20,
        "frequency_penalty":0.0,
        "metadata":{"source":"fixture"},
        "litellm_params":{"model":"local/glm-5.3-flash"},
    });
    let make = |value: &Value| {
        client
            .post(&endpoint)
            .bearer_auth("fixture-key")
            .json(value)
    };
    let readiness = || client.get(format!("{base}/readyz"));
    let health = || client.get(format!("{base}/health"));
    let read_metrics = || {
        client
            .get(format!("{base}/metrics"))
            .bearer_auth("fixture-key")
    };
    assert_eq!(readiness().send().await?.status(), 503);
    assert_eq!(make(&body).send().await?.status(), 503);
    let preparing = health().send().await?;
    assert_eq!(preparing.status(), 503);
    let preparing: Value = preparing.json().await?;
    assert_eq!(preparing["startup"]["stage"], "preparing");
    assert!(preparing["startup"].get("layers").is_none());
    m.report_startup(StartupStage::Weights, Some((7, 40)));
    let loading: Value = health().send().await?.json().await?;
    assert_eq!(loading["status"], "loading");
    assert_eq!(loading["startup"]["stage"], "loading_weights");
    assert_eq!(
        loading["startup"]["layers"],
        json!({"staged":7,"expected":40})
    );
    assert!(loading["startup"]["seconds_since_progress"].is_u64());
    let loading_metrics = read_metrics()
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    for sample in [
        "ampweave_ready 0\n",
        "ampweave_startup_stage{stage=\"loading_weights\"} 1\n",
        "ampweave_startup_layers_staged 7\n",
        "ampweave_startup_layers_expected 40\n",
    ] {
        assert!(loading_metrics.contains(sample));
    }
    m.report_startup(StartupStage::Weights, Some((40, 40)));
    m.report_startup(StartupStage::Runtime, None);
    let runtime: Value = health().send().await?.json().await?;
    assert_eq!(runtime["startup"]["stage"], "setting_up_runtime");
    m.report_startup(StartupStage::Warmup, None);
    let warming: Value = health().send().await?.json().await?;
    assert_eq!(warming["startup"]["stage"], "warmup");
    assert_eq!(warming["startup"]["layers"]["staged"], 40);
    assert_eq!(readiness().send().await?.status(), 503);
    let owner = std::thread::spawn(move || {
        worker::run(Fake::default(), &tokenizer, &[5], scheduler, rx, m)
    });
    tokio::time::timeout(Duration::from_secs(2), async {
        while readiness().send().await?.status() != 200 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        Ok::<_, reqwest::Error>(())
    })
    .await??;
    let online: Value = health().send().await?.error_for_status()?.json().await?;
    assert_eq!(online, json!({"status":"ready"}));
    check_intake(&client, addr).await?;
    assert_eq!(
        client.post(&endpoint).json(&body).send().await?.status(),
        401
    );
    let mut image_request = body.clone();
    image_request["messages"][0]["content"] = json!([
        {"type":"text", "text":"describe"},
        {"type":"image_url", "image_url":{"url":"data:image/png;base64,AAAA"}}
    ]);
    let image_error = make(&image_request).send().await?;
    assert_eq!(image_error.status(), 400);
    assert!(
        image_error
            .text()
            .await?
            .contains("does not support image input")
    );
    let result = make(&body)
        .send()
        .await?
        .error_for_status()?
        .json::<Value>()
        .await?;
    assert!(
        result["id"]
            .as_str()
            .unwrap()
            .starts_with("chatcmpl-ampweave-")
    );
    assert_eq!(result["choices"][0]["message"]["content"], "answer end");
    assert_eq!(result["model"], "fixture");
    assert_eq!(result["choices"][0]["finish_reason"], "stop");
    assert_eq!(result["usage"]["prompt_tokens"], 1);
    assert_eq!(result["usage"]["completion_tokens"], 3);
    let first_wait = result["timings"]["first_prefill_wait_ms"].as_f64().unwrap();
    assert!(first_wait >= 0.);
    assert_eq!(
        result["timings"]["prefill_wait_ms"].as_f64(),
        Some(first_wait)
    );

    let mut many_tools = body.clone();
    many_tools["tools"] = Value::Array(
        (0..100)
            .map(|i| {
                json!({"type":"function","function":{
                    "name":format!("{}{i}", "fixture_tool_".repeat(6)),
                    "parameters":{"type":"object"}
                }})
            })
            .collect(),
    );
    let result: Value = make(&many_tools)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert_eq!(result["usage"]["prompt_tokens"], 101);
    assert_eq!(result["choices"][0]["message"]["content"], "answer end");

    let mut stream = body.clone();
    stream["messages"][0]["content"] = json!(vec!["hello"; 129].join(" "));
    stream["stream"] = json!(true);
    stream["stream_options"] = json!({"include_usage":true,"extra":true});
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

    let computed = |metrics: &str| {
        metrics
            .lines()
            .find_map(|line| line.strip_prefix("ampweave_computed_prompt_tokens_total "))
            .expect("computed prompt counter")
            .parse::<u64>()
    };
    let metrics = read_metrics()
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    let pages = ["live", "idle_cached", "free"]
        .into_iter()
        .map(|state| {
            let label = format!("ampweave_kv_pages{{state=\"{state}\"}} ");
            metrics
                .lines()
                .find_map(|line| line.strip_prefix(&label))
                .expect("KV page state gauge")
                .parse::<usize>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(pages.iter().sum::<usize>(), 256 / 16);
    assert!(metrics.contains("ampweave_kv_budget_tokens 256\n"));
    assert!(metrics.contains(&format!("ampweave_kv_used_tokens {}\n", pages[0] * 16)));
    assert!(metrics.contains(&format!("ampweave_kv_cached_tokens {}\n", pages[1] * 16)));
    assert_eq!(computed(&metrics)?, 1 + 101 + 129 + 2);
    assert!(metrics.contains("ampweave_ready 1\n"));
    assert!(!metrics.contains("ampweave_startup_"));
    assert!(metrics.contains("ampweave_kv_page_size_tokens 16\n"));
    assert!(metrics.contains("ampweave_generated_tokens_total 11\n"));

    // All of these requests encode the same tokens. Only the salt changes.
    let content = vec!["hello"; 33].join(" ");
    let mut salted = body.clone();
    salted["messages"][0]["content"] = json!(content);
    for (salt, expected) in [("one", 0), ("one", 32), ("two", 0)] {
        salted["cache_salt"] = json!(salt);
        let reply: Value = make(&salted)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        assert_eq!(
            reply["usage"]["prompt_tokens_details"]["cached_tokens"],
            expected
        );
    }
    let completion: Value = client
        .post(format!("{base}/v1/completions"))
        .bearer_auth("fixture-key")
        .json(
            &json!({"model":"fixture", "prompt":content, "max_tokens":4, "cache_salt":"one",
                      "metadata":{"source":"fixture"}, "logprobs":3}),
        )
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert_eq!(
        completion["usage"]["prompt_tokens_details"]["cached_tokens"],
        32
    );
    salted["cache_salt"] = json!("x".repeat(257));
    assert_eq!(make(&salted).send().await?.status(), 200);

    let mut named = body.clone();
    named["messages"] = json!([
        {"role":"tool","content":[{"type":"output_text","text":"hello"}],"tool_call_id":"trimmed"},
        {"role":"assistant","content":null,"tool_calls":null},
        {"role":"user","content":[{"type":"input_text","text":"hello"}]}
    ]);
    named["stream"] = Value::Null;
    named["tools"] = json!([
        {"type":"not_supported"},
        {"type":"function","function":{"name":"lookup"}},
        {"type":"function","function":{"name":"other"}}
    ]);
    named["tool_choice"] = json!({"type":"function","function":{"name":"lookup"}});
    let selected: Value = make(&named)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    named["messages"]
        .as_array_mut()
        .unwrap()
        .insert(0, json!({"role":"system","content":"hello"}));
    named["tools"] = json!([{"type":"function","function":{"name":"lookup"}}]);
    named["tool_choice"] = json!("required");
    let required: Value = make(&named)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    named["tool_choice"] = json!("auto");
    let automatic: Value = make(&named)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    let prompt_tokens = |reply: &Value| reply["usage"]["prompt_tokens"].as_u64().unwrap();
    assert_eq!(prompt_tokens(&required), prompt_tokens(&selected) + 1);
    assert!(prompt_tokens(&required) > prompt_tokens(&automatic));
    named["tools"] = Value::Null;
    named["tool_choice"] = json!("required");
    assert_eq!(make(&named).send().await?.status(), 200);

    let mut over = body.clone();
    over["messages"][0]["content"] = json!(vec!["hello"; 159].join(" "));
    over["max_completion_tokens"] = json!(160);
    let capped: Value = make(&over).send().await?.error_for_status()?.json().await?;
    assert_eq!(capped["usage"]["completion_tokens"], 1);
    assert_eq!(capped["choices"][0]["finish_reason"], "length");
    over["messages"][0]["content"] = json!(vec!["hello"; 160].join(" "));
    assert_eq!(make(&over).send().await?.status(), 400);

    let after_salts = read_metrics()
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;

    let mut failure = body.clone();
    failure["messages"][0]["content"] = json!("other");
    assert_eq!(make(&failure).send().await?.status(), 500);
    let failure = owner.join().expect("fake GPU owner panicked").unwrap_err();
    assert_eq!(failure.to_string(), "test model worker failure");
    assert_eq!(readiness().send().await?.status(), 503);
    let stopped = health().send().await?;
    assert_eq!(stopped.status(), 503);
    assert_eq!(stopped.json::<Value>().await?, json!({"status":"stopped"}));
    assert_eq!(make(&body).send().await?.status(), 503);
    let after_failure = read_metrics()
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    assert_eq!(computed(&after_failure)?, computed(&after_salts)?);
    server.abort();
    Ok(())
}

#[tokio::test]
async fn responses_use_shared_admission_and_metrics() -> Result<()> {
    let tokenizer = fixture_tokenizer()?;
    let scheduler = Scheduler::new(16, 256, 2, 160)?;
    let (tx, rx) = mpsc::channel(32);
    let metrics = Arc::new(Metrics::default());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let base = format!("http://{}", listener.local_addr()?);
    let router = Http::new(
        tokenizer.clone(),
        tx.clone(),
        "fixture".into(),
        160,
        "mock",
        Some("fixture-key"),
        metrics.clone(),
    )
    .with_model_aliases(vec!["fixture-alias".into()])
    .router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await });
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(5))
        .build()?;
    let response_url = format!("{base}/v1/responses");
    let send = |body: &Value| {
        client
            .post(&response_url)
            .bearer_auth("fixture-key")
            .json(body)
    };
    let mut body = json!({
        "model":"fixture-alias", "input":"hello", "store":false,
        "max_output_tokens":6, "include":["reasoning.encrypted_content"],
        "service_tier":"auto", "metadata":{"fixture":"yes"},
    });
    assert_eq!(
        client
            .post(&response_url)
            .json(&body)
            .send()
            .await?
            .status(),
        401
    );
    assert_eq!(send(&body).send().await?.status(), 503);
    let observed = metrics.clone();
    let owner = std::thread::spawn(move || {
        worker::run(Fake::default(), &tokenizer, &[5], scheduler, rx, metrics)
    });
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if client.get(format!("{base}/readyz")).send().await?.status() == 200 {
                break Ok::<_, anyhow::Error>(());
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await??;
    let mut image_body = body.clone();
    image_body["input"] = json!([{"type":"message", "role":"user", "content":[
        {"type":"input_image", "image_url":"data:image/png;base64,AAAA"}
    ]}]);
    let image_error = send(&image_body).send().await?;
    assert_eq!(image_error.status(), 400);
    assert!(
        image_error
            .text()
            .await?
            .contains("does not support image input")
    );
    let invalid = send(&json!({
        "model":"fixture", "input":"hello", "previous_response_id":"resp_fixture"
    }))
    .send()
    .await?;
    assert_eq!(invalid.status(), 400);
    assert_eq!(
        invalid.json::<Value>().await?["error"]["type"],
        "invalid_request_error"
    );
    let too_long = send(&json!({
        "model":"fixture", "input":vec!["hello"; 160].join(" ")
    }))
    .send()
    .await?;
    assert_eq!(too_long.status(), 400);
    let reply: Value = send(&body).send().await?.error_for_status()?.json().await?;
    assert_eq!(reply["object"], "response");
    assert_eq!(reply["model"], "fixture");
    assert_eq!(reply["status"], "completed");
    assert_eq!(reply["output"][0]["content"][0]["type"], "output_text");

    body["stream"] = json!(true);
    body["max_output_tokens"] = json!(1);
    let stream = send(&body).send().await?.error_for_status()?;
    assert!(
        stream.headers()["content-type"]
            .to_str()?
            .starts_with("text/event-stream")
    );
    let data = stream.text().await?;
    let events = data
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(serde_json::from_str::<Value>)
        .collect::<serde_json::Result<Vec<_>>>()?;
    assert_eq!(events[0]["type"], "response.created");
    assert_eq!(events[1]["type"], "response.in_progress");
    assert!(
        events
            .iter()
            .any(|v| v["type"] == "response.output_text.delta")
    );
    let terminal = events.last().unwrap();
    assert_eq!(terminal["type"], "response.incomplete");
    assert_eq!(
        terminal["response"]["incomplete_details"]["reason"],
        "max_output_tokens"
    );
    assert_eq!(terminal["response"]["usage"]["output_tokens"], 1);
    assert_ne!(reply["id"], terminal["response"]["id"]);

    let chat: Value = client
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth("fixture-key")
        .json(&json!({"model":"fixture","messages":[{"role":"user","content":"hello"}]}))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert_eq!(chat["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        reply["usage"]["output_tokens"],
        chat["usage"]["completion_tokens"]
    );
    let generated = 2 * chat["usage"]["completion_tokens"].as_u64().unwrap() + 1;
    // The final frame can reach the client before the owner retires the slot.
    tokio::time::timeout(Duration::from_secs(2), async {
        while observed.completed.load(Relaxed) + observed.failed.load(Relaxed) < 3
            || observed.active.load(Relaxed) != 0
        {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await?;
    let stats = client
        .get(format!("{base}/metrics"))
        .bearer_auth("fixture-key")
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    for sample in [
        "ampweave_ready 1",
        "ampweave_requests_total 3",
        "ampweave_completed_total 3",
        "ampweave_failed_total 0",
        "ampweave_queued 0",
        "ampweave_active 0",
        "ampweave_kv_page_size_tokens 16",
    ] {
        assert!(
            stats.lines().any(|line| line == sample),
            "missing series: {sample}"
        );
    }
    assert!(
        stats
            .lines()
            .any(|line| line == format!("ampweave_generated_tokens_total {generated}"))
    );
    tx.send(worker::Command::Shutdown).await?;
    owner.join().expect("fixture worker panicked")?;
    server.abort();
    Ok(())
}

#[tokio::test]
async fn long_repeats_and_extensions_reuse_tokenization_in_the_same_scope() -> Result<()> {
    let tokenizer = fixture_tokenizer()?;
    let mut scheduler = Scheduler::new(16, 16_384, 2, 8192)?;
    scheduler.set_chunks(512, 256)?;
    let (tx, rx) = mpsc::channel(8);
    let metrics = Arc::new(Metrics::default());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let base = format!("http://{}", listener.local_addr()?);
    let router = Http::new(
        tokenizer.clone(),
        tx.clone(),
        "fixture".into(),
        8192,
        "mock",
        Some("fixture-key"),
        metrics.clone(),
    )
    .router();
    let serving = tokio::spawn(async move { axum::serve(listener, router).await });
    let runner = tokio::task::spawn_blocking(move || {
        worker::run(Fake::default(), &tokenizer, &[5], scheduler, rx, metrics)
    });
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(3))
        .build()?;
    let endpoint = format!("{base}/v1/chat/completions");
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            if client
                .get(format!("{base}/readyz"))
                .send()
                .await?
                .status()
                .is_success()
            {
                return Ok::<_, reqwest::Error>(());
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await??;
    let prompt = "hello ".repeat(3001) + "<turn>answer";
    let extended = prompt.clone() + "<turn>" + &"end ".repeat(16);
    let edited = extended.replacen("hello ", "end   ", 1);
    for (text, salt, tokens, cached_tokens, hits, reused) in [
        (prompt.clone(), "one", 3003, 0, 0, 0),
        (prompt, "one", 3003, 2992, 1, 0),
        (extended.clone(), "one", 3020, 2992, 1, 3001),
        (extended, "two", 3020, 0, 1, 3001),
        (edited, "one", 3020, 0, 1, 3001),
    ] {
        let response: Value = client
            .post(&endpoint)
            .bearer_auth("fixture-key")
            .json(&json!({
                "model":"fixture","messages":[{"role":"user","content":text}],
                "max_tokens":2,"cache_salt":salt,
            }))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        assert_eq!(response["usage"]["prompt_tokens"], tokens);
        assert_eq!(
            response["usage"]["prompt_tokens_details"]["cached_tokens"],
            cached_tokens
        );
        let metrics = client
            .get(format!("{base}/metrics"))
            .bearer_auth("fixture-key")
            .send()
            .await?
            .error_for_status()?
            .text()
            .await?;
        assert!(
            metrics
                .lines()
                .any(|line| line == format!("ampweave_tokenization_cache_hits_total {hits}"))
        );
        assert!(
            metrics.lines().any(|line| {
                line == format!("ampweave_tokenization_prefix_tokens_total {reused}")
            })
        );
    }
    let _ = tx.send(worker::Command::Shutdown).await;
    runner.await??;
    serving.abort();
    Ok(())
}

#[tokio::test]
async fn generated_prefix_restores_only_committed_and_matching_history() -> Result<()> {
    #[derive(Clone, Copy, Default)]
    struct State {
        pos: usize,
        hash: u64,
    }
    impl State {
        fn add(&mut self, token: u32) {
            self.pos += 1;
            self.hash =
                self.hash.rotate_left(17).wrapping_mul(0x9e3779b185ebca87) ^ u64::from(token);
        }
        fn next(self) -> u32 {
            2 + ((self.hash >> 47) & 1) as u32
        }
    }

    #[derive(Default)]
    struct Recurrent {
        live: BTreeMap<RequestId, State>,
        saved: BTreeMap<SnapshotKey, State>,
    }
    impl Recurrent {
        fn save(&mut self, key: SnapshotKey) -> Result<()> {
            let state = self.live[&key.request];
            anyhow::ensure!(state.pos == key.tokens && state.pos.is_multiple_of(256));
            anyhow::ensure!(self.saved.len() < 3, "snapshot allocation overflow");
            self.saved.insert(key, state);
            Ok(())
        }
    }
    impl Forward for Recurrent {
        fn schedule(
            &mut self,
            live: &[RequestId],
            restore: &[(RequestId, SnapshotKey)],
            retained: &[SnapshotKey],
        ) -> Result<()> {
            self.live.retain(|id, _| live.contains(id));
            for &id in live {
                self.live.entry(id).or_default();
            }
            for &(id, key) in restore {
                self.live.insert(id, self.saved[&key]);
            }
            self.saved.retain(|key, _| retained.contains(key));
            Ok(())
        }

        fn decode_prefix_capture(&self) -> Option<fn(&mut Self, SnapshotKey) -> Result<()>> {
            Some(Self::save)
        }

        fn draft_depth(&self) -> usize {
            4
        }

        fn forward(&mut self, _: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
            anyhow::bail!("expected generation scoring")
        }

        fn score_with_draft(
            &mut self,
            batch: &Batch,
            greedy: bool,
            limits: &[usize],
        ) -> Result<Vec<(RequestId, GenerationRow)>> {
            anyhow::ensure!(greedy);
            let mut scores = Vec::new();
            for (i, work) in batch.items.iter().enumerate() {
                let state = self.live.get_mut(&work.id).unwrap();
                anyhow::ensure!(state.pos == work.start_pos);
                for &token in &work.tokens {
                    state.add(token);
                }
                if work.logits {
                    let proposed = limits.get(i).copied().unwrap_or(0);
                    let row = if proposed > 0 {
                        let accepted = if (state.pos + proposed).is_multiple_of(256) {
                            proposed
                        } else {
                            proposed - 1
                        };
                        let mut tokens = Vec::new();
                        for _ in 0..accepted {
                            let token = state.next();
                            tokens.push(token);
                            state.add(token);
                        }
                        tokens.push(state.next());
                        GenerationRow::Verified { tokens, proposed }
                    } else {
                        GenerationRow::Single(ScoreRow::Greedy(state.next()))
                    };
                    scores.push((work.id, row));
                }
                if let Some(key) = work.snapshot_key() {
                    self.save(key)?;
                }
            }
            Ok(scores)
        }
    }

    let mut replies = Vec::new();
    for enabled in [false, true] {
        let tokenizer = fixture_tokenizer()?;
        let mut scheduler = Scheduler::new_paged_recurrent(16384, 2, 8192, 8192)?;
        scheduler.set_generated_prefixes(enabled);
        let metrics = Arc::new(Metrics::default());
        let owner_metrics = metrics.clone();
        let (tx, rx) = mpsc::channel(32);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let base = format!("http://{}", listener.local_addr()?);
        let router = Http::new(
            tokenizer.clone(),
            tx.clone(),
            "fixture".into(),
            8192,
            "recurrent-mock",
            None,
            metrics.clone(),
        )
        .router();
        let server = tokio::spawn(async move { axum::serve(listener, router).await });
        let owner = tokio::task::spawn_blocking(move || {
            worker::run(
                Recurrent::default(),
                &tokenizer,
                &[5],
                scheduler,
                rx,
                owner_metrics,
            )
        });
        let verify = async {
            let client = reqwest::Client::builder()
                .no_proxy()
                .timeout(Duration::from_secs(3))
                .build()?;
            tokio::time::timeout(Duration::from_secs(3), async {
                loop {
                    if client.get(format!("{base}/readyz")).send().await?.status().is_success() {
                        return Ok::<_, reqwest::Error>(());
                    }
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
            })
            .await??;
            let send = |prompt: &str, max_tokens: u32, cache_salt: &str| {
                let req = client.post(format!("{base}/v1/completions")).json(&json!({
                    "model":"fixture","prompt":prompt,"max_tokens":max_tokens,
                    "temperature":0,"cache_salt":cache_salt,
                }));
                async move { req.send().await?.error_for_status()?.json::<Value>().await }
            };
            let input = "hello ".repeat(1031);
            let original = send(&input, 1034, "original").await?;
            anyhow::ensure!(original["usage"]["completion_tokens"] == 1034);
            let answer = original["choices"][0]["text"].as_str().unwrap();
            anyhow::ensure!(answer.split_whitespace().count() == 1034);
            let extended = format!("{input}{answer} hello");
            let retry = send(&input, 5, "original").await?;
            anyhow::ensure!(retry["usage"]["prompt_tokens_details"]["cached_tokens"] == 1024);
            let before = metrics.computed.load(Relaxed);
            let resumed = send(&extended, 13, "original").await?;
            let computed = metrics.computed.load(Relaxed) - before;
            let cached = if enabled { 2048 } else { 1024 };
            anyhow::ensure!(resumed["usage"]["prompt_tokens"] == 2066);
            anyhow::ensure!(resumed["usage"]["prompt_tokens_details"]["cached_tokens"] == cached);
            anyhow::ensure!(computed == 2066 - cached);
            let first = answer.find(' ').unwrap();
            let edited = format!("{input}hello{} hello", &answer[first..]);
            let fork = send(&edited, 13, "original").await?;
            anyhow::ensure!(fork["usage"]["prompt_tokens_details"]["cached_tokens"] == 1024);
            let isolated = send(&extended, 13, "isolated").await?;
            anyhow::ensure!(isolated["usage"]["prompt_tokens_details"]["cached_tokens"] == 0);
            anyhow::ensure!(resumed["choices"] == isolated["choices"]);
            let proposed = metrics.draft_proposed.load(Relaxed);
            let accepted = metrics.draft_accepted.load(Relaxed);
            anyhow::ensure!(proposed > accepted && accepted > 0);
            println!("generated_prefixes={enabled} cached={cached} computed={computed} proposed={proposed} accepted={accepted}");
            Ok::<_, anyhow::Error>((original["choices"].clone(), resumed["choices"].clone()))
        }
        .await;
        let _ = tx.send(worker::Command::Shutdown).await;
        owner.await??;
        server.abort();
        replies.push(verify?);
    }
    assert_eq!(replies[0], replies[1]);
    Ok(())
}

#[tokio::test]
async fn multiple_choices_share_prefill_stream_and_release_on_disconnect() -> Result<()> {
    struct SampleFixture {
        widths: Arc<AtomicUsize>,
        waiting: Arc<AtomicU64>,
        metrics: Arc<Metrics>,
    }

    impl Forward for SampleFixture {
        fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
            self.widths.fetch_max(
                batch.items.iter().filter(|work| !work.prefill).count(),
                Relaxed,
            );
            self.waiting
                .fetch_max(self.metrics.queued.load(Relaxed), Relaxed);
            std::thread::sleep(Duration::from_millis(1));
            Ok(batch
                .items
                .iter()
                .filter(|work| work.logits)
                .map(|work| (work.id, vec![-100., -100., 0., 0., -100., -100.]))
                .collect())
        }
    }

    let tokenizer = fixture_tokenizer()?;
    let scheduler = Scheduler::new(16, 256, 2, 256)?;
    let (tx, rx) = mpsc::channel(16);
    let metrics = Arc::new(Metrics::default());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let base = format!("http://{}", listener.local_addr()?);
    let router = Http::new(
        tokenizer.clone(),
        tx.clone(),
        "fixture".into(),
        256,
        "mock",
        None,
        metrics.clone(),
    )
    .router();
    let serving = tokio::spawn(async move { axum::serve(listener, router).await });
    let widths = Arc::new(AtomicUsize::new(0));
    let waiting = Arc::new(AtomicU64::new(0));
    let backend = SampleFixture {
        widths: widths.clone(),
        waiting: waiting.clone(),
        metrics: metrics.clone(),
    };
    let observed = metrics.clone();
    let runner = tokio::task::spawn_blocking(move || {
        worker::run(backend, &tokenizer, &[5], scheduler, rx, observed)
    });
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(4))
        .build()?;
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if client
                .get(format!("{base}/readyz"))
                .send()
                .await?
                .status()
                .is_success()
            {
                return Ok::<_, reqwest::Error>(());
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await??;

    let prompt = ["hello"; 129].join(" ");
    let endpoint = format!("{base}/v1/chat/completions");
    let mut request = json!({
        "model":"fixture", "messages":[{"role":"user","content":prompt}],
        "n":5,"seed":-17,"temperature":1,"max_tokens":12
    });
    let reply: Value = client
        .post(&endpoint)
        .json(&request)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert_eq!(reply["usage"]["prompt_tokens"], 129);
    assert_eq!(reply["usage"]["completion_tokens"], 60);
    assert_eq!(reply["usage"]["total_tokens"], 189);
    assert_eq!(reply["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    assert_eq!(
        metrics.computed.load(Relaxed),
        133,
        "one cold prefill and four uncached final tokens"
    );
    assert_eq!(metrics.requests.load(Relaxed), 5);
    assert_eq!(widths.load(Relaxed), 2);
    let choices = reply["choices"].as_array().unwrap();
    assert_eq!(choices.len(), 5);
    for (index, choice) in choices.iter().enumerate() {
        assert_eq!(choice["index"], index);
        assert_eq!(choice["finish_reason"], "length");
    }
    assert!(
        choices[1..]
            .iter()
            .any(|c| c["message"]["content"] != choices[0]["message"]["content"])
    );

    request["stream"] = json!(true);
    request["stream_options"] = json!({"include_usage":true});
    let sse = client
        .post(&endpoint)
        .json(&request)
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    let mut role_count = [0; 5];
    let mut finish_count = [0; 5];
    let mut content = [const { String::new() }; 5];
    let mut usage = None;
    let mut done = 0;
    let mut request_id = None;
    for data in sse.lines().filter_map(|line| line.strip_prefix("data: ")) {
        if data == "[DONE]" {
            done += 1;
            continue;
        }
        let event: Value = serde_json::from_str(data)?;
        let id = event["id"].as_str().unwrap();
        assert_eq!(request_id.get_or_insert(id.to_owned()).as_str(), id);
        if let Some(counts) = event.get("usage") {
            assert_eq!(finish_count, [1; 5]);
            assert!(usage.replace(counts.clone()).is_none());
        }
        for choice in event["choices"].as_array().unwrap() {
            let i = choice["index"].as_u64().unwrap() as usize;
            if choice["delta"]["role"] == "assistant" {
                role_count[i] += 1;
            }
            if let Some(text) = choice["delta"]["content"].as_str() {
                assert_eq!(role_count[i], 1);
                content[i].push_str(text);
            }
            if choice["finish_reason"] == "length" {
                finish_count[i] += 1;
            }
        }
    }
    assert_eq!((role_count, finish_count, done), ([1; 5], [1; 5], 1));
    assert_eq!(usage.unwrap()["completion_tokens"], 60);
    for (index, text) in content.iter().enumerate() {
        assert_eq!(
            text.as_str(),
            choices[index]["message"]["content"].as_str().unwrap()
        );
    }

    let raw: Value = client.post(format!("{base}/v1/completions"))
        .json(&json!({"model":"fixture","prompt":prompt,"n":3,"seed":-17,"temperature":1,"max_tokens":12}))
        .send().await?.error_for_status()?.json().await?;
    assert_eq!(raw["usage"]["completion_tokens"], 36);
    assert_eq!(raw["choices"].as_array().unwrap().len(), 3);
    for (index, text) in content.iter().take(3).enumerate() {
        assert_eq!(
            raw["choices"][index]["text"].as_str().unwrap(),
            text.as_str()
        );
    }

    // The scheduler has two slots, but two 120-token reservations would not fit
    // beside the shared prompt. Keep the other choices out of the admission queue.
    waiting.store(0, Relaxed);
    let tight: Value = client
        .post(format!("{base}/v1/completions"))
        .json(&json!({"model":"fixture","prompt":prompt,"n":3,"max_tokens":120}))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert_eq!(tight["usage"]["completion_tokens"], 360);
    assert_eq!(waiting.load(Relaxed), 0);

    request["n"] = json!(0);
    assert_eq!(
        client.post(&endpoint).json(&request).send().await?.status(),
        400
    );
    request["n"] = json!(9);
    request["max_tokens"] = json!(40);
    let before = metrics.generated.load(Relaxed);
    let mut output = client
        .post(&endpoint)
        .json(&request)
        .send()
        .await?
        .error_for_status()?
        .bytes_stream();
    let mut pending = Vec::new();
    loop {
        pending.extend(
            output
                .next()
                .await
                .expect("stream closed before second choice")?,
        );
        if pending
            .windows(b"\"index\":1".len())
            .any(|window| window == b"\"index\":1")
        {
            break;
        }
    }
    drop(output);
    tokio::time::timeout(Duration::from_secs(2), async {
        while metrics.active.load(Relaxed) != 0 || metrics.queued.load(Relaxed) != 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await?;
    assert!(metrics.generated.load(Relaxed) - before < 9 * 40);

    let _ = tx.send(worker::Command::Shutdown).await;
    runner.await??;
    serving.abort();
    Ok(())
}

#[tokio::test]
async fn a_pending_completion_survives_a_long_admission_wait() -> Result<()> {
    struct Busy {
        resume: Option<std::sync::mpsc::Receiver<()>>,
        model: Fake,
    }

    impl Forward for Busy {
        fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
            if let Some(resume) = self.resume.take() {
                resume.recv_timeout(Duration::from_secs(5))?;
            }
            self.model.forward(batch)
        }
    }

    let tokenizer = fixture_tokenizer()?;
    let scheduler = Scheduler::new(16, 64, 1, 64)?;
    let (tx, rx) = mpsc::channel(4);
    let (resume, held) = std::sync::mpsc::channel();
    let metrics = Arc::new(Metrics::default());
    let router = Http::new(
        tokenizer.clone(),
        tx.clone(),
        "fixture".into(),
        64,
        "mock",
        None,
        metrics.clone(),
    )
    .router();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let base = format!("http://{}", listener.local_addr()?);
    let endpoint = format!("{base}/v1/completions");
    let server = tokio::spawn(async move { axum::serve(listener, router).await });
    let observed = metrics.clone();
    let runner = tokio::task::spawn_blocking(move || {
        let backend = Busy {
            resume: Some(held),
            model: Fake::default(),
        };
        worker::run(backend, &tokenizer, &[5], scheduler, rx, observed)
    });
    let client = reqwest::Client::builder().no_proxy().build()?;
    tokio::time::timeout(Duration::from_secs(2), async {
        while client.get(format!("{base}/readyz")).send().await?.status() != 200 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        Ok::<_, reqwest::Error>(())
    })
    .await??;

    let call = || {
        let request = client
            .post(&endpoint)
            .json(&json!({"model":"fixture","prompt":"hello","max_tokens":4}));
        tokio::spawn(async move {
            request
                .send()
                .await?
                .error_for_status()?
                .json::<Value>()
                .await
        })
    };
    let first = call();
    let waiting = call();
    tokio::time::timeout(Duration::from_secs(2), async {
        while metrics.requests.load(Relaxed) != 2 {
            tokio::task::yield_now().await;
        }
    })
    .await?;
    tokio::time::pause();
    tokio::time::advance(Duration::from_secs(60)).await;
    tokio::time::advance(Duration::from_secs(1)).await;
    tokio::time::resume();
    resume.send(())?;

    for response in [first, waiting] {
        let reply = tokio::time::timeout(Duration::from_secs(2), response).await???;
        assert_eq!(reply["choices"][0]["text"], "answer end");
        assert_eq!(reply["choices"][0]["finish_reason"], "stop");
    }
    tx.send(worker::Command::Shutdown).await?;
    runner.await??;
    server.abort();
    Ok(())
}

#[tokio::test]
async fn generation_without_a_client_budget_can_pass_the_old_default_limit() -> Result<()> {
    let tokenizer = fixture_tokenizer()?;
    let scheduler = Scheduler::new(16, 512, 1, 512)?;
    let (tx, rx) = mpsc::channel(4);
    let metrics = Arc::new(Metrics::default());
    let observed = metrics.clone();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let base = format!("http://{}", listener.local_addr()?);
    let router = Http::new(
        tokenizer.clone(),
        tx.clone(),
        "fixture".into(),
        512,
        "mock",
        None,
        metrics,
    )
    .router();
    let server = tokio::spawn(async move { axum::serve(listener, router).await });
    let model = Fake {
        eos_at: Some(301),
        ..Default::default()
    };
    let owner =
        std::thread::spawn(move || worker::run(model, &tokenizer, &[5], scheduler, rx, observed));
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(3))
        .build()?;
    tokio::time::timeout(Duration::from_secs(3), async {
        while client.get(format!("{base}/readyz")).send().await?.status() != 200 {
            tokio::task::yield_now().await;
        }
        Ok::<_, reqwest::Error>(())
    })
    .await??;

    for (route, mut body) in [
        (
            "chat/completions",
            json!({"model":"fixture", "messages":[{"role":"user","content":"hello"}]}),
        ),
        ("completions", json!({"model":"fixture", "prompt":"hello"})),
    ] {
        let request = |input: &Value| client.post(format!("{base}/v1/{route}")).json(input).send();
        let full: Value = request(&body).await?.error_for_status()?.json().await?;
        assert_eq!(full["usage"]["completion_tokens"], 301);
        assert_eq!(full["choices"][0]["finish_reason"], "stop");
        body["max_output_tokens"] = json!(270);
        let capped: Value = request(&body).await?.error_for_status()?.json().await?;
        assert_eq!(capped["usage"]["completion_tokens"], 270);
        assert_eq!(capped["choices"][0]["finish_reason"], "length");
    }

    let limited: Value = client
        .post(format!("{base}/v1/completions"))
        .json(&json!({"model":"fixture", "prompt":"hello ".repeat(500), "max_output_tokens":32}))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert_eq!(limited["usage"]["prompt_tokens"], 500);
    assert_eq!(limited["usage"]["completion_tokens"], 12);
    assert_eq!(limited["choices"][0]["finish_reason"], "length");
    let metrics = client
        .get(format!("{base}/metrics"))
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    for sample in [
        r#"ampweave_length_stops_total{cause="client_budget"} 2"#,
        r#"ampweave_length_stops_total{cause="context_window"} 1"#,
        r#"ampweave_length_stops_total{cause="kv_pool"} 0"#,
    ] {
        assert!(
            metrics.lines().any(|line| line == sample),
            "missing {sample}"
        );
    }

    tx.send(worker::Command::Shutdown).await?;
    owner.join().expect("fake GPU owner panicked")?;
    server.abort();
    Ok(())
}
