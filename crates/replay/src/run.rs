use crate::{
    fixtures::{Class, Expect, Fixture, Manifest, Prompt, Suite},
    receipt::{ArmLock, create_json},
};
use ampweave_core::{chat::ChatTokenizer, sha256, sha256_file};
use anyhow::{Context, Result, bail, ensure};
use eventsource_stream::Eventsource;
use futures_util::StreamExt;
use reqwest::{Client, Url};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::time::{Instant, sleep_until, timeout_at};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Route {
    Chat,
    Rendered,
}

#[derive(Clone)]
pub struct ClientConfig {
    pub endpoint: Url,
    pub model: String,
    pub token: Option<String>,
    pub route: Route,
    pub chat_template_kwargs: bool,
    pub native_tool_check: bool,
    pub deadline: Duration,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunReceipt {
    pub schema: u32,
    pub started_unix_ms: u64,
    pub manifest_sha256: String,
    pub header: crate::fixtures::Header,
    pub replay_artifact_sha256: String,
    pub lock: Option<ArmLock>,
    pub engine_label: String,
    pub model: String,
    pub endpoint: String,
    pub route: Route,
    pub chat_template_kwargs: bool,
    #[serde(default)]
    pub native_tool_check: bool,
    pub deadline_ms: u64,
    pub arrivals: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Observation {
    pub id: String,
    pub class: Class,
    pub scheduled_ms: u64,
    pub dispatched_ms: f64,
    pub finished_ms: f64,
    pub first_visible_ms: Option<f64>,
    pub last_visible_ms: Option<f64>,
    pub visible_gaps_ms: Vec<f64>,
    pub visible_events: usize,
    pub status: Option<u16>,
    pub finish_reason: Option<String>,
    pub prompt_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub server_queue_ms: Option<f64>,
    pub server_first_prefill_wait_ms: Option<f64>,
    pub server_prefill_wait_ms: Option<f64>,
    pub server_prefill_ms: Option<f64>,
    pub server_decode_ms: Option<f64>,
    pub correct: bool,
    pub error: Option<String>,
    pub output_sha256: Option<String>,
}

impl Observation {
    fn new(id: &str, class: Class, scheduled_ms: u64) -> Self {
        Self {
            id: id.into(),
            class,
            scheduled_ms,
            dispatched_ms: 0.,
            finished_ms: 0.,
            first_visible_ms: None,
            last_visible_ms: None,
            visible_gaps_ms: vec![],
            visible_events: 0,
            status: None,
            finish_reason: None,
            prompt_tokens: None,
            output_tokens: None,
            cached_tokens: None,
            server_queue_ms: None,
            server_first_prefill_wait_ms: None,
            server_prefill_wait_ms: None,
            server_prefill_ms: None,
            server_decode_ms: None,
            correct: false,
            error: None,
            output_sha256: None,
        }
    }
    pub fn success(&self) -> bool {
        self.error.is_none() && self.correct && self.status == Some(200)
    }
    pub fn ttft_ms(&self) -> Option<f64> {
        self.first_visible_ms
            .map(|t| (t - self.scheduled_ms as f64).max(0.))
    }
    pub fn tpot_ms(&self) -> Option<f64> {
        let intervals = self.output_tokens?.checked_sub(1)?;
        let dt = self.last_visible_ms? - self.first_visible_ms?;
        (intervals > 0 && self.visible_events > 1).then_some(dt / intervals as f64)
    }
}

#[derive(Default)]
struct FunctionDelta {
    name: String,
    args: String,
}

fn ms(elapsed: Duration) -> f64 {
    elapsed.as_secs_f64() * 1_000.
}

fn request_body(
    config: &ClientConfig,
    prompt: &Prompt,
    rendered: String,
    cap: u32,
    seed: u64,
) -> Value {
    let mut body = json!({
        "model":config.model, "temperature":0, "seed":seed, "max_tokens":cap,
        "stream":true, "stream_options":{"include_usage":true}
    });
    match config.route {
        Route::Rendered => body["prompt"] = json!(rendered),
        Route::Chat => {
            body["messages"] = json!(prompt.messages);
            if !prompt.tools.is_empty() {
                body["tools"] = json!(prompt.tools);
                body["tool_choice"] = json!("auto");
            }
            if config.chat_template_kwargs {
                body["chat_template_kwargs"] = json!({"enable_thinking":false});
            }
        }
    }
    body
}

async fn stream(
    client: &Client,
    config: &ClientConfig,
    body: &Value,
    origin: Instant,
    obs: &mut Observation,
    expect: &Expect,
    counts: (usize, u32),
) -> Result<()> {
    let path = match config.route {
        Route::Chat => "v1/chat/completions",
        Route::Rendered => "v1/completions",
    };
    let mut call = client.post(config.endpoint.join(path)?).json(&body);
    if let Some(token) = &config.token {
        call = call.bearer_auth(token);
    }
    let response = call
        .send()
        .await
        .map_err(|_| anyhow::anyhow!("HTTP connect or send failed"))?;
    obs.status = Some(response.status().as_u16());
    ensure!(
        obs.status == Some(200),
        "HTTP {}",
        response.status().as_u16()
    );
    ensure!(
        response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .is_some_and(|v| v.starts_with("text/event-stream")),
        "expected SSE response"
    );
    let mut chunks = response.bytes_stream().eventsource();
    let mut content = String::new();
    let mut tools = BTreeMap::<u64, FunctionDelta>::new();
    let mut done = false;
    while let Some(event) = chunks.next().await {
        let event = event.map_err(|_| anyhow::anyhow!("invalid SSE or disconnected stream"))?;
        ensure!(event.event != "error", "server reported an SSE error");
        if event.data.trim() == "[DONE]" {
            done = true;
            break;
        }
        ensure!(event.data.len() <= 1024 * 1024, "SSE event exceeds 1 MiB");
        let payload: Value = serde_json::from_str(&event.data).context("invalid SSE JSON")?;
        ensure!(
            payload.get("error").is_none_or(Value::is_null),
            "server reported a generation error"
        );
        if let Some(usage) = payload.get("usage").filter(|v| !v.is_null()) {
            obs.prompt_tokens = usage["prompt_tokens"].as_u64().or(obs.prompt_tokens);
            obs.output_tokens = usage["completion_tokens"].as_u64().or(obs.output_tokens);
            obs.cached_tokens = usage["prompt_tokens_details"]["cached_tokens"]
                .as_u64()
                .or_else(|| usage["cached_tokens"].as_u64())
                .or(obs.cached_tokens);
        }
        if let Some(timing) = payload.get("timings") {
            let delay = |key: &str| {
                timing[key]
                    .as_f64()
                    .filter(|ms| ms.is_finite() && *ms >= 0.)
            };
            obs.server_queue_ms = delay("queue_ms").or(obs.server_queue_ms);
            obs.server_first_prefill_wait_ms =
                delay("first_prefill_wait_ms").or(obs.server_first_prefill_wait_ms);
            obs.server_prefill_wait_ms = delay("prefill_wait_ms").or(obs.server_prefill_wait_ms);
            obs.server_prefill_ms = timing["prefill_ms"].as_f64().or(obs.server_prefill_ms);
            obs.server_decode_ms = timing["decode_ms"].as_f64().or(obs.server_decode_ms);
        }
        let mut visible = false;
        for choice in payload
            .get("choices")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            ensure!(
                choice["index"].as_u64().unwrap_or(0) == 0,
                "received multiple choices"
            );
            if let Some(reason) = choice["finish_reason"].as_str() {
                obs.finish_reason = Some(reason.to_owned());
            }
            let delta = &choice["delta"];
            if let Some(text) = delta["content"]
                .as_str()
                .or_else(|| choice["text"].as_str())
            {
                visible |= !text.is_empty();
                content.push_str(text);
            }
            for item in delta["tool_calls"].as_array().into_iter().flatten() {
                let index = item["index"].as_u64().context("missing tool index")?;
                ensure!(index < 32, "too many streamed tool calls");
                let function = &item["function"];
                let partial = tools.entry(index).or_default();
                if let Some(name) = function["name"].as_str() {
                    visible |= !name.is_empty();
                    partial.name.push_str(name);
                }
                if let Some(args) = function["arguments"].as_str() {
                    visible |= !args.is_empty();
                    partial.args.push_str(args);
                }
                ensure!(
                    partial.name.len() + partial.args.len() <= 1024 * 1024,
                    "tool reply too large"
                );
            }
        }
        ensure!(content.len() <= 1024 * 1024, "content reply too large");
        if visible {
            let at = ms(origin.elapsed());
            if let Some(last) = obs.last_visible_ms {
                obs.visible_gaps_ms.push(at - last);
            } else {
                obs.first_visible_ms = Some(at);
            }
            obs.last_visible_ms = Some(at);
            obs.visible_events += 1;
            ensure!(obs.visible_events <= 16_384, "too many SSE events");
        }
    }
    ensure!(
        done && obs.finish_reason.is_some(),
        "stream ended without finish and DONE"
    );
    ensure!(
        matches!(
            obs.finish_reason.as_deref(),
            Some("stop" | "length" | "tool_calls")
        ),
        "unrecognized finish reason"
    );
    ensure!(
        if config.native_tool_check {
            obs.prompt_tokens.is_some_and(|n| n > 0)
        } else {
            obs.prompt_tokens == Some(counts.0 as u64)
        },
        "server prompt count differs from rendered manifest"
    );
    ensure!(
        obs.output_tokens
            .is_some_and(|n| n > 0 && n <= u64::from(counts.1)),
        "invalid or missing completion usage"
    );
    ensure!(
        obs.cached_tokens
            .is_none_or(|n| obs.prompt_tokens.is_some_and(|p| n <= p)),
        "invalid cached token usage"
    );
    obs.correct = match expect {
        Expect::NonEmpty => !content.trim().is_empty() && tools.is_empty(),
        Expect::Exact { text } => content.trim() == text && tools.is_empty(),
        Expect::Tool { name, arguments } => {
            obs.finish_reason.as_deref() == Some("tool_calls")
                && tools.len() == 1
                && tools.get(&0).is_some_and(|tool| {
                    name == &tool.name
                        && serde_json::from_str::<Value>(&tool.args).ok().as_ref()
                            == Some(arguments)
                })
        }
    };
    obs.output_sha256 = Some(sha256(&serde_json::to_vec(&(
        content,
        tools
            .values()
            .map(|tool| (&tool.name, &tool.args))
            .collect::<Vec<_>>(),
    ))?));
    ensure!(
        obs.correct && obs.first_visible_ms.is_some(),
        "output failed fixture correctness"
    );
    Ok(())
}

struct Prepared {
    fixture: Fixture,
    body: Value,
}

async fn dispatch(
    client: Client,
    config: Arc<ClientConfig>,
    request: Prepared,
    origin: Instant,
) -> Observation {
    let fixture = request.fixture;
    let arrival = origin + Duration::from_millis(fixture.arrival_ms);
    sleep_until(arrival).await;
    let mut obs = Observation::new(&fixture.id, fixture.class, fixture.arrival_ms);
    obs.dispatched_ms = ms(origin.elapsed());
    let result = timeout_at(
        arrival + config.deadline,
        stream(
            &client,
            &config,
            &request.body,
            origin,
            &mut obs,
            &fixture.expect,
            (fixture.prompt.tokens, fixture.output_cap),
        ),
    )
    .await;
    obs.finished_ms = ms(origin.elapsed());
    obs.error = match result {
        Ok(Ok(())) => None,
        Ok(Err(err)) => Some(err.to_string()),
        Err(_) => Some("request deadline".into()),
    };
    obs
}

pub async fn replay(
    manifest_path: &Path,
    model_dir: &Path,
    lock: Option<ArmLock>,
    config: ClientConfig,
    output: &Path,
) -> Result<()> {
    let manifest = Manifest::read(manifest_path)?;
    ensure!(
        matches!(config.endpoint.scheme(), "http" | "https")
            && config.endpoint.username().is_empty()
            && config.endpoint.password().is_none()
            && config.endpoint.path() == "/"
            && config.endpoint.query().is_none()
            && config.endpoint.fragment().is_none(),
        "use a server base URL with no path or credentials"
    );
    ensure!(
        config.route != Route::Rendered || manifest.header.suite != Suite::Tool,
        "native tools require chat"
    );
    ensure!(
        !config.native_tool_check || (manifest.header.suite == Suite::Tool && lock.is_none()),
        "engine-native tool templates are only allowed for an unscored tool check"
    );
    let chat = ChatTokenizer::load(model_dir)?;
    manifest.verify_prompts(&chat)?;
    if let Some(arm) = &lock {
        arm.validate()?;
        ensure!(manifest.fixtures.iter().all(|f| f.prompt.tokens + f.output_cap as usize <= arm.allocation.context as usize),
            "manifest exceeds locked context");
    }
    let client = Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(config.deadline.min(Duration::from_secs(10)))
        .build()?;
    let requests = manifest
        .fixtures
        .into_iter()
        .map(|fixture| {
            let rendered = chat.render(&fixture.prompt.messages, &fixture.prompt.tools)?;
            let body = request_body(
                &config,
                &fixture.prompt,
                rendered,
                fixture.output_cap,
                fixture.seed,
            );
            Ok(Prepared { fixture, body })
        })
        .collect::<Result<Vec<_>>>()?;
    let receipt = RunReceipt {
        schema: 1,
        manifest_sha256: sha256_file(manifest_path)?,
        replay_artifact_sha256: sha256_file(&std::env::current_exe()?)?,
        started_unix_ms: SystemTime::now()
            .duration_since(UNIX_EPOCH)?
            .as_millis()
            .try_into()?,
        header: manifest.header.clone(),
        engine_label: lock.as_ref().map_or("smoke", |arm| &arm.engine).into(),
        lock,
        endpoint: config.endpoint.to_string(),
        model: config.model.clone(),
        route: config.route,
        chat_template_kwargs: config.chat_template_kwargs,
        native_tool_check: config.native_tool_check,
        deadline_ms: config.deadline.as_millis().try_into()?,
        arrivals: requests.len(),
    };
    fs::create_dir(output).with_context(|| format!("create {}", output.display()))?;
    create_json(&output.join("lock.json"), &receipt)?;
    let mut observations = BufWriter::new(File::create_new(output.join("requests.jsonl"))?);
    let config = Arc::new(config);
    for (index, primer) in manifest.header.primers.into_iter().enumerate() {
        let rendered = chat.render(&primer.prompt.messages, &primer.prompt.tools)?;
        let body = request_body(
            &config,
            &primer.prompt,
            rendered,
            primer.output_cap,
            primer.seed,
        );
        let mut obs = Observation::new(&primer.id, Class::Warm, 0);
        let origin = Instant::now();
        let result = timeout_at(
            origin + config.deadline,
            stream(
                &client,
                &config,
                &body,
                origin,
                &mut obs,
                &Expect::NonEmpty,
                (primer.prompt.tokens, primer.output_cap),
            ),
        )
        .await;
        obs.finished_ms = ms(origin.elapsed());
        if let Err(err) = result.unwrap_or_else(|_| Err(anyhow::anyhow!("primer deadline"))) {
            obs.error = Some(err.to_string());
            create_json(&output.join(format!("primer-{index}.json")), &obs)?;
            bail!("primer {} failed: {err}", primer.id);
        }
        create_json(&output.join(format!("primer-{index}.json")), &obs)?;
    }
    let origin = Instant::now() + Duration::from_millis(50);
    let mut pending = tokio::task::JoinSet::new();
    for request in requests {
        pending.spawn(dispatch(client.clone(), config.clone(), request, origin));
    }
    while let Some(obs) = pending.join_next().await {
        serde_json::to_writer(&mut observations, &obs?)?;
        writeln!(observations)?;
        observations.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        Json, Router,
        body::Body,
        http::StatusCode,
        response::{IntoResponse, Response},
        routing::post,
    };

    async fn fake(Json(body): Json<Value>) -> Response {
        let case = body["model"].as_str().unwrap();
        if case == "busy" {
            return StatusCode::TOO_MANY_REQUESTS.into_response();
        }
        if case == "timeout" {
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        let role = r#"data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}"#;
        let name = r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"fixture","function":{"name":"lookup"}}]}}]}"#;
        let arg_a = r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"key\":"}}]}}]}"#;
        let arg_b = r#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"A\"}"}}]}}]}"#;
        let content = r#"data: {"choices":[{"index":0,"delta":{"content":"Harbor"}}]}"#;
        let error = r#"data: {"error":{"message":"failed"}}"#;
        let finish = if case == "tool" {
            r#"data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#
        } else {
            r#"data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#
        };
        let usage = if case == "bad_usage" {
            r#"data: {"choices":[],"usage":{"prompt_tokens":127,"completion_tokens":2}}"#
        } else if case == "text" {
            r#"data: {"choices":[],"usage":{"prompt_tokens":128,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":64}},"timings":{"queue_ms":12.5,"first_prefill_wait_ms":8.25,"prefill_wait_ms":25.5}}"#
        } else {
            r#"data: {"choices":[],"usage":{"prompt_tokens":128,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":64}}}"#
        };
        let mut frames = vec![role];
        match case {
            "tool" => frames.extend([name, arg_a, arg_b]),
            "error" => frames.push(error),
            _ => frames.push(content),
        };
        if case != "truncated" {
            frames.extend([finish, usage, "data: [DONE]"]);
        }
        // Split the logical event across HTTP chunks and put a keepalive before it.
        let stream = futures_util::stream::iter(frames.into_iter().flat_map(|line| {
            [
                Ok::<_, std::convert::Infallible>(format!(": keepalive\r\n\r\n{}", &line[..6])),
                Ok(format!("{}\r\n\r\n", &line[6..])),
            ]
        }));
        (
            [("content-type", "text/event-stream")],
            Body::from_stream(stream),
        )
            .into_response()
    }

    #[tokio::test]
    async fn records_fragmented_sse_usage_tools_rejections_and_deadlines() -> Result<()> {
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let endpoint = Url::parse(&format!("http://{}/", socket.local_addr()?))?;
        let server = tokio::spawn(async move {
            axum::serve(
                socket,
                Router::new().route("/v1/chat/completions", post(fake)),
            )
            .await
        });
        let fixture = |id: &str, expect: Expect| Fixture {
            id: id.into(),
            class: Class::Decode,
            arrival_ms: 0,
            prompt: Prompt {
                messages: vec![],
                tools: vec![],
                tokens: 128,
                ids_sha256: String::new(),
            },
            seed: 1,
            output_cap: 8,
            expect,
            primer: None,
        };
        let client = Client::builder().no_proxy().build()?;
        for (case, expect, expected_error) in [
            (
                "text",
                Expect::Exact {
                    text: "Harbor".into(),
                },
                None,
            ),
            (
                "tool",
                Expect::Tool {
                    name: "lookup".into(),
                    arguments: json!({"key":"A"}),
                },
                None,
            ),
            ("busy", Expect::NonEmpty, Some("HTTP 429")),
            (
                "error",
                Expect::NonEmpty,
                Some("server reported a generation error"),
            ),
            (
                "bad_usage",
                Expect::NonEmpty,
                Some("server prompt count differs from rendered manifest"),
            ),
            (
                "truncated",
                Expect::NonEmpty,
                Some("stream ended without finish and DONE"),
            ),
            ("timeout", Expect::NonEmpty, Some("request deadline")),
        ] {
            let config = Arc::new(ClientConfig {
                endpoint: endpoint.clone(),
                model: case.into(),
                token: None,
                route: Route::Chat,
                chat_template_kwargs: false,
                native_tool_check: false,
                deadline: Duration::from_millis(if case == "timeout" { 35 } else { 1000 }),
            });
            let req = Prepared {
                fixture: fixture(case, expect),
                body: json!({"model":case}),
            };
            let result = dispatch(client.clone(), config, req, Instant::now()).await;
            assert_eq!(result.error.as_deref(), expected_error, "{case}");
            if expected_error.is_none() {
                assert!(
                    result.success()
                        && result.prompt_tokens == Some(128)
                        && result.output_tokens == Some(2)
                        && result.cached_tokens == Some(64)
                        && result.first_visible_ms.is_some()
                        && result.output_sha256.is_some()
                );
                assert_eq!(result.visible_events, if case == "tool" { 3 } else { 1 });
                assert_eq!(result.server_queue_ms, (case == "text").then_some(12.5));
                assert_eq!(
                    result.server_first_prefill_wait_ms,
                    (case == "text").then_some(8.25)
                );
                assert_eq!(
                    result.server_prefill_wait_ms,
                    (case == "text").then_some(25.5)
                );
            }
        }
        let config = Arc::new(ClientConfig {
            endpoint,
            model: "tool".into(),
            token: None,
            route: Route::Chat,
            chat_template_kwargs: false,
            native_tool_check: true,
            deadline: Duration::from_secs(1),
        });
        let mut example = fixture(
            "tool-with-native-template",
            Expect::Tool {
                name: "lookup".into(),
                arguments: json!({"key":"A"}),
            },
        );
        example.prompt.tokens = 120;
        let result = dispatch(
            client,
            config,
            Prepared {
                fixture: example,
                body: json!({"model":"tool"}),
            },
            Instant::now(),
        )
        .await;
        assert!(result.success() && result.prompt_tokens == Some(128));
        server.abort();
        Ok(())
    }
}
