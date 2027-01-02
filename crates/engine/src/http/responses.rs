use super::{ChoiceEvent, ChoiceFeed, Done, Frame, Meta, Metrics, error};
use ampweave_core::chat::{text_part, valid_name};
use anyhow::{Context, Result, bail, ensure};
use axum::{
    Json,
    http::StatusCode,
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, VecDeque},
    convert::Infallible,
    sync::{Arc, atomic::Ordering::Relaxed},
    time::Instant,
};

pub(super) struct Format {
    parameters: Value,
    tools: BTreeMap<String, WireTool>,
}

#[derive(Clone)]
struct WireTool {
    name: String,
    namespace: Option<String>,
    custom: bool,
}

pub(super) fn normalize(body: Value) -> Result<(Value, Format)> {
    let Value::Object(mut chat) = body else {
        bail!("expected a Responses request object");
    };
    for key in ["previous_response_id", "conversation", "prompt"] {
        ensure!(
            chat.get(key).is_none_or(Value::is_null),
            "{key} is unsupported: replay the full conversation in input"
        );
    }
    for key in ["store", "background"] {
        ensure!(
            chat.get(key).is_none_or(|v| v.is_null() || v == false),
            "{key} must be false for stateless Responses"
        );
    }
    ensure!(
        chat.get("truncation")
            .is_none_or(|v| v.is_null() || v == "disabled"),
        "automatic truncation is not supported"
    );
    let response_format = match chat.get("text").and_then(|v| v.get("format")) {
        None | Some(Value::Null) => None,
        Some(format) => match format.get("type").and_then(Value::as_str) {
            Some("text") => None,
            Some("json_object") => Some(json!({"type":"json_object"})),
            Some("json_schema") => {
                let schema = format
                    .get("schema")
                    .filter(|v| v.is_object())
                    .context("text.format.schema is required for json_schema")?;
                Some(json!({
                    "type":"json_schema",
                    "json_schema": {
                        "name": format.get("name").cloned().unwrap_or_else(|| json!("response")),
                        "strict": format.get("strict").cloned().unwrap_or_else(|| json!(true)),
                        "schema": schema,
                    }
                }))
            }
            Some(other) => bail!("unsupported text.format.type: {other}"),
            None => bail!("text.format.type is required"),
        },
    };
    if let Some(response_format) = response_format {
        chat.insert("response_format".into(), response_format);
    }
    let mut budget = None;
    for key in ["max_output_tokens", "max_completion_tokens", "max_tokens"] {
        let value = chat.remove(key);
        if budget.is_none() {
            budget = value.filter(|v| !v.is_null());
        }
    }
    if let Some(value) = &budget {
        ensure!(
            value
                .as_u64()
                .is_some_and(|n| n > 0 && u32::try_from(n).is_ok()),
            "max_output_tokens must be a positive integer"
        );
        chat.insert("max_output_tokens".into(), value.clone());
    }
    if let Some(key) = chat.remove("prompt_cache_key").filter(Value::is_string) {
        chat.entry("cache_salt").or_insert(key);
    }
    if let Some(reasoning) = chat.remove("reasoning")
        && let Some(effort) = reasoning.get("effort").and_then(Value::as_str)
        && matches!(
            effort,
            "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max"
        )
    {
        chat.insert("reasoning_effort".into(), json!(effort));
    }

    let mut messages = Vec::new();
    if let Some(instructions) = chat.remove("instructions").filter(|v| !v.is_null()) {
        ensure!(instructions.is_string(), "instructions must be a string");
        if instructions != "" {
            messages.push(json!({"role":"system", "content":instructions}));
        }
    }
    match chat.remove("input") {
        Some(Value::String(text)) => messages.push(json!({"role":"user", "content":text})),
        Some(Value::Array(items)) if !items.is_empty() => {
            for mut item in items {
                input_item(&mut messages, &mut item)?;
            }
        }
        _ => bail!("input must be text or a nonempty array of input items"),
    }

    let mut tools = match chat.remove("tools") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(tools)) => tools,
        _ => bail!("tools must be an array"),
    };
    // Clients can advertise hosted or future tools alongside local functions.
    // An explicit choice of an unsupported tool is validated separately.
    tools.retain_mut(|tool| {
        if tool["type"] == "namespace" {
            return tool
                .get_mut("tools")
                .and_then(Value::as_array_mut)
                .is_some_and(|nested| {
                    nested.retain_mut(supported_tool);
                    !nested.is_empty()
                });
        }
        supported_tool(tool)
    });
    let mut declarations = Vec::new();
    for tool in &tools {
        if tool["type"] == "namespace" {
            let name = required_string(tool, "name")?;
            ensure!(valid_name(name), "invalid tool namespace");
            let nested = tool["tools"]
                .as_array()
                .context("namespace tools must be an array")?;
            declarations.extend(nested.iter().map(|tool| (Some(name), tool)));
        } else {
            declarations.push((None, tool));
        }
    }
    let mut wire_tools = BTreeMap::new();
    let mut functions = Vec::with_capacity(tools.len());
    for (namespace, tool) in declarations {
        let custom = match tool["type"].as_str() {
            Some("function") => false,
            Some("custom") => true,
            _ => bail!("hosted and unknown tools are unsupported"),
        };
        let name = required_string(tool, "name")?;
        let backend = qualified_name(name, namespace)?;
        let previous = wire_tools.insert(
            backend.clone(),
            WireTool {
                name: name.into(),
                namespace: namespace.map(str::to_owned),
                custom,
            },
        );
        ensure!(previous.is_none(), "duplicate tool name");
        let mut function = json!({"name":backend});
        if custom {
            function["description"] = json!(format!(
                "{} Supply the tool's entire text input in the input argument.",
                tool["description"].as_str().unwrap_or_default()
            ));
            function["parameters"] = json!({
                "type":"object",
                "properties":{"input":{"type":"string"}},
                "required":["input"],
                "additionalProperties":false
            });
        } else {
            for field in ["description", "parameters"] {
                if let Some(value) = tool.get(field).filter(|v| !v.is_null()) {
                    function[field] = value.clone();
                }
            }
        }
        functions.push(json!({"type":"function","function":function}));
    }
    let choice = chat
        .remove("tool_choice")
        .filter(|v| !v.is_null())
        .unwrap_or(json!("auto"));
    let normalized_choice = match choice.as_str() {
        Some("none" | "auto") => choice.clone(),
        Some("required") if !functions.is_empty() => choice.clone(),
        None if matches!(choice["type"].as_str(), Some("function" | "custom")) => {
            let name = qualified_name(required_string(&choice, "name")?, namespace(&choice)?)?;
            ensure!(
                wire_tools
                    .get(&name)
                    .is_some_and(|tool| tool.custom == (choice["type"] == "custom")),
                "tool_choice must refer to a declared tool of the same type"
            );
            json!({"type":"function", "function":{"name":name}})
        }
        _ => bail!("unsupported tool_choice or no tool offered"),
    };
    let metadata = chat
        .remove("metadata")
        .filter(Value::is_object)
        .unwrap_or(json!({}));
    let format = Format {
        parameters: json!({
            "metadata":metadata,
            "store":false,
            "background":false,
            "parallel_tool_calls":chat.get("parallel_tool_calls").and_then(Value::as_bool).unwrap_or(true),
            "max_output_tokens":budget,
            "tool_choice":choice,
            "tools":tools,
        }),
        tools: wire_tools,
    };
    chat.retain(|key, _| {
        matches!(
            key.as_str(),
            "model"
                | "stream"
                | "max_output_tokens"
                | "temperature"
                | "top_p"
                | "top_k"
                | "seed"
                | "stop"
                | "parallel_tool_calls"
                | "speculative_decoding"
                | "cache_salt"
                | "reasoning_effort"
                | "enable_thinking"
                | "thinking"
                | "template_vars"
                | "chat_template_kwargs"
                | "dfly2"
                | "response_format"
        )
    });
    chat.insert("messages".into(), Value::Array(messages));
    chat.insert("tools".into(), json!(functions));
    chat.insert("tool_choice".into(), normalized_choice);
    Ok((Value::Object(chat), format))
}

fn supported_tool(tool: &mut Value) -> bool {
    match tool["type"].as_str() {
        Some("function") => {
            tool.as_object_mut().unwrap().remove("strict");
            true
        }
        Some("custom") => true,
        _ => false,
    }
}

fn required_string<'a>(item: &'a Value, key: &str) -> Result<&'a str> {
    item[key]
        .as_str()
        .with_context(|| format!("{key} must be a string"))
}

fn namespace(item: &Value) -> Result<Option<&str>> {
    match item.get("namespace") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(name)) => Ok(Some(name)),
        _ => bail!("namespace must be a string"),
    }
}

fn qualified_name(name: &str, namespace: Option<&str>) -> Result<String> {
    ensure!(valid_name(name), "invalid tool name");
    if let Some(namespace) = namespace {
        ensure!(valid_name(namespace), "invalid tool namespace");
        // The model's chat template accepts flat names. Keep replay deterministic.
        Ok(format!("ns_{}_{}_{}", namespace.len(), namespace, name))
    } else {
        Ok(name.to_owned())
    }
}

fn message_content(value: &mut Value) -> Result<Value> {
    ensure!(
        value.is_string()
            || value
                .as_array()
                .is_some_and(|items| items.iter().all(|item| {
                    text_part(item).is_some()
                        || (item["type"] == "input_image" && item["image_url"].is_string())
                })),
        "expected text or supported input content parts"
    );
    Ok(value.take())
}

fn assistant(messages: &mut Vec<Value>, auxiliary_call: bool) -> &mut Value {
    // Responses splits reasoning, visible text and calls into items. The chat
    // templates expect those parts grouped in one assistant turn.
    if !messages.last().is_some_and(|m| {
        m["role"] == "assistant"
            && (auxiliary_call || (m["content"].is_null() && m["tool_calls"].is_null()))
    }) {
        messages.push(json!({"role":"assistant","content":null}));
    }
    messages.last_mut().unwrap()
}

fn input_item(messages: &mut Vec<Value>, item: &mut Value) -> Result<()> {
    let kind = item.get("type").and_then(Value::as_str);
    match kind {
        Some("message") | None if item.is_object() => {
            let role = required_string(item, "role")?.to_owned();
            let content = message_content(&mut item["content"])?;
            match role.as_str() {
                "assistant" => assistant(messages, false)["content"] = content,
                "system" | "developer" | "user" => {
                    let mut message = json!({"role":role});
                    message["content"] = content;
                    messages.push(message)
                }
                _ => bail!("unsupported Responses message role"),
            }
        }
        Some("function_call" | "custom_tool_call") => {
            let name = qualified_name(required_string(item, "name")?, namespace(item)?)?;
            let call_id = required_string(item, "call_id")?;
            ensure!(!call_id.is_empty(), "invalid tool call identity");
            let arguments = if kind == Some("custom_tool_call") {
                json!({"input":required_string(item, "input")?}).to_string()
            } else {
                let arguments = required_string(item, "arguments")?;
                serde_json::from_str::<Value>(arguments).context("invalid tool arguments")?;
                arguments.to_owned()
            };
            let pending = assistant(messages, true);
            if pending["tool_calls"].is_null() {
                pending["tool_calls"] = json!([]);
            }
            pending["tool_calls"].as_array_mut().unwrap().push(json!({
                "id":call_id, "type":"function",
                "function":{"name":name,"arguments":arguments},
            }));
        }
        Some("function_call_output" | "custom_tool_call_output") => {
            let id = required_string(item, "call_id")?.to_owned();
            ensure!(!id.is_empty(), "tool call ID must not be empty");
            let mut message = json!({"role":"tool","tool_call_id":id});
            message["content"] = message_content(&mut item["output"])?;
            messages.push(message);
        }
        Some("reasoning") => {
            // Opaque reasoning generated by other providers is not replayable.
            if let Some(parts) = item["content"].as_array() {
                let mut reasoning = String::new();
                for part in parts {
                    ensure!(
                        part["type"] == "reasoning_text",
                        "unsupported reasoning part"
                    );
                    reasoning.push_str(required_string(part, "text")?);
                }
                if !reasoning.is_empty() {
                    let message = assistant(messages, false);
                    let previous = message["reasoning_content"].as_str().unwrap_or_default();
                    message["reasoning_content"] = json!(format!("{previous}{reasoning}"));
                }
            }
        }
        _ => bail!("unsupported Responses input item"),
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Text,
    Reasoning,
}

struct Item {
    kind: Part,
    id: String,
    text: String,
}

impl Item {
    fn part(&self) -> Value {
        match self.kind {
            Part::Text => json!({"type":"output_text","text":self.text,"annotations":[]}),
            Part::Reasoning => json!({"type":"reasoning_text","text":self.text}),
        }
    }

    fn body(&self, status: &str) -> Value {
        let content = if status == "in_progress" {
            json!([])
        } else {
            json!([self.part()])
        };
        match self.kind {
            Part::Text => {
                json!({"id":self.id,"type":"message","role":"assistant","status":status,"content":content})
            }
            Part::Reasoning => {
                json!({"id":self.id,"type":"reasoning","status":status,"summary":[],"content":content})
            }
        }
    }
}

struct Encoder {
    envelope: Value,
    tools: BTreeMap<String, WireTool>,
    // Worker IDs are local to a replica. Replay must also work across replicas.
    nonce: String,
    active: Option<Item>,
    output: Vec<Value>,
    pending: VecDeque<(&'static str, Value)>,
    sequence: u64,
    streaming: bool,
    output_format: crate::protocol::OutputFormat,
    buffered_text: String,
}

impl Encoder {
    fn new(format: Format, meta: Meta, streaming: bool) -> Self {
        let nonce = format!("{:032x}", rand::random::<u128>());
        let mut envelope = format.parameters;
        envelope["id"] = json!(format!("resp_{nonce}"));
        envelope["model"] = json!(meta.model);
        envelope["created_at"] = json!(meta.created);
        envelope["object"] = json!("response");
        let mut s = Self {
            envelope,
            tools: format.tools,
            nonce,
            active: None,
            output: Vec::new(),
            pending: VecDeque::new(),
            sequence: 0,
            streaming,
            output_format: meta.output_format.clone(),
            buffered_text: String::new(),
        };
        if streaming {
            s.emit(
                "response.created",
                json!({"response":s.body("in_progress", Value::Null)}),
            );
            s.emit(
                "response.in_progress",
                json!({"response":s.body("in_progress", Value::Null)}),
            );
        }
        s
    }

    fn body(&self, status: &str, usage: Value) -> Value {
        let mut response = self.envelope.clone();
        response["status"] = json!(status);
        response["output"] = json!(self.output);
        response["usage"] = usage;
        response["error"] = if status == "failed" {
            json!({"code":"server_error","message":"request failed during execution"})
        } else {
            Value::Null
        };
        response["incomplete_details"] = if status == "incomplete" {
            json!({"reason":"max_output_tokens"})
        } else {
            Value::Null
        };
        response
    }

    fn emit(&mut self, kind: &'static str, mut body: Value) {
        if self.streaming {
            body["type"] = json!(kind);
            body["sequence_number"] = json!(self.sequence);
            self.sequence += 1;
            self.pending.push_back((kind, body));
        }
    }

    fn delta(&mut self, kind: Part, text: String) {
        if text.is_empty() {
            return;
        }
        if kind == Part::Text && !matches!(&self.output_format, crate::protocol::OutputFormat::Text)
        {
            self.buffered_text.push_str(&text);
            return;
        }
        if self.active.as_ref().is_none_or(|item| item.kind != kind) {
            self.close_item("completed");
            let prefix = if kind == Part::Text { "msg" } else { "rs" };
            let item = Item {
                kind,
                id: format!("{prefix}_{}_{}", self.nonce, self.output.len()),
                text: String::new(),
            };
            if self.streaming {
                self.emit(
                    "response.output_item.added",
                    json!({"output_index":self.output.len(),"item":item.body("in_progress")}),
                );
                if kind == Part::Text {
                    self.emit("response.content_part.added", json!({
                        "item_id":item.id,"output_index":self.output.len(),"content_index":0,"part":item.part()
                    }));
                }
            }
            self.active = Some(item);
        }
        let item = self.active.as_mut().unwrap();
        item.text.push_str(&text);
        if self.streaming {
            let delta = json!({"item_id":item.id,"output_index":self.output.len(),"content_index":0,"delta":text});
            self.emit(
                match kind {
                    Part::Text => "response.output_text.delta",
                    Part::Reasoning => "response.reasoning_text.delta",
                },
                delta,
            );
        }
    }

    fn close_item(&mut self, status: &str) {
        let Some(item) = self.active.take() else {
            return;
        };
        let body = item.body(status);
        if self.streaming {
            self.emit(match item.kind {
                Part::Text => "response.output_text.done",
                Part::Reasoning => "response.reasoning_text.done",
            }, json!({"item_id":item.id,"output_index":self.output.len(),"content_index":0,"text":item.text}));
            if item.kind == Part::Text {
                self.emit("response.content_part.done", json!({
                    "item_id":item.id,"output_index":self.output.len(),"content_index":0,"part":item.part()
                }));
            }
            self.emit(
                "response.output_item.done",
                json!({"output_index":self.output.len(),"item":body}),
            );
        }
        self.output.push(body);
    }

    fn tool(&mut self, tool: WireTool, content: &str) {
        let index = self.output.len();
        let custom = tool.custom;
        let field = if custom { "input" } else { "arguments" };
        let mut item = json!({
            "type":if custom {"custom_tool_call"} else {"function_call"},
            "id":format!("{}_{}_{}", if custom {"ctc"} else {"fc"}, self.nonce, index),
            "call_id":format!("call_{}_{}", self.nonce, index),
            "name":tool.name,
            "status":"in_progress",
        });
        if let Some(namespace) = tool.namespace {
            item["namespace"] = json!(namespace);
        }
        item[field] = json!("");
        if self.streaming {
            self.emit(
                "response.output_item.added",
                json!({"output_index":index,"item":item}),
            );
            let events = if custom {
                (
                    "response.custom_tool_call_input.delta",
                    "response.custom_tool_call_input.done",
                )
            } else {
                (
                    "response.function_call_arguments.delta",
                    "response.function_call_arguments.done",
                )
            };
            self.emit(
                events.0,
                json!({"item_id":item["id"],"output_index":index,"delta":content}),
            );
            let mut done = json!({"item_id":item["id"],"output_index":index});
            done[field] = json!(content);
            self.emit(events.1, done);
        }
        item["status"] = json!("completed");
        item[field] = json!(content);
        if self.streaming {
            self.emit(
                "response.output_item.done",
                json!({"output_index":index,"item":item}),
            );
        }
        self.output.push(item);
    }

    fn finish(&mut self, done: Option<Done>) -> (Value, bool) {
        let calls = done
            .as_ref()
            .map(|done| {
                done.tools
                    .iter()
                    .map(|call| {
                        let tool = self
                            .tools
                            .get(&call.function.name)
                            .context("unlisted tool call")?;
                        let args = &call.function.arguments;
                        if tool.custom {
                            let body = serde_json::from_str::<Value>(args)?;
                            let input = required_string(&body, "input")?;
                            Ok((tool.clone(), input.to_owned()))
                        } else {
                            Ok((tool.clone(), args.clone()))
                        }
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .transpose();
        let mut failed = done.is_none() || calls.is_err();
        let mut invalid_output = false;
        let has_tools = calls
            .as_ref()
            .is_ok_and(|calls| calls.as_ref().is_some_and(|calls| !calls.is_empty()));
        if !failed {
            let raw = std::mem::take(&mut self.buffered_text);
            if !raw.is_empty() || !has_tools {
                let text = if has_tools {
                    raw
                } else {
                    super::normalize_output(&raw, &self.output_format).unwrap_or_else(|| {
                        invalid_output = true;
                        failed = true;
                        String::new()
                    })
                };
                let format =
                    std::mem::replace(&mut self.output_format, crate::protocol::OutputFormat::Text);
                self.delta(Part::Text, text);
                self.output_format = format;
            }
        }
        let (status, event) = if failed {
            ("failed", "response.failed")
        } else if done.as_ref().is_some_and(|d| d.reason == "length") {
            ("incomplete", "response.incomplete")
        } else {
            ("completed", "response.completed")
        };
        self.close_item(if failed { "incomplete" } else { status });
        if let Ok(Some(calls)) = calls {
            for (tool, content) in calls {
                self.tool(tool, &content);
            }
        }
        let usage = done.map_or(Value::Null, |d| json!({
            "input_tokens":d.prompt, "input_tokens_details":{"cached_tokens":d.cached},
            "output_tokens":d.completion, "total_tokens":d.prompt as u64 + u64::from(d.completion),
        }));
        let mut response = self.body(status, usage);
        if invalid_output {
            response["error"] =
                json!({"code":"invalid_model_output","message":super::INVALID_OUTPUT});
        }
        if self.streaming {
            self.emit(event, json!({"response":response}));
        }
        (response, failed)
    }
}

pub(super) async fn reply(
    format: Format,
    meta: Meta,
    mut rx: ChoiceFeed,
    streaming: bool,
    metrics: Arc<Metrics>,
) -> Response {
    let mut encoder = Encoder::new(format, meta, streaming);
    if !streaming {
        let done = loop {
            match rx.recv().await.map(|(_, frame)| frame) {
                Some(ChoiceEvent::Output(Frame::Text(text))) => encoder.delta(Part::Text, text),
                Some(ChoiceEvent::Output(Frame::Reasoning(text))) => {
                    encoder.delta(Part::Reasoning, text)
                }
                Some(ChoiceEvent::Started) => {}
                Some(ChoiceEvent::Output(Frame::Done(done))) => break Some(done),
                _ => break None,
            }
        };
        let (body, failed) = encoder.finish(done);
        return if body["error"]["code"] == "invalid_model_output" {
            error(StatusCode::UNPROCESSABLE_ENTITY, super::INVALID_OUTPUT)
        } else if failed {
            error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "request failed during execution",
            )
        } else {
            Json(body).into_response()
        };
    }
    let initial = (encoder, Some(rx), metrics, Instant::now());
    let items =
        futures_util::stream::unfold(initial, |(mut encoder, mut rx, metrics, sent)| async move {
            metrics
                .delivery_wait_us
                .fetch_add(sent.elapsed().as_micros() as u64, Relaxed);
            while encoder.pending.is_empty()
                && let Some(feed) = rx.as_mut()
            {
                match feed.recv().await.map(|(_, frame)| frame) {
                    Some(ChoiceEvent::Output(Frame::Text(text))) => encoder.delta(Part::Text, text),
                    Some(ChoiceEvent::Output(Frame::Reasoning(text))) => {
                        encoder.delta(Part::Reasoning, text)
                    }
                    Some(ChoiceEvent::Started) => {}
                    Some(ChoiceEvent::Output(Frame::Done(done))) => {
                        encoder.finish(Some(done));
                        rx = None;
                    }
                    _ => {
                        encoder.finish(None);
                        rx = None;
                    }
                }
            }
            let (name, body) = encoder.pending.pop_front()?;
            metrics.delivery_events.fetch_add(1, Relaxed);
            let event = Event::default().event(name).data(body.to_string());
            Some((
                Ok::<_, Infallible>(event),
                (encoder, rx, metrics, Instant::now()),
            ))
        });
    Sse::new(items)
        .keep_alive(KeepAlive::default())
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ampweave_core::chat::{FunctionCall, ToolCall};

    fn meta() -> Meta {
        Meta {
            id: "local-id".into(),
            created: 0,
            model: "fixture".into(),
            chat: true,
            count: 1,
            output_format: crate::protocol::OutputFormat::Text,
        }
    }

    #[test]
    fn streamed_tool_ids_and_content_round_trip_without_storage() -> Result<()> {
        let mut request = json!({
            "model":"fixture",
            "instructions":"fixture instruction",
            "input":"fixture request",
            "store":false,
            "include":["reasoning.encrypted_content"],
            "prompt_cache_key":"fixture-scope",
            "reasoning":{"effort":"high"},
            "tools":[
                {"type":"namespace","name":"records","tools":[{"type":"function","name":"lookup"}]},
                {"type":"custom","name":"revision"}
            ],
        });
        let (chat, format) = normalize(request.clone())?;
        assert_eq!(chat["cache_salt"], "fixture-scope");
        assert_eq!(chat["reasoning_effort"], "high");
        let name = qualified_name("lookup", Some("records"))?;
        assert_eq!(chat["tools"][0]["function"]["name"], name);
        assert_eq!(
            chat["tools"][1]["function"]["parameters"]["required"],
            json!(["input"])
        );
        let mut encoded = Encoder::new(format, meta(), true);
        encoded.delta(Part::Reasoning, "thought".into());
        encoded.delta(Part::Text, "text".into());
        let call = |name: &str, args: Value| ToolCall {
            id: "worker-local-call".into(),
            kind: "function".into(),
            function: FunctionCall {
                name: name.into(),
                arguments: args.to_string(),
            },
        };
        let (body, failed) = encoded.finish(Some(Done {
            reason: "tool_calls",
            tools: vec![
                call(&name, json!({"key":1})),
                call("revision", json!({"input":"edit"})),
            ],
            prompt: 8,
            completion: 4,
            cached: 2,
            times: Default::default(),
        }));
        assert!(!failed);
        assert_eq!(body["output"][0]["type"], "reasoning");
        assert_eq!(body["output"][1]["content"][0]["text"], "text");
        assert_eq!(body["output"][2]["type"], "function_call");
        assert_eq!(body["output"][2]["name"], "lookup");
        assert_eq!(body["output"][2]["namespace"], "records");
        assert_eq!(body["output"][3]["type"], "custom_tool_call");
        assert_eq!(body["output"][3]["input"], "edit");
        assert_ne!(body["output"][2]["call_id"], body["output"][3]["call_id"]);
        assert_eq!(body["usage"]["total_tokens"], 12);
        assert_eq!(encoded.pending.front().unwrap().0, "response.created");
        assert_eq!(encoded.pending.back().unwrap().1["response"], body);
        for (i, (kind, event)) in encoded.pending.iter().enumerate() {
            assert_eq!(event["sequence_number"], i);
            assert_eq!(event["type"].as_str(), Some(*kind));
            if *kind == "response.output_item.done" {
                let index = event["output_index"].as_u64().unwrap() as usize;
                assert_eq!(event["item"], body["output"][index]);
            }
        }
        let mut replay = vec![json!({"role":"user","content":"fixture request"})];
        replay.extend(body["output"].as_array().unwrap().iter().cloned());
        replay.push(json!({
            "type":"function_call_output","call_id":body["output"][2]["call_id"],
            "output":"result"
        }));
        replay.push(json!({
            "type":"custom_tool_call_output","call_id":body["output"][3]["call_id"],
            "output":[{"type":"input_text","text":"result"}]
        }));
        request["input"] = json!(replay);
        let (replayed, _) = normalize(request)?;
        let messages = &replayed["messages"];
        assert_eq!(messages[0]["role"], "system");
        assert_eq!(messages[2]["reasoning_content"], "thought");
        assert_eq!(messages[2]["tool_calls"][0]["function"]["name"], name);
        assert_eq!(
            messages[2]["tool_calls"][0]["id"],
            messages[3]["tool_call_id"]
        );
        assert_eq!(
            messages[2]["tool_calls"][1]["id"],
            messages[4]["tool_call_id"]
        );
        Ok(())
    }

    #[test]
    fn top_k_reaches_sampling_options_in_responses() -> Result<()> {
        for (top_k, expected) in [(20, Some(20)), (0, None), (-1, None)] {
            let (chat, _) = normalize(json!({"model":"fixture","input":"text","top_k":top_k}))?;
            let request: crate::protocol::ChatRequest = serde_json::from_value(chat)?;
            assert_eq!(request.checked()?.1.top_k, expected);
        }
        Ok(())
    }

    #[test]
    fn optional_extensions_do_not_enable_unsupported_tools() -> Result<()> {
        let mut request = json!({
            "model":"fixture","input":"fixture request","n":7,
            "max_output_tokens":19,"max_tokens":"unused",
            "client_metadata":{"source":"fixture"},"future_param":{"variant":[0,1]},
            "tools":[{"type":"web_search"},{"type":"function","name":"lookup","strict":true}],
        });
        let (chat, format) = normalize(request.clone())?;
        assert_eq!(chat["max_output_tokens"], 19);
        for field in ["max_tokens", "n", "client_metadata", "future_param"] {
            assert!(chat.get(field).is_none());
        }
        assert_eq!(chat["tools"].as_array().unwrap().len(), 1);
        assert_eq!(
            format.parameters["tools"],
            json!([{"type":"function","name":"lookup"}])
        );
        request["tool_choice"] = json!({"type":"web_search"});
        assert!(normalize(request).is_err());
        Ok(())
    }

    #[tokio::test]
    async fn structured_responses_reject_invalid_output_without_synthesizing_values() -> Result<()>
    {
        for streaming in [false, true] {
            for (text, valid) in [(r#"{"ok":true}"#, true), ("truncated {", false)] {
                let (_, format) = normalize(json!({"model":"fixture", "input":"reply"}))?;
                let mut metadata = meta();
                metadata.output_format = crate::protocol::OutputFormat::JsonObject;
                let (commands, _owner) = tokio::sync::mpsc::channel(2);
                let (mut output, reader) = crate::worker::output_channel(&commands, 2);
                assert!(output.send(Frame::Text(text.into())));
                assert!(output.send(Frame::Done(Done {
                    reason: "stop",
                    tools: vec![],
                    prompt: 4,
                    completion: 3,
                    cached: 0,
                    times: Default::default(),
                })));
                let response = reply(
                    format,
                    metadata,
                    ChoiceFeed::Single(reader),
                    streaming,
                    Arc::new(Metrics::default()),
                )
                .await;
                let status = response.status();
                let bytes = axum::body::to_bytes(response.into_body(), 16384).await?;
                if streaming {
                    let sse = std::str::from_utf8(&bytes)?;
                    assert_eq!(sse.contains("event: response.completed"), valid);
                    assert_eq!(sse.contains("event: response.failed"), !valid);
                    assert_eq!(sse.contains("invalid_model_output"), !valid);
                    assert!(!sse.contains("truncated"));
                } else {
                    let body: Value = serde_json::from_slice(&bytes)?;
                    if valid {
                        assert_eq!(status, StatusCode::OK);
                        assert_eq!(body["output"][0]["content"][0]["text"], text);
                    } else {
                        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
                        assert_eq!(body["error"]["type"], "invalid_model_output");
                    }
                }
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn dropped_responses_stream_releases_worker_reader() -> Result<()> {
        let (_, format) = normalize(json!({"model":"fixture", "input":"fixture request"}))?;
        let (commands, _owner) = tokio::sync::mpsc::channel(2);
        let (mut output, reader) = crate::worker::output_channel(&commands, 2);
        let response = reply(
            format,
            meta(),
            ChoiceFeed::Single(reader),
            true,
            Arc::new(Metrics::default()),
        )
        .await;
        assert!(output.send(Frame::Text("before disconnect".into())));
        drop(response);
        assert!(!output.send(Frame::Text("after disconnect".into())));
        Ok(())
    }
}
