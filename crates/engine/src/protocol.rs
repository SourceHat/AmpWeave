use ampweave_core::chat::{FunctionCall, Message, ToolCall, tool_name, valid_name};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroU32,
};

mod stop;
pub use stop::StopFilter;

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Stop {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Deserialize)]
struct StreamOptions {
    include_usage: Option<bool>,
}

/// The format requested for generated text.  The worker still generates normal
/// tokens; the HTTP layer validates/normalizes the completed text at the wire
/// boundary so this also works for streamed responses.
#[derive(Clone, Debug, Default)]
pub(crate) enum OutputFormat {
    #[default]
    Text,
    JsonObject,
    JsonSchema {
        schema: Value,
        validator: std::sync::Arc<jsonschema::Validator>,
    },
}

fn output_format(value: Option<Value>) -> Result<OutputFormat> {
    let Some(value) = value.filter(|value| !value.is_null()) else {
        return Ok(OutputFormat::Text);
    };
    let object = value
        .as_object()
        .context("response_format must be an object")?;
    match object.get("type").and_then(Value::as_str) {
        Some("text") => Ok(OutputFormat::Text),
        Some("json_object") => Ok(OutputFormat::JsonObject),
        Some("json_schema") => {
            let schema = object
                .get("json_schema")
                .and_then(|v| v.get("schema"))
                .filter(|v| v.is_object())
                .cloned()
                .context("json_schema response_format requires json_schema.schema")?;
            ensure!(
                schema.to_string().len() <= 65_536,
                "JSON schema exceeds 64 KiB"
            );
            // Keep validation local and use the linear-time regex engine.
            let validator = jsonschema::options()
                .with_pattern_options(jsonschema::PatternOptions::regex())
                .build(&schema)
                .map_err(|_| anyhow::anyhow!("invalid or unsupported JSON schema"))?;
            Ok(OutputFormat::JsonSchema {
                schema,
                validator: validator.into(),
            })
        }
        Some(other) => bail!("unsupported response_format type: {other}"),
        None => bail!("response_format.type is required"),
    }
}

#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    parallel_tool_calls: Option<bool>,
    max_tokens: Option<u32>,
    max_completion_tokens: Option<u32>,
    max_output_tokens: Option<u32>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<i64>,
    seed: Option<i64>,
    speculative_decoding: Option<bool>,
    cache_salt: Option<String>,
    prompt_cache_key: Option<String>,
    n: Option<u32>,
    stop: Option<Stop>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    response_format: Option<Value>,
    #[serde(flatten)]
    _compatibility: BTreeMap<String, Value>,
}

#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    pub model: String,
    pub prompt: String,
    max_tokens: Option<u32>,
    max_completion_tokens: Option<u32>,
    max_output_tokens: Option<u32>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<i64>,
    seed: Option<i64>,
    speculative_decoding: Option<bool>,
    cache_salt: Option<String>,
    prompt_cache_key: Option<String>,
    n: Option<u32>,
    stop: Option<Stop>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    response_format: Option<Value>,
    #[serde(flatten)]
    _compatibility: BTreeMap<String, Value>,
}

pub struct Options {
    pub max_output: u32,
    pub(crate) choices: NonZeroU32,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: Option<usize>,
    pub seed: Option<i64>,
    pub speculative_decoding: bool,
    pub stops: Vec<String>,
    pub tools: Vec<Value>,
    pub(crate) parallel_tool_calls: bool,
    pub(crate) prefer_tool: bool,
    pub stream: bool,
    pub usage: bool,
    pub(crate) cache_salt: Option<[u8; 32]>,
    pub(crate) tool_dialect: ToolDialect,
    pub(crate) qwen_effort: Option<String>,
    pub(crate) hy4: Option<Hy4Options>,
    pub(crate) output_format: OutputFormat,
}

pub(crate) struct Hy4Options {
    pub context: Option<usize>,
    pub dfly2: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ToolDialect {
    #[default]
    Json,
    Qwen,
    Qwen4,
    Mistral5,
    Glm,
    Deepseek41,
    Hy4,
}

impl ToolDialect {
    fn opening(self) -> &'static str {
        match self {
            Self::Deepseek41 => ampweave_core::chat::deepseek41::CALLS_OPEN,
            Self::Hy4 => ampweave_core::chat::hy4::CALLS_OPEN,
            Self::Mistral5 => "[TOOL_CALLS]",
            _ => TOOL_OPEN,
        }
    }

    fn thought_end(self) -> &'static str {
        if self == Self::Mistral5 {
            "[/THINK]"
        } else if self == Self::Hy4 {
            ampweave_core::chat::hy4::THINK_CLOSE
        } else {
            "</think>"
        }
    }
}

impl Options {
    #[allow(clippy::too_many_arguments)]
    fn new(
        max_output: u32,
        temperature: Option<f64>,
        top_p: Option<f64>,
        top_k: Option<i64>,
        seed: Option<i64>,
        speculative_decoding: Option<bool>,
        n: Option<u32>,
        stop: Option<Stop>,
        stream: bool,
        usage: Option<StreamOptions>,
        tools: Vec<Value>,
        cache_salt: Option<String>,
        output_format: OutputFormat,
    ) -> Result<Self> {
        let temperature = temperature.unwrap_or(0.);
        let top_p = top_p.unwrap_or(1.);
        let choices = NonZeroU32::new(n.unwrap_or(1)).context("n must be positive")?;
        ensure!(
            temperature.is_finite() && temperature >= 0. && top_p > 0. && top_p <= 1.,
            "invalid temperature or top_p"
        );
        let stops = match stop {
            None => vec![],
            Some(Stop::One(s)) => vec![s],
            Some(Stop::Many(s)) => s,
        };
        Ok(Self {
            max_output,
            choices,
            temperature,
            top_p,
            top_k: top_k
                .and_then(|value| usize::try_from(value).ok())
                .filter(|&k| k > 0),
            seed,
            speculative_decoding: speculative_decoding.unwrap_or(true),
            stops,
            tools,
            parallel_tool_calls: true,
            prefer_tool: false,
            stream,
            usage: stream && usage.and_then(|o| o.include_usage).unwrap_or(false),
            cache_salt: cache_salt.map(|s| ampweave_core::sha_bytes(s.as_bytes())),
            tool_dialect: ToolDialect::Json,
            qwen_effort: None,
            hy4: None,
            output_format,
        })
    }
}

impl ChatRequest {
    pub fn checked(self) -> Result<(Vec<Message>, Options)> {
        ensure!(!self.messages.is_empty(), "messages must not be empty");
        ensure!(
            self.messages.iter().all(|m| matches!(
                m.role.as_str(),
                "system" | "developer" | "user" | "assistant" | "tool"
            )),
            "unsupported message role"
        );
        let choice = self.tool_choice.as_ref();
        let offered = choice.and_then(|c| c.get("function")?.get("name")?.as_str());
        let mut tools = self.tools.unwrap_or_default();
        let mut names = BTreeSet::new();
        tools.retain(|tool| {
            choice.and_then(Value::as_str) != Some("none")
                && tool_name(tool).is_some_and(|name| {
                    valid_name(name)
                        && offered.is_none_or(|selected| selected == name)
                        && names.insert(name.to_owned())
                })
        });
        let mut options = Options::new(
            self.max_completion_tokens
                .or(self.max_tokens)
                .or(self.max_output_tokens)
                .unwrap_or_default(),
            self.temperature,
            self.top_p,
            self.top_k,
            self.seed,
            self.speculative_decoding,
            self.n,
            self.stop,
            self.stream.unwrap_or_default(),
            self.stream_options,
            tools,
            self.cache_salt.or(self.prompt_cache_key),
            OutputFormat::Text,
        )?;
        options.output_format = output_format(self.response_format)?;
        options.parallel_tool_calls = self.parallel_tool_calls.unwrap_or(true);
        options.prefer_tool = !options.tools.is_empty()
            && (choice.and_then(Value::as_str) == Some("required") || offered.is_some());
        Ok((self.messages, options))
    }
}

impl CompletionRequest {
    pub fn checked(self) -> Result<(String, Options)> {
        ensure!(!self.prompt.is_empty(), "prompt is empty");
        let mut options = Options::new(
            self.max_completion_tokens
                .or(self.max_tokens)
                .or(self.max_output_tokens)
                .unwrap_or_default(),
            self.temperature,
            self.top_p,
            self.top_k,
            self.seed,
            self.speculative_decoding,
            self.n,
            self.stop,
            self.stream.unwrap_or_default(),
            self.stream_options,
            vec![],
            self.cache_salt.or(self.prompt_cache_key),
            OutputFormat::Text,
        )?;
        options.output_format = output_format(self.response_format)?;
        Ok((self.prompt, options))
    }
}

#[cfg(test)]
mod compatibility_tests {
    use super::{ChatRequest, CompletionRequest};
    use serde_json::json;

    #[test]
    fn chat_accepts_litellm_and_openai_extensions() -> anyhow::Result<()> {
        let request: ChatRequest = serde_json::from_value(json!({
            "model": "fixture",
            "messages": [{"role":"user", "content":"hello"}],
            "max_tokens": 8,
            "user": "claude-session",
            "prompt_cache_key": "claude-session",
            "parallel_tool_calls": false,
            "top_k": 20,
            "frequency_penalty": 0.0,
            "metadata": {"source":"claude-code"},
            "litellm_params": {"model":"custom/glm-5.3-flash"}
        }))?;

        let (_, options) = request.checked()?;
        assert_eq!(options.max_output, 8);
        assert!(!options.parallel_tool_calls);
        assert_eq!(options.top_k, Some(20));
        assert_eq!(
            options.cache_salt,
            Some(ampweave_core::sha_bytes(b"claude-session"))
        );
        Ok(())
    }

    #[test]
    fn completion_accepts_litellm_extensions() -> anyhow::Result<()> {
        let request: CompletionRequest = serde_json::from_value(json!({
            "model": "fixture",
            "prompt": "hello",
            "max_tokens": 8,
            "litellm_params": {"model":"custom/glm-5.3-flash"}
        }))?;

        let (_, options) = request.checked()?;
        assert_eq!(options.max_output, 8);
        Ok(())
    }
}

/// The model starts inside the reasoning tag left open by its template.
pub(crate) struct QwenThinking {
    pending: String,
    end: &'static str,
    optional_open: bool,
}

impl Default for QwenThinking {
    fn default() -> Self {
        Self::new(ToolDialect::Qwen)
    }
}

impl QwenThinking {
    pub(crate) fn new(dialect: ToolDialect) -> Self {
        Self {
            pending: String::new(),
            end: dialect.thought_end(),
            optional_open: false,
        }
    }

    pub(crate) fn detect_mistral() -> Self {
        Self {
            optional_open: true,
            ..Self::new(ToolDialect::Mistral5)
        }
    }

    pub(crate) fn push(&mut self, piece: &str) -> (String, Option<String>) {
        self.pending.push_str(piece);
        if self.optional_open {
            const OPEN: &str = "[THINK]";
            if self.pending.len() < OPEN.len() && OPEN.starts_with(&self.pending) {
                return (String::new(), None);
            }
            self.optional_open = false;
            if !self.pending.starts_with(OPEN) {
                return (String::new(), Some(std::mem::take(&mut self.pending)));
            }
            self.pending.drain(..OPEN.len());
        }
        if let Some(at) = self.pending.find(self.end) {
            let visible = self.pending.split_off(at + self.end.len());
            self.pending.truncate(at);
            return (std::mem::take(&mut self.pending), Some(visible));
        }
        let hold = self
            .end
            .char_indices()
            .map(|(i, _)| i)
            .rev()
            .find(|&n| n > 0 && self.pending.ends_with(&self.end[..n]))
            .unwrap_or(0);
        let tail = self.pending.split_off(self.pending.len() - hold);
        (std::mem::replace(&mut self.pending, tail), None)
    }

    pub(crate) fn finish(self) -> String {
        self.pending
    }
}

const TOOL_OPEN: &str = "<tool_call>";

#[derive(Default)]
pub(crate) struct ToolStream {
    pending: String,
    space: usize,
    raw_calls: Option<String>,
    dialect: ToolDialect,
}

impl ToolStream {
    pub(crate) fn new(dialect: ToolDialect) -> Self {
        Self {
            dialect,
            ..Self::default()
        }
    }

    pub(crate) fn push(&mut self, piece: &str) -> String {
        if let Some(raw) = &mut self.raw_calls {
            raw.push_str(piece);
            return String::new();
        }
        self.pending.push_str(piece);
        // Previously held text is whitespace followed by a possible opening tag.
        let tail = &self.pending[self.space..];
        let open = self.dialect.opening();
        if let Some(offset) = tail.find(open) {
            let at = self.space + offset;
            self.raw_calls = Some(self.pending.split_off(at));
            if self.dialect != ToolDialect::Hy4 {
                self.pending.truncate(self.pending.trim_end().len());
            }
            return std::mem::take(&mut self.pending);
        }
        let tag = open
            .char_indices()
            .rev()
            .map(|(i, _)| i)
            .find(|&n| n > 0 && tail.ends_with(&open[..n]))
            .unwrap_or(0);
        let text_end = self.pending.len() - tag;
        let ready = self.pending[self.space..text_end].trim_end().len();
        if ready == 0 {
            self.space = text_end;
            return String::new();
        }
        let rest = self.pending.split_off(self.space + ready);
        self.space = rest.len() - tag;
        std::mem::replace(&mut self.pending, rest)
    }

    pub(crate) fn finish(
        self,
        tools: &[Value],
        id: u64,
        dialect: ToolDialect,
    ) -> Result<(String, Vec<ToolCall>)> {
        match self.raw_calls {
            Some(raw) => Ok(recover_model_tools(&raw, tools, id, dialect)),
            None => Ok((self.pending, vec![])),
        }
    }
}

pub fn parse_tools(
    text: &str,
    tools: &[Value],
    request_id: u64,
) -> Result<(String, Vec<ToolCall>)> {
    parse_tools_dialect(text, tools, request_id, ToolDialect::Json)
}

pub(crate) fn parse_tools_dialect(
    text: &str,
    tools: &[Value],
    request_id: u64,
    dialect: ToolDialect,
) -> Result<(String, Vec<ToolCall>)> {
    if dialect == ToolDialect::Deepseek41 {
        return deepseek_tools(text, tools, request_id);
    }
    if dialect == ToolDialect::Hy4 {
        return hy4_tools(text, tools, request_id);
    }
    if dialect == ToolDialect::Mistral5 {
        let open = dialect.opening();
        let Some((visible, mut rest)) = text.split_once(open) else {
            return Ok((text.to_owned(), Vec::new()));
        };
        let mut calls = Vec::new();
        loop {
            let (name, raw) = rest
                .split_once("[ARGS]")
                .context("missing Mistral tool arguments")?;
            let mut json = serde_json::Deserializer::from_str(raw).into_iter::<Value>();
            let args = json.next().context("empty Mistral tool arguments")??;
            calls.push(checked_tool_call(
                name.trim().to_owned(),
                args,
                tools,
                request_id,
                calls.len(),
            )?);
            let tail = raw[json.byte_offset()..].trim();
            if tail.is_empty() {
                break;
            }
            rest = tail
                .strip_prefix(open)
                .context("unexpected text after Mistral call")?;
        }
        return Ok((visible.trim_end().to_owned(), calls));
    }
    let Some((visible, mut rest)) = text.split_once(TOOL_OPEN) else {
        return Ok((text.to_owned(), vec![]));
    };
    let mut calls = Vec::new();
    loop {
        let (raw, tail) = rest
            .split_once("</tool_call>")
            .context("incomplete tool call")?;
        calls.push(wire_tool(raw, tools, request_id, calls.len(), dialect)?);
        let tail = tail.trim();
        if tail.is_empty() {
            break;
        }
        rest = tail
            .strip_prefix(TOOL_OPEN)
            .context("unexpected text after tool call")?;
    }
    Ok((visible.trim_end().to_owned(), calls))
}

fn wire_tool(
    raw: &str,
    tools: &[Value],
    id: u64,
    index: usize,
    dialect: ToolDialect,
) -> Result<ToolCall> {
    #[derive(Deserialize)]
    struct Raw {
        name: String,
        #[serde(alias = "args")]
        arguments: Value,
    }
    let raw = raw.trim();
    let (name, arguments) = match dialect {
        ToolDialect::Qwen | ToolDialect::Qwen4 if raw.starts_with("<function=") => {
            qwen_tool(raw, tools)?
        }
        ToolDialect::Glm if !raw.starts_with('{') => glm_tool(raw, tools)?,
        _ => {
            let raw: Raw = serde_json::from_str(raw)?;
            (raw.name, raw.arguments)
        }
    };
    checked_tool_call(name, arguments, tools, id, index)
}

pub(crate) fn recover_model_tools(
    text: &str,
    tools: &[Value],
    id: u64,
    dialect: ToolDialect,
) -> (String, Vec<ToolCall>) {
    if let Ok(parsed) = parse_tools_dialect(text, tools, id, dialect) {
        return parsed;
    }
    let (visible, rest) = text.split_once(dialect.opening()).unwrap_or((text, ""));
    let mut calls = Vec::new();
    if dialect.opening() == TOOL_OPEN {
        for block in rest.split(TOOL_OPEN) {
            if let Some((raw, _)) = block.split_once("</tool_call>")
                && let Ok(call) = wire_tool(raw, tools, id, calls.len(), dialect)
            {
                calls.push(call);
            }
        }
    }
    (visible.trim_end().to_owned(), calls)
}

fn deepseek_tools(text: &str, tools: &[Value], request: u64) -> Result<(String, Vec<ToolCall>)> {
    use ampweave_core::chat::deepseek41::*;
    let Some((visible, rest)) = text.split_once(CALLS_OPEN) else {
        return Ok((text.to_owned(), Vec::new()));
    };
    let mut rest = rest
        .trim_end()
        .strip_suffix(CALLS_CLOSE)
        .context("incomplete DeepSeek tool block")?
        .trim();
    let mut calls = Vec::new();
    while !rest.is_empty() {
        let (name, body) = rest
            .strip_prefix(INVOKE_OPEN)
            .and_then(|s| s.split_once("\">"))
            .context("invalid DeepSeek tool name")?;
        let mut args = serde_json::Map::new();
        rest = body.trim_start();
        while let Some(parameter) = rest.strip_prefix(PARAM_OPEN) {
            let (key, field) = parameter
                .split_once("\" string=\"")
                .context("invalid DeepSeek argument")?;
            let (kind, value) = field
                .split_once("\">")
                .context("invalid DeepSeek argument type")?;
            let (value, tail) = value
                .split_once(PARAM_CLOSE)
                .context("incomplete DeepSeek argument")?;
            let value = match kind {
                "true" => Value::String(value.to_owned()),
                "false" => serde_json::from_str(value)?,
                _ => bail!("invalid DeepSeek argument type"),
            };
            ensure!(
                !key.is_empty() && args.insert(key.to_owned(), value).is_none(),
                "invalid DeepSeek argument name"
            );
            rest = tail.trim_start();
        }
        rest = rest
            .strip_prefix(INVOKE_CLOSE)
            .context("incomplete DeepSeek tool call")?
            .trim_start();
        calls.push(checked_tool_call(
            name.to_owned(),
            Value::Object(args),
            tools,
            request,
            calls.len(),
        )?);
    }
    ensure!(!calls.is_empty(), "empty DeepSeek tool block");
    Ok((visible.trim_end().to_owned(), calls))
}

#[test]
fn deepseek_tool_stream_recognizes_unicode_boundary_and_preserves_types() -> Result<()> {
    use ampweave_core::chat::deepseek41::*;
    let tools = [serde_json::json!({
        "type": "function", "function": {"name": "probe", "parameters": {"type": "object"}}
    })];
    let raw = format!(
        "Message\n\n{CALLS_OPEN}\n{INVOKE_OPEN}probe\">\n{PARAM_OPEN}text\" string=\"true\"> 7 {PARAM_CLOSE}\n{PARAM_OPEN}value\" string=\"false\">[7, false]{PARAM_CLOSE}\n{INVOKE_CLOSE}\n{CALLS_CLOSE}",
    );
    let expected = serde_json::json!({"text": " 7 ", "value": [7, false]});
    for (split, _) in raw.char_indices() {
        let mut s = ToolStream::new(ToolDialect::Deepseek41);
        let visible = s.push(&raw[..split]) + &s.push(&raw[split..]);
        let (tail, calls) = s.finish(&tools, 1, ToolDialect::Deepseek41)?;
        assert_eq!(visible + &tail, "Message");
        assert_eq!(calls.len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].function.arguments)?,
            expected
        );
    }
    Ok(())
}

fn qwen_tool(raw: &str, tools: &[Value]) -> Result<(String, Value)> {
    let (name, body) = raw
        .strip_prefix("<function=")
        .and_then(|s| s.split_once('>'))
        .context("missing Qwen function tag")?;
    let schema = tools
        .iter()
        .find(|t| tool_name(t) == Some(name))
        .context("unlisted tool call")?;
    let mut rest = body
        .strip_suffix("</function>")
        .context("unclosed Qwen function")?
        .trim();
    let mut arguments = serde_json::Map::new();
    while !rest.is_empty() {
        let (key, body) = rest
            .strip_prefix("<parameter=")
            .and_then(|s| s.split_once('>'))
            .context("missing Qwen parameter tag")?;
        let (value, tail) = body
            .split_once("</parameter>")
            .context("unclosed Qwen parameter")?;
        let s = value.strip_prefix('\n').unwrap_or(value);
        let s = s.strip_suffix('\n').unwrap_or(s);
        let value = tool_argument(schema, key, s)?;
        ensure!(
            !key.is_empty() && arguments.insert(key.to_owned(), value).is_none(),
            "empty or repeated Qwen parameter"
        );
        rest = tail.trim_start();
    }
    Ok((name.to_owned(), Value::Object(arguments)))
}

fn glm_tool(raw: &str, tools: &[Value]) -> Result<(String, Value)> {
    tagged_tool(
        raw,
        tools,
        ["<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"],
        tool_argument,
    )
}

fn hy4_tools(text: &str, tools: &[Value], request: u64) -> Result<(String, Vec<ToolCall>)> {
    use ampweave_core::chat::hy4::*;
    let Some((visible, rest)) = text.split_once(CALLS_OPEN) else {
        return Ok((text.to_owned(), vec![]));
    };
    let (mut calls, trailing) = rest
        .split_once(CALLS_CLOSE)
        .context("incomplete HY4 tool block")?;
    let mut result = Vec::new();
    calls = calls.trim();
    while !calls.is_empty() {
        let (raw, rest) = calls
            .strip_prefix(CALL_OPEN)
            .and_then(|s| s.split_once(CALL_CLOSE))
            .context("invalid HY4 function block")?;
        let (name, args) = tagged_tool(raw.trim_start(), tools, ARGUMENT_TAGS, hy4_argument)?;
        result.push(checked_tool_call(name, args, tools, request, result.len())?);
        calls = rest.trim();
    }
    ensure!(!result.is_empty(), "empty HY4 tool block");
    Ok((format!("{visible}{trailing}"), result))
}

fn tagged_tool(
    raw: &str,
    tools: &[Value],
    [key_open, key_end, value_open, value_end]: [&str; 4],
    parse: impl Fn(&Value, &str, &str) -> Result<Value>,
) -> Result<(String, Value)> {
    let name_at = raw.find('<').unwrap_or(raw.len());
    let name = raw[..name_at].trim();
    let schema = tools
        .iter()
        .find(|t| tool_name(t) == Some(name))
        .context("unlisted tool call")?;
    let mut rest = &raw[name_at..];
    let mut arguments = serde_json::Map::new();
    while !rest.is_empty() {
        let (key, after_key) = rest
            .strip_prefix(key_open)
            .and_then(|s| s.split_once(key_end))
            .context("invalid tool argument key")?;
        let (value, tail) = after_key
            .trim_start()
            .strip_prefix(value_open)
            .and_then(|s| s.split_once(value_end))
            .context("invalid tool argument value")?;
        let key = key.trim();
        ensure!(
            !key.is_empty()
                && arguments
                    .insert(key.to_owned(), parse(schema, key, value)?)
                    .is_none(),
            "empty or repeated tool argument"
        );
        rest = tail.trim_start();
    }
    Ok((name.to_owned(), Value::Object(arguments)))
}

fn hy4_argument(schema: &Value, key: &str, raw: &str) -> Result<Value> {
    let mut schemas = vec![&schema["function"]["parameters"]["properties"][key]];
    let mut types = BTreeSet::new();
    while let Some(spec) = schemas.pop() {
        if let Some(ty) = spec["type"].as_str() {
            types.insert(ty);
        } else if let Some(list) = spec["type"].as_array() {
            types.extend(list.iter().filter_map(Value::as_str));
        } else if let Some(alternatives) = spec["anyOf"].as_array().or(spec["oneOf"].as_array()) {
            schemas.extend(alternatives);
        }
    }
    if types.iter().any(|&t| t != "string")
        && let Ok(value) = serde_json::from_str::<Value>(raw)
    {
        let ty = match &value {
            Value::Null => "null",
            Value::Bool(_) => "boolean",
            Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
            Value::Number(_) => "number",
            Value::String(_) => "string",
            Value::Array(_) => "array",
            Value::Object(_) => "object",
        };
        if types.contains(ty) || ty == "integer" && types.contains("number") {
            return Ok(value);
        }
    }
    Ok(Value::String(raw.to_owned()))
}

#[test]
fn mistral_stream_handles_split_tags_and_markers_in_json() -> Result<()> {
    let tools = [
        serde_json::json!({"type":"function","function":{"name":"probe","parameters":{"type":"object"}}}),
    ];
    let dialect = ToolDialect::Mistral5;
    let text = r#"[THINK]notes[/THINK]visible[TOOL_CALLS]probe[ARGS]{"s":"[TOOL_CALLS]"}[TOOL_CALLS]probe[ARGS]{}"#;
    for split in 0..=text.len() {
        let mut thinking = Some(QwenThinking::detect_mistral());
        let mut stream = ToolStream::new(dialect);
        let mut thought = String::new();
        let mut visible = String::new();
        for piece in [&text[..split], &text[split..]] {
            if let Some(state) = thinking.as_mut() {
                let (hidden, tail) = state.push(piece);
                thought.push_str(&hidden);
                if let Some(tail) = tail {
                    thinking = None;
                    visible.push_str(&stream.push(&tail));
                }
            } else {
                visible.push_str(&stream.push(piece));
            }
        }
        let (tail, calls) = stream.finish(&tools, 71, dialect)?;
        assert_eq!(thought, "notes");
        assert_eq!(visible + &tail, "visible");
        assert_eq!(calls.len(), 2);
        assert_ne!(calls[0].id, calls[1].id);
        assert_eq!(calls[0].function.arguments, r#"{"s":"[TOOL_CALLS]"}"#);
    }
    Ok(())
}

#[test]
fn hy4_fragments_keep_reasoning_and_typed_tool_arguments_separate() -> Result<()> {
    use ampweave_core::chat::hy4::*;
    let thought = format!("checking{THINK_CLOSE}visible");
    for i in 0..=thought.len() {
        let mut state = QwenThinking::new(ToolDialect::Hy4);
        let (a, x) = state.push(&thought[..i]);
        if let Some(x) = x {
            assert_eq!(a, "checking");
            assert_eq!(format!("{x}{}", &thought[i..]), "visible");
        } else {
            let (b, x) = state.push(&thought[i..]);
            assert_eq!(format!("{a}{b}"), "checking");
            assert_eq!(x.as_deref(), Some("visible"));
        }
    }
    let tools = [serde_json::json!({"type":"function", "function":{
    "name":"probe", "parameters":{"type":"object", "properties":{
        "label":{"type":"string"},
        "count":{"anyOf":[{"type":"integer"},{"type":"null"}]},
        "unknown":{}
    }}}})];
    let [k, ke, v, ve] = ARGUMENT_TAGS;
    let wire = format!(
        "Visible{CALLS_OPEN}{CALL_OPEN}probe{k}label{ke}{v}007{ve}{k}count{ke}{v}7{ve}{k}unknown{ke}{v}true{ve}{CALL_CLOSE}{CALLS_CLOSE}tail"
    );
    for i in 0..=wire.len() {
        let mut stream = ToolStream::new(ToolDialect::Hy4);
        let a = stream.push(&wire[..i]);
        let b = stream.push(&wire[i..]);
        let (tail, calls) = stream.finish(&tools, 1, ToolDialect::Hy4)?;
        assert_eq!(format!("{a}{b}{tail}"), "Visibletail");
        assert_eq!(calls.len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].function.arguments)?,
            serde_json::json!({"label":"007","count":7,"unknown":"true"})
        );
    }
    let incomplete = format!("Visible{CALLS_OPEN}{CALL_OPEN}probe");
    assert_eq!(
        recover_model_tools(&incomplete, &tools, 1, ToolDialect::Hy4),
        ("Visible".to_owned(), vec![]),
    );
    Ok(())
}

fn tool_argument(schema: &Value, key: &str, raw: &str) -> Result<Value> {
    Ok(
        match schema["function"]["parameters"]["properties"][key]["type"].as_str() {
            Some("string") => Value::String(raw.to_owned()),
            Some(_) => serde_json::from_str(raw)?,
            None => serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_owned())),
        },
    )
}

#[cfg(test)]
#[test]
fn glm_tools_preserve_typed_values_in_stream_and_json() -> Result<()> {
    let tools = vec![serde_json::json!({
        "type":"function",
        "function":{"name":"probe","parameters":{"type":"object","properties":{
            "name":{"type":"string"},"count":{"type":"integer"},"values":{"type":"array"}
        }}}
    })];
    let raw = "<tool_call>probe\n<arg_key>name</arg_key><arg_value> 007 </arg_value>\n<arg_key>count</arg_key><arg_value>7</arg_value><arg_key>values</arg_key><arg_value>[true,1]</arg_value></tool_call>";
    let (text, calls) =
        parse_tools_dialect(&format!("Visible {raw}"), &tools, 8, ToolDialect::Glm)?;
    assert_eq!(text, "Visible");
    assert_eq!(calls.len(), 1);
    let args: Value = serde_json::from_str(&calls[0].function.arguments)?;
    assert_eq!(
        args,
        serde_json::json!({"name":" 007 ","count":7,"values":[true,1]})
    );
    let mut stream = ToolStream::default();
    assert_eq!(stream.push("Visible <tool_"), "Visible");
    assert!(stream.push(&raw[6..]).is_empty());
    let (tail, streamed) = stream.finish(&tools, 8, ToolDialect::Glm)?;
    assert!(tail.is_empty());
    assert_eq!(streamed[0].function.arguments, calls[0].function.arguments);
    assert!(
        parse_tools_dialect(&raw.replace("probe", "other"), &tools, 8, ToolDialect::Glm).is_err()
    );
    assert!(
        parse_tools_dialect(
            &raw.replace(">values<", ">count<"),
            &tools,
            8,
            ToolDialect::Glm
        )
        .is_err()
    );
    Ok(())
}

fn checked_tool_call(
    name: String,
    arguments: Value,
    tools: &[Value],
    request_id: u64,
    index: usize,
) -> Result<ToolCall> {
    let arguments = match arguments {
        Value::String(encoded) => serde_json::from_str(&encoded)?,
        arguments => arguments,
    };
    let definition = tools
        .iter()
        .find(|t| tool_name(t) == Some(name.as_str()))
        .context("unlisted tool call")?;
    let args = arguments
        .as_object()
        .context("tool arguments must be an object")?;
    let parameters = &definition["function"]["parameters"];
    if let Some(required) = parameters["required"].as_array() {
        ensure!(
            required
                .iter()
                .all(|f| f.as_str().is_some_and(|k| args.contains_key(k))),
            "missing required argument"
        );
    }
    if parameters["additionalProperties"] == false {
        ensure!(
            args.keys()
                .all(|k| parameters["properties"].get(k).is_some()),
            "unknown tool argument"
        );
    }
    for (key, val) in args {
        let spec = &parameters["properties"][key];
        let ok = match spec["type"].as_str() {
            Some("string") => val.is_string(),
            Some("object") => val.is_object(),
            Some("array") => val.is_array(),
            Some("number") => val.is_number(),
            Some("integer") => val.is_i64() || val.is_u64(),
            Some("boolean") => val.is_boolean(),
            Some("null") => val.is_null(),
            _ => true,
        };
        ensure!(
            ok && spec["enum"].as_array().is_none_or(|v| v.contains(val)),
            "invalid tool argument"
        );
    }
    Ok(ToolCall {
        id: format!("call_{request_id}_{index}"),
        kind: "function".into(),
        function: FunctionCall {
            name,
            arguments: serde_json::to_string(&arguments)?,
        },
    })
}

#[derive(Default)]
enum InklingPart {
    #[default]
    Text,
    Header,
    Thinking,
    Call,
}

#[derive(Clone, Copy)]
enum InklingMarker {
    Model,
    Text,
    Thinking,
    Call,
    End,
}

impl InklingMarker {
    fn next(input: &str) -> (usize, Option<(Self, usize)>) {
        const MARKERS: &[(&str, InklingMarker)] = &[
            ("<|message_model|>", InklingMarker::Model),
            ("<|content_text|>", InklingMarker::Text),
            ("<|content_thinking|>", InklingMarker::Thinking),
            ("<|content_invoke_tool_json|>", InklingMarker::Call),
            ("<|end_message|>", InklingMarker::End),
            ("<|content_model_end_sampling|>", InklingMarker::End),
        ];
        for (index, _) in input.match_indices("<|") {
            let rest = &input[index..];
            for &(tag, marker) in MARKERS {
                if rest.starts_with(tag) {
                    return (index, Some((marker, tag.len())));
                }
                if tag.starts_with(rest) {
                    return (index, None);
                }
            }
        }
        (input.len() - usize::from(input.ends_with('<')), None)
    }
}

pub(crate) enum InklingDelta {
    Text(String),
    Reasoning(String),
}

#[derive(Default)]
pub(crate) struct InklingStream {
    pending: String,
    part: InklingPart,
    direct_text: bool,
    has_text: bool,
    name: String,
    json: String,
    calls: Vec<(String, String)>,
    stop: StopFilter,
    stopped: bool,
}

impl InklingStream {
    pub(crate) fn new(stop: StopFilter, direct_text: bool) -> Self {
        Self {
            stop,
            direct_text,
            ..Self::default()
        }
    }

    pub(crate) fn stopped(&self) -> bool {
        self.stopped
    }

    pub(crate) fn push(&mut self, piece: &str, mut send: impl FnMut(InklingDelta) -> bool) -> bool {
        if self.stopped {
            return true;
        }
        let mut input = std::mem::take(&mut self.pending);
        input.push_str(piece);
        let mut rest = input.as_str();
        let sent = loop {
            let (at, marker) = InklingMarker::next(rest);
            let plain = rest[..at].to_owned();
            rest = &rest[at..];
            if let Some(delta) = self.plain(plain)
                && !send(delta)
            {
                break false;
            }
            if self.stopped {
                rest = "";
                break true;
            }
            let Some((marker, len)) = marker else {
                break true;
            };
            // A prefilled direct answer is one text message. Do not append a
            // second response if the model opens another channel before EOS.
            if self.direct_text && self.has_text && matches!(self.part, InklingPart::Text) {
                self.stopped = true;
                rest = "";
                break true;
            }
            rest = &rest[len..];
            match marker {
                InklingMarker::Model => {
                    self.complete_call();
                    self.name.clear();
                    self.part = InklingPart::Header;
                }
                InklingMarker::Thinking => self.part = InklingPart::Thinking,
                InklingMarker::Text => self.part = InklingPart::Text,
                InklingMarker::Call => self.part = InklingPart::Call,
                InklingMarker::End => {
                    self.complete_call();
                    self.part = InklingPart::Header;
                }
            }
        };
        let used = input.len() - rest.len();
        input.drain(..used);
        self.pending = input;
        sent
    }

    fn plain(&mut self, s: String) -> Option<InklingDelta> {
        if s.is_empty() {
            return None;
        }
        match self.part {
            InklingPart::Text => {
                self.has_text |= self.direct_text && !s.trim().is_empty();
                if self.stop.is_empty() {
                    return Some(InklingDelta::Text(s));
                }
                let (text, stopped) = self.stop.push(&s);
                self.stopped = stopped;
                return (!text.is_empty()).then_some(InklingDelta::Text(text));
            }
            InklingPart::Thinking => return Some(InklingDelta::Reasoning(s)),
            InklingPart::Header => self.name.push_str(&s),
            InklingPart::Call => self.json.push_str(&s),
        }
        None
    }

    fn complete_call(&mut self) {
        if matches!(self.part, InklingPart::Call) {
            self.calls.push((
                std::mem::take(&mut self.name),
                std::mem::take(&mut self.json),
            ));
        }
    }

    pub(crate) fn finish(
        mut self,
        tools: &[Value],
        id: u64,
        truncated: bool,
    ) -> Result<(Vec<InklingDelta>, Vec<ToolCall>, bool)> {
        let tail = std::mem::take(&mut self.pending);
        let mut output = Vec::new();
        if !self.stopped
            && let Some(delta) = self.plain(tail)
        {
            output.push(delta);
        }
        let rest = self.stop.finish();
        if !rest.is_empty() {
            output.push(InklingDelta::Text(rest));
        }
        // A token limit can cut the last call inside its JSON. Calls closed by
        // an end marker are still available.
        if !truncated {
            self.complete_call();
        }
        let mut calls = Vec::new();
        for (name, json) in self.calls {
            #[derive(Deserialize)]
            struct Invocation {
                name: String,
                #[serde(alias = "arguments")]
                args: Value,
            }
            if let Ok(args) = serde_json::from_str::<Invocation>(&json)
                && (name.trim().is_empty() || name.trim() == args.name)
                && let Ok(call) = checked_tool_call(args.name, args.args, tools, id, calls.len())
            {
                calls.push(call);
            }
        }
        Ok((output, calls, self.stopped))
    }
}

#[cfg(test)]
#[test]
fn inkling_direct_answer_ends_before_a_second_model_message() -> Result<()> {
    let mut stream = InklingStream::new(StopFilter::default(), true);
    let mut text = String::new();
    let mut collect = |delta| match delta {
        InklingDelta::Text(s) => {
            text.push_str(&s);
            true
        }
        InklingDelta::Reasoning(_) => panic!("reasoning after a direct answer"),
    };
    assert!(stream.push("echo echo<|end_mes", &mut collect));
    assert!(!stream.stopped());
    assert!(stream.push(
        "sage|><|message_model|><|content_thinking|>retry",
        &mut collect
    ));
    assert!(stream.stopped());
    assert!(stream.push("<|content_text|>echo echo", &mut collect));
    let (tail, calls, stopped) = stream.finish(&[], 1, false)?;
    assert!(tail.is_empty() && calls.is_empty() && stopped);
    assert_eq!(text, "echo echo");
    Ok(())
}

#[cfg(test)]
#[test]
fn inkling_stream_keeps_tool_and_thinking_chunks_out_of_visible_text() {
    let text = concat!(
        "<|message_model|><|content_thinking|>analysis<|end_message|>",
        "<|message_model|><|content_text|>Look up the color.<|end_message|>",
        "<|message_model|>find_color<|content_invoke_tool_json|>",
        "{\"name\":\"find_color\",\"arguments\":{\"object\":\"lemon\"},\"index\":0}<|end_message|>",
        "<|message_model|>find_color<|content_invoke_tool_json|>{<|end_message|>"
    );
    let specs = [
        serde_json::json!({"type":"function","function":{"name":"find_color","parameters":{
            "type":"object","properties":{"object":{"type":"string"}},"required":["object"]
        }}}),
    ];
    let mut stream = InklingStream::default();
    let mut visible = String::new();
    let mut reasoning = String::new();
    let mut send = |delta| {
        match delta {
            InklingDelta::Text(text) => visible.push_str(&text),
            InklingDelta::Reasoning(text) => {
                assert!(visible.is_empty());
                reasoning.push_str(&text);
            }
        }
        true
    };
    for c in text.as_bytes().chunks(3) {
        assert!(stream.push(std::str::from_utf8(c).unwrap(), &mut send));
    }
    let (tail, calls, stopped) = stream.finish(&specs, 7, false).unwrap();
    for delta in tail {
        send(delta);
    }
    assert!(!stopped);
    assert_eq!(visible, "Look up the color.");
    assert_eq!(reasoning, "analysis");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "find_color");
    assert_eq!(calls[0].function.arguments, "{\"object\":\"lemon\"}");
}

#[cfg(test)]
#[test]
fn inkling_length_limit_keeps_closed_calls_and_drops_the_partial_call() -> Result<()> {
    let tools = [serde_json::json!({"type":"function","function":{"name":"lookup"}})];
    let partial = "<|message_model|>lookup<|content_invoke_tool_json|>{\"name\":";
    let mut first = InklingStream::default();
    first.push(partial, |_| true);
    let (tail, calls, _) = first.finish(&tools, 1, true)?;
    assert!(tail.is_empty() && calls.is_empty());

    let mut second = InklingStream::default();
    second.push(
        "<|message_model|>lookup<|content_invoke_tool_json|>{\"name\":\"lookup\",\"args\":{}}<|end_message|>",
        |_| true,
    );
    second.push(partial, |_| true);
    let (tail, calls, _) = second.finish(&tools, 1, true)?;
    assert!(tail.is_empty());
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "lookup");
    Ok(())
}

#[cfg(test)]
#[test]
fn inkling_stops_match_visible_text_across_chunks() -> Result<()> {
    let specs = [serde_json::json!({
        "type":"function","function":{"name":"lookup","parameters":{
            "type":"object","properties":{"key":{"type":"string"}},"required":["key"]
        }}
    })];
    let mut stream = InklingStream::new(StopFilter::new(vec!["STOP".into()]), false);
    let mut visible = String::new();
    let mut reasoning = String::new();
    let mut send = |delta| {
        match delta {
            InklingDelta::Text(text) => visible.push_str(&text),
            InklingDelta::Reasoning(text) => reasoning.push_str(&text),
        }
        true
    };
    for piece in [
        "<|message_model|><|content_thinking|>keep STOP here<|end_message|>",
        "<|message_model|>lookup<|content_invoke_tool_json|>",
        "{\"name\":\"lookup\",\"args\":{\"key\":\"STOP\"}}<|end_message|>",
        "<|message_model|><|content_text|>answer ST",
    ] {
        assert!(stream.push(piece, &mut send));
        assert!(!stream.stopped());
    }
    assert!(stream.push("OP hidden tail<|end_message|>", &mut send));
    assert!(stream.stopped());
    let (tail, calls, stopped) = stream.finish(&specs, 1, false)?;
    assert!(stopped && tail.is_empty());
    assert_eq!(visible, "answer ");
    assert_eq!(reasoning, "keep STOP here");
    assert_eq!(calls[0].function.arguments, "{\"key\":\"STOP\"}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn inkling_literal_delimiter_does_not_hold_visible_text() {
        let mut stream = InklingStream::default();
        let mut text = String::new();
        for piece in ["value <|", "literal\u{03bb}"] {
            assert!(stream.push(piece, |delta| {
                let InklingDelta::Text(piece) = delta else {
                    panic!("unexpected reasoning");
                };
                text.push_str(&piece);
                true
            }));
        }
        assert_eq!(text, "value <|literal\u{03bb}");
        assert!(stream.pending.is_empty());
    }

    #[test]
    fn inkling_literal_delimiters_do_not_swallow_channel_markers_at_any_split() -> Result<()> {
        let text = concat!(
            "<|message_model|><|content_thinking|>reason <|literal\u{03bb}",
            "<|content_text|>answer <|unknown|><|end_message|>",
            "<|message_model|>lookup<|content_invoke_tool_json|>",
            "{\"name\":\"lookup\",\"args\":{\"key\":\"<|literal\"}}",
            "<|content_model_end_sampling|>"
        );
        let specs = [json!({"type":"function","function":{"name":"lookup"}})];
        for split in text.char_indices().map(|(i, _)| i).chain([text.len()]) {
            let mut stream = InklingStream::default();
            let (mut visible, mut reasoning) = (String::new(), String::new());
            let mut send = |delta| {
                match delta {
                    InklingDelta::Text(s) => visible.push_str(&s),
                    InklingDelta::Reasoning(s) => reasoning.push_str(&s),
                }
                true
            };
            assert!(stream.push(&text[..split], &mut send));
            assert!(stream.push(&text[split..], &mut send));
            let (tail, calls, stopped) = stream.finish(&specs, 2, false)?;
            for delta in tail {
                send(delta);
            }
            assert!(!stopped);
            assert_eq!(visible, "answer <|unknown|>");
            assert_eq!(reasoning, "reason <|literal\u{03bb}");
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].function.arguments, r#"{"key":"<|literal"}"#);
        }
        Ok(())
    }

    #[test]
    fn stop_across_tokens_keeps_utf8_and_releases_false_matches() {
        let mut s = StopFilter::new(vec!["停止!".into()]);
        assert_eq!(s.push("hello 停"), ("hello ".into(), false));
        assert_eq!(s.push("z 停止"), ("停z ".into(), false));
        assert_eq!(s.push("! trailing"), ("".into(), true));
        assert!(s.finish().is_empty());
    }

    #[test]
    fn tool_results_require_known_function_and_valid_arguments() {
        let tools = [json!({"type":"function","function":{"name":"read",
            "parameters":{"type":"object","properties":{"key":{"type":"string"}},"required":["key"],"additionalProperties":false}
        }})];
        let (_, valid) = parse_tools(
            r#"<tool_call>{"name":"read","arguments":{"key":"x"}}</tool_call>"#,
            &tools,
            2,
        )
        .unwrap();
        assert_eq!(valid[0].function.arguments, r#"{"key":"x"}"#);
        assert!(
            parse_tools(
                r#"<tool_call>{"name":"read","arguments":{"key":2}}</tool_call>"#,
                &tools,
                2
            )
            .is_err()
        );
        assert!(
            parse_tools(
                r#"<tool_call>{"name":"exec","arguments":{}}</tool_call>"#,
                &tools,
                2
            )
            .is_err()
        );
    }

    #[test]
    fn tool_stream_keeps_call_bytes_private_at_every_split() -> Result<()> {
        let tools = [json!({"type":"function","function":{"name":"read"}})];
        let raw_call = r#"<tool_call>{"name":"read","arguments":{"key":"x"}}</tool_call>"#;
        let text = format!("Ready\n\u{3000}{raw_call}\n{raw_call}");
        let (expected, calls) = parse_tools(&text, &tools, 4)?;
        for (split, _) in text.char_indices() {
            let mut stream = ToolStream::default();
            let mut visible = stream.push(&text[..split]);
            visible.push_str(&stream.push(&text[split..]));
            assert_eq!(visible, expected);
            let (rest, actual) = stream.finish(&tools, 4, ToolDialect::Json)?;
            assert!(rest.is_empty());
            assert_eq!(serde_json::to_value(actual)?, serde_json::to_value(&calls)?);
        }
        let mut stream = ToolStream::default();
        assert_eq!(stream.push("Ready\n<tool_"), "Ready");
        assert_eq!(stream.push("case>"), "\n<tool_case>");
        assert_eq!(stream.push(" \n<tool_"), "");
        let (tail, calls) = stream.finish(&tools, 4, ToolDialect::Json)?;
        assert_eq!(tail, " \n<tool_");
        assert!(calls.is_empty());

        let mut stream = ToolStream::default();
        assert_eq!(
            stream.push(&format!("Ready {raw_call}<tool_call>invalid")),
            "Ready"
        );
        let (tail, calls) = stream.finish(&tools, 4, ToolDialect::Json)?;
        assert!(tail.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "read");
        Ok(())
    }

    #[test]
    fn qwen_reasoning_end_can_cross_a_fragment_boundary() {
        let text = "Think <literally> before this</think>Answer.";
        for (split, _) in text.char_indices() {
            let mut filter = QwenThinking::default();
            let (mut thought, first_tail) = filter.push(&text[..split]);
            let tail = if let Some(tail) = first_tail {
                tail + &text[split..]
            } else {
                let (rest, tail) = filter.push(&text[split..]);
                thought.push_str(&rest);
                tail.unwrap()
            };
            assert_eq!(thought, "Think <literally> before this");
            assert_eq!(tail, "Answer.");
        }
    }

    #[test]
    fn qwen_tool_stream_uses_schema_types_for_xml_parameters() -> Result<()> {
        let tools = [json!({"type":"function","function":{"name":"read",
            "parameters":{"type":"object","properties":{
                "key":{"type":"string"},"count":{"type":"integer"},"exact":{"type":"boolean"}
            },"required":["key","count"],"additionalProperties":false}
        }})];
        let body = "<tool_call>\n<function=read>\n<parameter=key>\n001\n002\n</parameter>\n<parameter=count>\n3\n</parameter>\n<parameter=exact>\ntrue\n</parameter>\n</function>\n</tool_call>";
        let mut s = ToolStream::default();
        assert_eq!(s.push("Ready\n<tool"), "Ready");
        assert!(s.push(&body[5..]).is_empty());
        let (rest, calls) = s.finish(&tools, 7, ToolDialect::Qwen)?;
        assert!(rest.is_empty());
        let args: Value = serde_json::from_str(&calls[0].function.arguments)?;
        assert_eq!(args, json!({"key":"001\n002","count":3,"exact":true}));
        assert!(parse_tools(body, &tools, 7).is_err());
        assert!(
            parse_tools_dialect(
                &body.replace("count>", "unlisted>"),
                &tools,
                7,
                ToolDialect::Qwen
            )
            .is_err()
        );
        Ok(())
    }
}
