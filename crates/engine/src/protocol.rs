use anyhow::{Context, Result, bail, ensure};
use meshify_core::chat::{FunctionCall, Message, ToolCall, tool_name, valid_name};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeSet;

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Stop {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamOptions {
    include_usage: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TemplateKwargs {
    enable_thinking: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(default)]
    tools: Vec<Value>,
    tool_choice: Option<String>,
    max_tokens: Option<u32>,
    max_completion_tokens: Option<u32>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    seed: Option<i64>,
    n: Option<u32>,
    stop: Option<Stop>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
    chat_template_kwargs: Option<TemplateKwargs>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompletionRequest {
    pub model: String,
    pub prompt: String,
    max_tokens: Option<u32>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    seed: Option<i64>,
    n: Option<u32>,
    stop: Option<Stop>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
}

pub struct Options {
    pub max_output: u32,
    pub temperature: f64,
    pub top_p: f64,
    pub seed: Option<i64>,
    pub stops: Vec<String>,
    pub tools: Vec<Value>,
    pub stream: bool,
    pub usage: bool,
}

impl Options {
    #[allow(clippy::too_many_arguments)]
    fn new(
        max_output: u32,
        temperature: Option<f64>,
        top_p: Option<f64>,
        seed: Option<i64>,
        n: Option<u32>,
        stop: Option<Stop>,
        stream: bool,
        usage: Option<StreamOptions>,
        tools: Vec<Value>,
    ) -> Result<Self> {
        let temperature = temperature.unwrap_or(0.);
        let top_p = top_p.unwrap_or(1.);
        ensure!(
            n.unwrap_or(1) == 1 && (1..=32768).contains(&max_output),
            "unsupported n or output cap"
        );
        ensure!(
            (0. ..=2.).contains(&temperature) && top_p > 0. && top_p <= 1.,
            "invalid temperature or top_p"
        );
        let stops = match stop {
            None => vec![],
            Some(Stop::One(s)) => vec![s],
            Some(Stop::Many(s)) => s,
        };
        ensure!(
            stops.len() <= 4 && stops.iter().all(|s| !s.is_empty() && s.len() <= 256),
            "invalid stop strings"
        );
        ensure!(
            stream || usage.is_none(),
            "stream_options requires stream=true"
        );
        Ok(Self {
            max_output,
            temperature,
            top_p,
            seed,
            stops,
            tools,
            stream,
            usage: usage.is_some_and(|o| o.include_usage),
        })
    }
}

impl ChatRequest {
    pub fn checked(self) -> Result<(Vec<Message>, Options)> {
        ensure!(
            self.chat_template_kwargs.is_none_or(|x| !x.enable_thinking),
            "enable_thinking=true is unsupported"
        );
        if let (Some(a), Some(b)) = (self.max_tokens, self.max_completion_tokens) {
            ensure!(a == b, "output cap aliases disagree");
        }
        ensure!(
            (1..=1024).contains(&self.messages.len()),
            "invalid message count"
        );
        let mut previous_calls = BTreeSet::new();
        for (i, m) in self.messages.iter().enumerate() {
            match m.role.as_str() {
                "system" if i == 0 => ensure!(m.content.is_some(), "system content is required"),
                "user" => ensure!(m.content.is_some(), "user content is required"),
                "assistant" => {
                    ensure!(
                        m.content.is_some() || !m.tool_calls.is_empty(),
                        "assistant content or calls are required"
                    );
                    for call in &m.tool_calls {
                        ensure!(
                            call.kind == "function"
                                && valid_name(&call.function.name)
                                && !call.id.is_empty()
                                && previous_calls.insert(call.id.as_str())
                                && serde_json::from_str::<Value>(&call.function.arguments)
                                    .is_ok_and(|v| v.is_object()),
                            "invalid tool call in assistant history"
                        );
                    }
                }
                "tool" => ensure!(
                    m.content.is_some()
                        && m.tool_call_id
                            .as_deref()
                            .is_some_and(|id| previous_calls.remove(id)),
                    "unmatched tool response"
                ),
                _ => bail!("unsupported message role or position"),
            }
            ensure!(
                (m.role == "assistant" || m.tool_calls.is_empty())
                    && (m.role == "tool" || m.tool_call_id.is_none()),
                "unexpected message field"
            );
        }
        ensure!(
            self.messages.iter().any(|m| m.role == "user"),
            "at least one user turn is required"
        );
        let tools = match self.tool_choice.as_deref() {
            None | Some("auto") => self.tools,
            Some("none") => vec![],
            _ => bail!("tool_choice supports auto or none"),
        };
        let mut names = BTreeSet::new();
        ensure!(tools.len() <= 64, "too many function definitions");
        for tool in &tools {
            let name = tool_name(tool)
                .filter(|name| valid_name(name))
                .context("invalid function definition")?;
            ensure!(names.insert(name), "duplicate function name");
            let p = &tool["function"]["parameters"];
            ensure!(
                p.is_null() || p.is_object(),
                "function parameters must be an object schema"
            );
        }
        Ok((
            self.messages,
            Options::new(
                self.max_completion_tokens
                    .or(self.max_tokens)
                    .unwrap_or(256),
                self.temperature,
                self.top_p,
                self.seed,
                self.n,
                self.stop,
                self.stream,
                self.stream_options,
                tools,
            )?,
        ))
    }
}

impl CompletionRequest {
    pub fn checked(self) -> Result<(String, Options)> {
        ensure!(!self.prompt.is_empty(), "prompt is empty");
        Ok((
            self.prompt,
            Options::new(
                self.max_tokens.unwrap_or(256),
                self.temperature,
                self.top_p,
                self.seed,
                self.n,
                self.stop,
                self.stream,
                self.stream_options,
                vec![],
            )?,
        ))
    }
}

pub struct StopFilter {
    stops: Vec<String>,
    pending: String,
}

impl StopFilter {
    pub fn new(stops: Vec<String>) -> Self {
        Self {
            stops,
            pending: String::new(),
        }
    }

    pub fn push(&mut self, piece: &str) -> (String, bool) {
        self.pending.push_str(piece);
        if let Some(stop) = self.stops.iter().filter_map(|s| self.pending.find(s)).min() {
            self.pending.truncate(stop);
            return (std::mem::take(&mut self.pending), true);
        }
        let hold = self
            .stops
            .iter()
            .flat_map(|s| s.char_indices().skip(1).map(|(end, _)| &s[..end]))
            .filter(|prefix| self.pending.ends_with(prefix))
            .map(str::len)
            .max()
            .unwrap_or(0);
        let keep = self.pending.split_off(self.pending.len() - hold);
        (std::mem::replace(&mut self.pending, keep), false)
    }

    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

const TOOL_OPEN: &str = "<tool_call>";

#[derive(Default)]
pub(crate) struct ToolStream {
    pending: String,
    space: usize,
    raw_calls: Option<String>,
}

impl ToolStream {
    pub(crate) fn push(&mut self, piece: &str) -> String {
        if let Some(raw) = &mut self.raw_calls {
            raw.push_str(piece);
            return String::new();
        }
        self.pending.push_str(piece);
        // Previously held text is whitespace followed by a possible opening tag.
        let tail = &self.pending[self.space..];
        if let Some(offset) = tail.find(TOOL_OPEN) {
            let at = self.space + offset;
            self.raw_calls = Some(self.pending.split_off(at));
            self.pending.truncate(self.pending.trim_end().len());
            return std::mem::take(&mut self.pending);
        }
        let tag = (1..TOOL_OPEN.len())
            .rev()
            .find(|&n| tail.ends_with(&TOOL_OPEN[..n]))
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

    pub(crate) fn finish(self, tools: &[Value], id: u64) -> Result<(String, Vec<ToolCall>)> {
        match self.raw_calls {
            Some(raw) => parse_tools(&raw, tools, id),
            None => Ok((self.pending, vec![])),
        }
    }
}

pub fn parse_tools(
    text: &str,
    tools: &[Value],
    request_id: u64,
) -> Result<(String, Vec<ToolCall>)> {
    let Some((visible, mut rest)) = text.split_once(TOOL_OPEN) else {
        return Ok((text.to_owned(), vec![]));
    };
    let mut calls = Vec::new();
    loop {
        let (raw, tail) = rest
            .split_once("</tool_call>")
            .context("incomplete tool call")?;
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Raw {
            name: String,
            arguments: Value,
        }
        let raw: Raw = serde_json::from_str(raw)?;
        let definition = tools
            .iter()
            .find(|t| tool_name(t) == Some(raw.name.as_str()))
            .context("unlisted tool call")?;
        let args = raw
            .arguments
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
        calls.push(ToolCall {
            id: format!("call_{request_id}_{}", calls.len()),
            kind: "function".into(),
            function: FunctionCall {
                name: raw.name,
                arguments: serde_json::to_string(&raw.arguments)?,
            },
        });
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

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
            let (rest, actual) = stream.finish(&tools, 4)?;
            assert!(rest.is_empty());
            assert_eq!(serde_json::to_value(actual)?, serde_json::to_value(&calls)?);
        }
        let mut stream = ToolStream::default();
        assert_eq!(stream.push("Ready\n<tool_"), "Ready");
        assert_eq!(stream.push("case>"), "\n<tool_case>");
        assert_eq!(stream.push(" \n<tool_"), "");
        let (tail, calls) = stream.finish(&tools, 4)?;
        assert_eq!(tail, " \n<tool_");
        assert!(calls.is_empty());

        let mut stream = ToolStream::default();
        assert_eq!(stream.push("Ready <tool_call>invalid"), "Ready");
        assert!(stream.finish(&tools, 4).is_err());
        Ok(())
    }
}
