//! DeepSeek V4.1 chat wire format.
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
use super::{Message, PythonJson};
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use serde_json::Value;
use std::fmt::Write;

pub const BOS: &str = "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>";
pub const EOS: &str = "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>";
const SYSTEM: &str = "<\u{ff5c}System\u{ff5c}>";
const USER: &str = "<\u{ff5c}User\u{ff5c}>";
const ASSISTANT: &str = "<\u{ff5c}Assistant\u{ff5c}>";
const DSML: &str = "\u{ff5c}DSML\u{ff5c}";
pub const CALLS_OPEN: &str = "<\u{ff5c}DSML\u{ff5c} calls>";
pub const CALLS_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c} calls>";
pub const INVOKE_OPEN: &str = "<\u{ff5c}DSML\u{ff5c} invoke name=\"";
pub const INVOKE_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c} invoke>";
pub const PARAM_OPEN: &str = "<\u{ff5c}DSML\u{ff5c} parameter name=\"";
pub const PARAM_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c} parameter>";

enum Turn<'a> {
    Message(&'a Message),
    User(Vec<&'a Message>),
}

impl Turn<'_> {
    fn role(&self) -> &str {
        match self {
            Self::Message(m) => &m.role,
            Self::User(_) => "user",
        }
    }
}

fn last_instruction(turns: &[Turn<'_>]) -> Option<usize> {
    turns
        .iter()
        .enumerate()
        .rfind(|(i, t)| {
            matches!(t.role(), "user" | "developer") || (*i > 0 && t.role() == "system")
        })
        .map(|(i, _)| i)
}

fn json(v: &Value) -> Result<String> {
    let mut bytes = Vec::new();
    v.serialize(&mut serde_json::Serializer::with_formatter(
        &mut bytes,
        PythonJson { ascii_only: false },
    ))?;
    Ok(String::from_utf8(bytes)?)
}

pub(super) fn render(
    messages: &[Message],
    tools: &[Value],
    effort: Option<&str>,
) -> Result<String> {
    ensure!(!messages.is_empty(), "messages must not be empty");
    let mut turns = Vec::new();
    let tool_system = Message::text("system", "");
    if !tools.is_empty() && !messages.iter().any(|m| m.role == "system") {
        turns.push(Turn::Message(&tool_system));
    }
    for m in messages {
        match m.role.as_str() {
            "user" | "tool" => match turns.last_mut() {
                Some(Turn::User(parts)) => parts.push(m),
                _ => turns.push(Turn::User(vec![m])),
            },
            "system" | "assistant" | "developer" => turns.push(Turn::Message(m)),
            _ => bail!("unsupported DeepSeek message role"),
        }
    }
    let thinking = effort.is_some();
    let keep_reasoning = !tools.is_empty();
    if thinking && !keep_reasoning {
        let tail = last_instruction(&turns);
        let mut index = 0;
        turns.retain(|t| {
            let keep = t.role() != "developer" || tail.is_some_and(|tail| index >= tail);
            index += 1;
            keep
        });
    }
    let tail = last_instruction(&turns);
    let mut out = BOS.to_owned();
    let mut first_system = true;
    let mut previous_calls: &[super::ToolCall] = &[];
    if let Some(effort) = effort {
        let budget = match effort {
            "low" => 50,
            "medium" | "high" | "xhigh" => 75,
            "max" => 100,
            n => n
                .parse::<u8>()
                .ok()
                .filter(|x| (1..=100).contains(x))
                .context("invalid DeepSeek reasoning effort")?,
        };
        out.push_str(SYSTEM);
        write!(
            out,
            "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n",
        )?;
    }
    for (index, turn) in turns.iter().enumerate() {
        match turn {
            Turn::User(parts) => {
                out.push_str(USER);
                let mut results = parts
                    .iter()
                    .copied()
                    .filter(|m| m.role == "tool")
                    .collect::<Vec<_>>();
                results.sort_by_key(|m| {
                    previous_calls
                        .iter()
                        .position(|call| Some(call.id.as_str()) == m.tool_call_id.as_deref())
                        .unwrap_or(0)
                });
                let mut results = results.into_iter();
                for (i, part) in parts.iter().enumerate() {
                    if i != 0 {
                        out.push_str("\n\n");
                    }
                    if part.role == "tool" {
                        let m = results.next().expect("one result per tool message");
                        write!(
                            out,
                            "<tool_result>{}</tool_result>",
                            m.content.as_deref().unwrap_or("")
                        )?;
                    } else {
                        out.push_str(part.content.as_deref().unwrap_or(""));
                    }
                }
            }
            Turn::Message(m) => {
                let text = m.content.as_deref().unwrap_or("");
                match m.role.as_str() {
                    "system" => {
                        if !thinking || index > 0 {
                            out.push_str(SYSTEM);
                        }
                        out.push_str(text);
                        if first_system && !tools.is_empty() {
                            out.push_str("\n\n");
                            append_tools(&mut out, tools)?;
                        }
                        first_system = false;
                    }
                    "developer" => {
                        ensure!(!text.is_empty(), "DeepSeek developer content is required");
                        out.push_str(USER);
                        out.push_str(text);
                    }
                    "assistant" => {
                        if thinking && (keep_reasoning || tail.is_none_or(|i| index > i)) {
                            out.push_str(m.reasoning_content.as_deref().unwrap_or(""));
                            out.push_str("</think>");
                        }
                        out.push_str(text);
                        if !m.tool_calls.is_empty() {
                            append_calls(&mut out, &m.tool_calls)?;
                            previous_calls = &m.tool_calls;
                        }
                        out.push_str(EOS);
                    }
                    _ => unreachable!("roles were validated"),
                }
            }
        }
        let role = turn.role();
        if (matches!(role, "user" | "developer") || (index > 0 && role == "system"))
            && turns.get(index + 1).is_none_or(|t| t.role() == "assistant")
        {
            out.push_str(ASSISTANT);
            out.push_str(
                if thinking && (keep_reasoning || tail.is_none_or(|i| index >= i)) {
                    "<think>"
                } else {
                    "</think>"
                },
            );
        }
    }
    Ok(out)
}

fn append_calls(out: &mut String, calls: &[super::ToolCall]) -> Result<()> {
    write!(out, "\n\n{CALLS_OPEN}")?;
    for call in calls {
        let name = &call.function.name;
        ensure!(super::valid_name(name), "invalid DeepSeek function name");
        writeln!(out, "\n{INVOKE_OPEN}{name}\">")?;
        let arguments: Value = serde_json::from_str(&call.function.arguments)?;
        let arguments = arguments
            .as_object()
            .context("DeepSeek tool arguments must be an object")?;
        for (i, (key, value)) in arguments.iter().enumerate() {
            ensure!(
                !key.is_empty() && !key.contains('"'),
                "invalid DeepSeek argument name"
            );
            if i != 0 {
                out.push('\n');
            }
            match value.as_str() {
                Some(s) => write!(out, "{PARAM_OPEN}{key}\" string=\"true\">{s}{PARAM_CLOSE}")?,
                None => write!(
                    out,
                    "{PARAM_OPEN}{key}\" string=\"false\">{}{PARAM_CLOSE}",
                    json(value)?
                )?,
            }
        }
        write!(out, "\n{INVOKE_CLOSE}")?;
    }
    write!(out, "\n{CALLS_CLOSE}")?;
    Ok(())
}

fn append_tools(out: &mut String, tools: &[Value]) -> Result<()> {
    let tool_schemas = tools
        .iter()
        .map(|tool| {
            super::tool_name(tool).context("invalid DeepSeek tool")?;
            json(&tool["function"])
        })
        .collect::<Result<Vec<_>>>()?
        .join("\n");
    write!(
        out,
        r#"## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "{CALLS_OPEN}" block like the following:

{CALLS_OPEN}
<{DSML} invoke name="$TOOL_NAME">
<{DSML} parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{DSML} parameter>
...
{INVOKE_CLOSE}
<{DSML} invoke name="$TOOL_NAME2">
...
{INVOKE_CLOSE}
{CALLS_CLOSE}

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

{tool_schemas}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
"#
    )?;
    Ok(())
}
