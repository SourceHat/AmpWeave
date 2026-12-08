//! CPU-only chat and tool-template checks against a local GLM5 checkpoint.
use ampweave_core::chat::{ChatTokenizer, FunctionCall, Message, ToolCall};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::path::PathBuf;

fn main() -> Result<()> {
    let dir = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .context("supply a GLM5 model directory")?;
    let chat = ChatTokenizer::load_glm5(&dir)?;
    let tools = [json!({"type":"function","function":{
        "name":"add_numbers","description":"Add two integers. \u{00E9}",
        "parameters":{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}}}
    }})];
    let mut messages = vec![Message::text("user", "Call add_numbers.")];
    let prompt = chat.render_chat(&messages, &tools, Some("high"))?;
    ensure!(
        prompt.contains("add_numbers") && prompt.ends_with("<think>"),
        "GLM5 tool text or reasoning prefix is missing"
    );
    let initial_tokens = chat.encode(&prompt)?.len();
    let mut assistant = Message::text("assistant", "");
    assistant.tool_calls.push(ToolCall {
        id: "call_test".into(),
        kind: "function".into(),
        function: FunctionCall {
            name: "add_numbers".into(),
            arguments: r#"{"a":219,"b":542}"#.into(),
        },
    });
    let mut reply = Message::text("tool", "761");
    reply.tool_call_id = Some("call_test".into());
    messages.extend([assistant, reply]);
    let prompt = chat.render_chat(&messages, &tools, None)?;
    ensure!(
        prompt.contains("<arg_key>a</arg_key><arg_value>219</arg_value>")
            && prompt.contains("<tool_response>761</tool_response>")
            && prompt.ends_with("<think></think>"),
        "GLM5 tool history is missing typed arguments, results or the reasoning boundary"
    );
    println!(
        "{}",
        json!({"pass":true,"initial_tokens":initial_tokens,"history_tokens":chat.encode(&prompt)?.len()})
    );
    Ok(())
}
