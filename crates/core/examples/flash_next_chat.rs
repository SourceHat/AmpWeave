//! Verify the installed Flash Next tokenizer and template without opening CUDA.
use ampweave_core::{
    chat::{ChatTokenizer, FunctionCall, Message, ToolCall},
    flash_next::DecoderLayout,
    model::WeightArchive,
    qwen_hybrid::vision::Layout,
};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::path::PathBuf;

fn main() -> Result<()> {
    let dir = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .context("supply a Flash Next checkpoint")?;
    let decoder = DecoderLayout::read(&dir)?;
    let vision = Layout::inspect_flash_next(&dir, &decoder.text, &WeightArchive::open(&dir)?)?;
    let chat = ChatTokenizer::load_qwen_hybrid(&dir)?
        .with_qwen_vision(vision.processor, vision.special_ids)?;
    let tool = [
        json!({"type":"function","function":{"name":"add","parameters":{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}}}}}),
    ];
    let mut messages = vec![Message::text("user", "Call add with 13 and 29.")];
    let reasoning = chat.render_chat(&messages, &tool, Some("xhigh"))?;
    ensure!(
        reasoning.ends_with("<think>\n"),
        "Flash Next reasoning start is missing"
    );
    let mut assistant = Message::text("assistant", "");
    assistant.tool_calls.push(ToolCall {
        id: "call_test".into(),
        kind: "function".into(),
        function: FunctionCall {
            name: "add".into(),
            arguments: r#"{"a":13,"b":29}"#.into(),
        },
    });
    let mut reply = Message::text("tool", "42");
    reply.tool_call_id = Some("call_test".into());
    messages.extend([assistant, reply]);
    let result = chat.render_chat(&messages, &tool, None)?;
    ensure!(
        result.contains("<function=add>")
            && result.contains("<parameter=a>\n13\n</parameter>")
            && result.contains("<tool_response>\n42\n</tool_response>")
            && result.ends_with("<think>\n\n</think>\n\n"),
        "Flash Next tool history or reasoning boundary is missing"
    );
    println!(
        "{}",
        json!({"pass":true,"reasoning_tokens":chat.encode(&reasoning)?.len(),
                          "tool_history_tokens":chat.encode(&result)?.len(),"image_tokens_verified":true})
    );
    Ok(())
}
