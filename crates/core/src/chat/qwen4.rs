//! Qwen4 tool replay policy adapted from the supplied NInfer template (Apache-2.0).
use super::Message;
use serde_json::Value;

pub(super) const REPLAY_HINT: &str = "The same tool operation has already returned results in this turn. Use the latest result. Do not repeat that exact operation unless a new prerequisite has changed. Continue with a different useful action or report the blocker.";

fn pending(text: &str) -> bool {
    let compact: String = text
        .chars()
        .take(2048)
        .filter(|c| !c.is_ascii_whitespace())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    compact.contains("\"done\":false")
        || compact.contains("workisstillinprogress")
        || [
            "running",
            "in_progress",
            "inprogress",
            "pending",
            "queued",
            "processing",
        ]
        .iter()
        .any(|state| {
            ["status", "state"]
                .iter()
                .any(|key| compact.contains(&format!("\"{key}\":\"{state}\"")))
        })
}

/// Match operations, not changing result wrappers (timestamps, command IDs).
/// Each completed result must belong to its own adjacent single call.
pub(super) fn repeated_operation(messages: &[Message]) -> bool {
    if messages.len() < 4 {
        return false;
    }
    let tail = &messages[messages.len() - 4..];
    let mut previous = None;
    for pair in tail.chunks_exact(2) {
        let (assistant, result) = (&pair[0], &pair[1]);
        let [call] = assistant.tool_calls.as_slice() else {
            return false;
        };
        if assistant.role != "assistant"
            || result.role != "tool"
            || call.id.is_empty()
            || result.tool_call_id.as_ref() != Some(&call.id)
            || call.function.name.is_empty()
            || call.kind != "function"
            || result.content.is_none()
        {
            return false;
        }
        let Ok(Value::Object(args)) = serde_json::from_str(&call.function.arguments) else {
            return false;
        };
        let operation = (&call.function.name, args);
        if previous.as_ref().is_some_and(|p| *p != operation) {
            return false;
        }
        previous = Some(operation);
    }
    if pending(tail[3].content.as_deref().unwrap_or_default()) {
        return false;
    }
    true
}

/// Detect a model that is spending its turn repeating the same reasoning.
/// Keep this narrow: only adjacent assistant reasoning segments are compared,
/// and short/prompt-like text is ignored.
pub(super) fn repeated_reasoning(messages: &[Message]) -> bool {
    let mut assistant = messages
        .iter()
        .rev()
        .filter(|m| m.role == "assistant")
        .take(2);
    let Some(a) = assistant.next() else {
        return false;
    };
    let Some(b) = assistant.next() else {
        return false;
    };
    let (Some(left), Some(right)) = (&a.reasoning_content, &b.reasoning_content) else {
        return false;
    };
    left.len() >= 96 && right.len() >= 96 && left == right
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::{FunctionCall, ToolCall};

    fn history() -> Vec<Message> {
        let mut messages = vec![Message::text("user", "Inspect the inventory.")];
        for i in 0..3 {
            let id = format!("call_{i}");
            let mut call = Message::text("assistant", "");
            call.tool_calls.push(ToolCall {
                id: id.clone(),
                kind: "function".into(),
                function: FunctionCall {
                    name: "list_files".into(),
                    arguments: if i == 1 {
                        r#"{"depth": 2, "dir": "."}"#
                    } else {
                        r#"{"dir":".","depth":2}"#
                    }
                    .into(),
                },
            });
            let mut result = Message::text("tool", format!("Task {i} returned 12 files."));
            result.tool_call_id = Some(id);
            messages.extend([call, result]);
        }
        messages
    }

    #[test]
    fn steers_after_two_adjacent_completed_single_calls() {
        let h = history();
        assert!(repeated_operation(&h[..5]));
        assert!(repeated_operation(&h));
        assert!(!repeated_operation(&h[..3]));
        let mut changed = h.clone();
        changed[3].tool_calls[0].function.arguments = r#"{"depth":3,"dir":"."}"#.into();
        assert!(!repeated_operation(&changed));
        changed = h.clone();
        changed[3].tool_calls[0].function.name = "count_files".into();
        assert!(!repeated_operation(&changed));
        changed = h.clone();
        changed[2].tool_call_id = Some("call_2".into());
        assert!(!repeated_operation(&changed[..5]));
        changed = h.clone();
        changed[5].tool_calls.push(h[1].tool_calls[0].clone());
        assert!(!repeated_operation(&changed));
        changed = h.clone();
        changed.insert(5, Message::text("user", "Check again."));
        assert!(!repeated_operation(&changed));
        changed = h.clone();
        changed[5].tool_calls[0].function.arguments = "{".into();
        assert!(!repeated_operation(&changed));
    }

    #[test]
    fn repeated_reasoning_requires_long_identical_segments() {
        let mut a = Message::text("assistant", "");
        a.reasoning_content = Some("x".repeat(96));
        let mut b = Message::text("assistant", "");
        b.reasoning_content = Some("x".repeat(96));
        assert!(repeated_reasoning(&[a.clone(), b.clone()]));
        b.reasoning_content = Some("y".repeat(96));
        assert!(!repeated_reasoning(&[a, b]));
    }

    #[test]
    fn allows_polling_even_with_wrapped_results() {
        let mut h = history();
        for result in [
            "Run 3:\n{ \"state\": \"IN_PROGRESS\" }",
            "{\"done\": false}",
            "{\"status\":\"pending\"}",
            "Work is still in progress",
            "{\"status\":\"processing\"}",
            "{\"state\":\"running\"}",
            "{\"status\":\"queued\"}",
            "{\"state\":\"inprogress\"}",
        ] {
            h.last_mut().unwrap().content = Some(result.into());
            assert!(!repeated_operation(&h));
        }
    }
}
