//! The released HY4 Flash chat delimiters.
pub const THINK_CLOSE: &str = "</think:opensource>";
pub const CALLS_OPEN: &str = "<tool_calls:opensource>";
pub const CALLS_CLOSE: &str = "</tool_calls:opensource>";
pub const CALL_OPEN: &str = "<tool_call:opensource>";
pub const CALL_CLOSE: &str = "</tool_call:opensource>";
pub const ARGUMENT_TAGS: [&str; 4] = [
    "<arg_key:opensource>",
    "</arg_key:opensource>",
    "<arg_value:opensource>",
    "</arg_value:opensource>",
];
