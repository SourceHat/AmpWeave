use crate::sha256;
use anyhow::{Context, Result, anyhow, ensure};
use minijinja::{Environment, context};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{fs, path::Path};
use tokenizers::Tokenizer;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Message {
    pub role: String,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn text(role: &str, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Some(content.into()),
            tool_calls: vec![],
            tool_call_id: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
}

pub fn tool_name(tool: &Value) -> Option<&str> {
    (tool.get("type")?.as_str()? == "function")
        .then(|| tool.get("function")?.get("name")?.as_str())
        .flatten()
}

pub fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

pub struct ChatTokenizer {
    tokenizer: Tokenizer,
    env: Environment<'static>,
    pub tokenizer_sha256: String,
    pub template_sha256: String,
}

impl ChatTokenizer {
    pub fn load(dir: &Path) -> Result<Self> {
        let raw = fs::read(dir.join("tokenizer.json")).context("read tokenizer.json")?;
        let config: Value = serde_json::from_slice(
            &fs::read(dir.join("tokenizer_config.json")).context("read tokenizer_config.json")?,
        )?;
        let template = match fs::read_to_string(dir.join("chat_template.jinja")) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => config["chat_template"]
                .as_str()
                .context("missing Qwen chat template")?
                .to_owned(),
            Err(e) => return Err(e.into()),
        };
        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", |value: minijinja::Value| {
            let mut bytes = Vec::new();
            let mut serializer = serde_json::Serializer::with_formatter(&mut bytes, PythonJson);
            value.serialize(&mut serializer).map_err(|err| {
                minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, err.to_string())
            })?;
            Ok::<_, minijinja::Error>(String::from_utf8(bytes).expect("JSON must be UTF-8"))
        });
        env.add_template_owned("chat", template.clone())?;
        let tokenizer = Tokenizer::from_bytes(&raw).map_err(|e| anyhow!("tokenizer: {e}"))?;
        Ok(Self {
            tokenizer,
            env,
            tokenizer_sha256: sha256(&raw),
            template_sha256: sha256(template.as_bytes()),
        })
    }

    pub fn render(&self, messages: &[Message], tools: &[Value]) -> Result<String> {
        ensure!(!messages.is_empty(), "messages must not be empty");
        let messages: Vec<_> = messages
            .iter()
            .map(|message| {
                json!({
                    "role": message.role, "content": message.content.as_deref().unwrap_or(""),
                    "tool_calls": message.tool_calls, "tool_call_id": message.tool_call_id,
                })
            })
            .collect();
        Ok(self.env.get_template("chat")?.render(context! {
            messages => messages, tools => tools,
            add_generation_prompt => true, enable_thinking => false,
        })?)
    }

    pub fn encode(&self, rendered: &str) -> Result<Vec<u32>> {
        Ok(self
            .tokenizer
            .encode_fast(rendered, false)
            .map_err(|err| anyhow!("tokenizer: {err}"))?
            .get_ids()
            .to_vec())
    }

    pub fn id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }

    pub fn decoder(&self) -> QwenDecodeStream<'_> {
        self.tokenizer.decode_stream(false)
    }
}

pub type QwenDecodeStream<'a> = tokenizers::tokenizer::DecodeStream<
    'a,
    tokenizers::models::ModelWrapper,
    tokenizers::normalizers::NormalizerWrapper,
    tokenizers::pre_tokenizers::PreTokenizerWrapper,
    tokenizers::processors::PostProcessorWrapper,
    tokenizers::decoders::DecoderWrapper,
>;

struct PythonJson;

impl serde_json::ser::Formatter for PythonJson {
    fn begin_array_value<W: std::io::Write + ?Sized>(
        &mut self,
        out: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if !first {
            out.write_all(b", ")?;
        }
        Ok(())
    }

    fn begin_object_key<W: std::io::Write + ?Sized>(
        &mut self,
        out: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        self.begin_array_value(out, first)
    }

    fn begin_object_value<W: std::io::Write + ?Sized>(
        &mut self,
        out: &mut W,
    ) -> std::io::Result<()> {
        out.write_all(b": ")
    }
}
