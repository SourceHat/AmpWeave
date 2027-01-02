use crate::ampweave::{Inkling, vision::Vision};
use crate::sha256;
use anyhow::{Context, Result, anyhow, ensure};
use minijinja::{Environment, context, value::Kwargs};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::HashMap, fs, path::Path};
use tokenizers::tokenizer::PreTokenizer;
use tokenizers::{
    AddedToken, SplitDelimiterBehavior, Tokenizer,
    models::bpe::{BPE, Vocab},
    pre_tokenizers::{
        byte_level::ByteLevel,
        sequence::Sequence,
        split::{Split, SplitPattern},
    },
    tokenizer::{DecoderWrapper, OffsetReferential, OffsetType, PreTokenizedString},
};

pub mod deepseek41;
pub mod hy4;
mod qwen4;
mod text_boundaries;
mod text_decoder;
pub use text_boundaries::TextBoundaries;
use text_decoder::BytePieces;
pub use text_decoder::TextDecoder;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Message {
    pub role: String,
    #[serde(default, deserialize_with = "read_content")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(
        default,
        deserialize_with = "read_calls",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn text(role: &str, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: vec![],
            tool_call_id: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FunctionCall {
    pub name: String,
    #[serde(default = "empty_arguments", deserialize_with = "read_arguments")]
    pub arguments: String,
}

fn read_content<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> std::result::Result<Option<String>, D::Error> {
    match Value::deserialize(de)? {
        Value::Null => Ok(None),
        Value::String(text) => Ok(Some(text)),
        Value::Array(parts) => {
            let mut text = String::new();
            for part in parts {
                let part = text_part(&part).ok_or_else(|| {
                    serde::de::Error::custom("this model accepts only text content")
                })?;
                text.push_str(part);
            }
            Ok(Some(text))
        }
        _ => Err(serde::de::Error::custom("expected text or content parts")),
    }
}

pub fn text_part(part: &Value) -> Option<&str> {
    part.as_str().or_else(|| {
        matches!(
            part["type"].as_str(),
            Some("text" | "input_text" | "output_text")
        )
        .then(|| part["text"].as_str())
        .flatten()
    })
}

fn read_calls<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> std::result::Result<Vec<ToolCall>, D::Error> {
    Ok(Option::<Vec<ToolCall>>::deserialize(de)?.unwrap_or_default())
}

fn empty_arguments() -> String {
    "{}".into()
}

fn read_arguments<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> std::result::Result<String, D::Error> {
    match Value::deserialize(de)? {
        Value::String(text) => Ok(text),
        Value::Null => Ok(empty_arguments()),
        args => Ok(args.to_string()),
    }
}

pub fn tool_name(tool: &Value) -> Option<&str> {
    (tool.get("type")?.as_str()? == "function")
        .then(|| tool.get("function")?.get("name")?.as_str())
        .flatten()
}

pub fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChatStyle {
    Default,
    Inkling,
    QwenHybrid,
    Qwen4,
    Glm5,
    Mimo,
    Deepseek41,
    Deepseek41_1214,
    Hy4,
    Mistral5,
}

struct TekkenTokenizer {
    vocab: HashMap<String, u32>,
    special_count: u32,
}

// Tekken splits case boundaries and groups numbers from the right. First
// isolate digit runs; a lookahead per digit would be quadratic on long inputs.
fn tekken_split() -> Result<Split> {
    let pattern = concat!(
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|",
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|",
        r"\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    );
    Split::new(
        SplitPattern::Regex(pattern.to_owned()),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(|e| anyhow!("Mistral pre-tokenizer: {e}"))
}

impl TekkenTokenizer {
    fn piece(&self, encoded: &str) -> Vec<u32> {
        // The ByteLevel pre-tokenizer has already applied GPT-2 byte mapping.
        // Applying it again would turn each leading-space marker into a new
        // multi-byte symbol and inflate every prompt by one token per word.
        let mut symbols = encoded.chars().map(|c| c.to_string()).collect::<Vec<_>>();
        loop {
            let mut best = None;
            for i in 0..symbols.len().saturating_sub(1) {
                let merged = format!("{}{}", symbols[i], symbols[i + 1]);
                if let Some(&id) = self.vocab.get(&merged)
                    && id >= self.special_count
                    && best.is_none_or(|(_, rank)| id < rank)
                {
                    best = Some((i, id));
                }
            }
            let Some((i, _)) = best else { break };
            let merged = format!("{}{}", symbols[i], symbols[i + 1]);
            symbols[i] = merged;
            symbols.remove(i + 1);
        }
        symbols
            .into_iter()
            .filter_map(|symbol| self.vocab.get(&symbol).copied())
            .collect()
    }

    fn plain(&self, tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
        let mut pre = PreTokenizedString::from(text.to_owned());
        if let Some(pretok) = tokenizer.get_pre_tokenizer() {
            pretok
                .pre_tokenize(&mut pre)
                .map_err(|e| anyhow!("Mistral pre-tokenizer: {e}"))?;
        }
        let mut ids = Vec::new();
        for (piece, (start, end), _) in
            pre.get_splits(OffsetReferential::Original, OffsetType::Byte)
        {
            let original = &text[start..end];
            if !original.starts_with(char::is_numeric) {
                ids.extend(self.piece(piece));
                continue;
            }
            // ByteLevel maps each UTF-8 byte to one symbol, including for
            // non-ASCII numbers. Split only between complete code points.
            let mut digits = original.chars();
            let mut remaining = digits.clone().count();
            let mut symbols = piece.chars();
            while remaining > 0 {
                let width = (remaining - 1) % 3 + 1;
                let bytes: usize = digits.by_ref().take(width).map(char::len_utf8).sum();
                let group = symbols.by_ref().take(bytes).collect::<String>();
                ids.extend(self.piece(&group));
                remaining -= width;
            }
        }
        Ok(ids)
    }

    fn encode(&self, tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        let mut cursor = 0usize;
        while cursor < text.len() {
            let Some(rel) = text[cursor..].find(['[', '<']) else {
                ids.extend(self.plain(tokenizer, &text[cursor..])?);
                break;
            };
            let start = cursor + rel;
            let close = if text.as_bytes()[start] == b'[' {
                ']'
            } else {
                '>'
            };
            let Some(end_rel) = text[start..].find(close) else {
                ids.extend(self.plain(tokenizer, &text[cursor..])?);
                break;
            };
            let end = start + end_rel + 1;
            let marker = &text[start..end];
            if let Some(&id) = self
                .vocab
                .get(marker)
                .filter(|&&id| id < self.special_count)
            {
                ids.extend(self.plain(tokenizer, &text[cursor..start])?);
                ids.push(id);
                cursor = end;
            } else {
                ids.extend(self.plain(tokenizer, &text[cursor..start + 1])?);
                cursor = start + 1;
            }
        }
        Ok(ids)
    }
}

pub struct ChatTokenizer {
    tokenizer: Tokenizer,
    tekken: Option<TekkenTokenizer>,
    literal_tokenizer: Option<Tokenizer>,
    text_boundaries: TextBoundaries,
    byte_pieces: Option<BytePieces>,
    env: Environment<'static>,
    pub tokenizer_sha256: String,
    pub template_sha256: String,
    style: ChatStyle,
    vision: Option<Vision>,
    pub cpu_vision: Option<crate::vision_cpu::Encoder>,
    reasoning_vision: Option<ReasoningVision>,
}

const QWEN_IMAGE: [&str; 3] = ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"];
const GLM5_IMAGE: [&str; 3] = ["<|begin_of_image|>", "<|image|>", "<|end_of_image|>"];

pub enum ReasoningVision {
    DeepSeek1214,
    Mistral5,
    Qwen(crate::qwen_hybrid::vision::Processor, u32),
    Glm5(crate::glm5::vision::Processor, u32),
}

impl ReasoningVision {
    pub fn tag(&self) -> &'static str {
        match self {
            Self::DeepSeek1214 => crate::vision_cpu::deepseek::IMAGE_TAG,
            Self::Mistral5 => "[IMG]",
            Self::Qwen(..) => "<|vision_start|><|image_pad|><|vision_end|>",
            Self::Glm5(..) => "<|begin_of_image|><|image|><|end_of_image|>",
        }
    }

    pub fn marker(&self) -> u32 {
        match self {
            Self::DeepSeek1214 => crate::vision_cpu::deepseek::IMAGE_ID,
            Self::Mistral5 => crate::vision_cpu::mistral5::IMAGE,
            Self::Qwen(_, marker) | Self::Glm5(_, marker) => *marker,
        }
    }

    pub fn plan(&self, uri: &str) -> Result<crate::ampweave::vision::PlannedImage<'_>> {
        match self {
            Self::DeepSeek1214 => crate::vision_cpu::deepseek::plan(uri),
            Self::Mistral5 => crate::vision_cpu::mistral5::plan(uri),
            Self::Qwen(processor, _) => processor.plan(uri),
            Self::Glm5(processor, _) => processor.plan(uri),
        }
    }

    pub fn inlined(
        &self,
        url: &str,
        remaining: usize,
    ) -> Result<crate::ampweave::vision::ImageInput> {
        match self {
            Self::DeepSeek1214 => crate::vision_cpu::deepseek::inlined(url, remaining),
            Self::Mistral5 => crate::vision_cpu::mistral5::inlined(url, remaining),
            Self::Qwen(processor, _) => processor.inlined(url, remaining),
            Self::Glm5(processor, _) => processor.inlined(url, remaining),
        }
    }
}

impl ChatTokenizer {
    pub fn load(dir: &Path) -> Result<Self> {
        Self::load_inner(dir, ChatStyle::Default, None)
    }

    pub fn load_inkling(dir: &Path) -> Result<Self> {
        Self::load_inner(dir, ChatStyle::Inkling, None)
    }

    pub fn load_qwen_hybrid(dir: &Path) -> Result<Self> {
        Self::load_inner(dir, ChatStyle::QwenHybrid, None)
    }

    pub fn load_qwen4(dir: &Path) -> Result<Self> {
        Self::load_inner(dir, ChatStyle::Qwen4, None)
    }

    pub fn load_glm5(dir: &Path) -> Result<Self> {
        Self::load_inner(dir, ChatStyle::Glm5, None)
    }

    pub fn load_mimo(dir: &Path) -> Result<Self> {
        Self::load_inner(dir, ChatStyle::Mimo, None)
    }

    pub fn load_deepseek41(dir: &Path) -> Result<Self> {
        Self::load_inner(dir, ChatStyle::Deepseek41, None)
    }

    pub fn load_deepseek41_1214(dir: &Path) -> Result<Self> {
        Self::load_inner(dir, ChatStyle::Deepseek41_1214, None)
    }

    pub fn load_hy4(dir: &Path) -> Result<Self> {
        Self::load_inner(dir, ChatStyle::Hy4, None)
    }

    pub fn load_mistral5(dir: &Path) -> Result<Self> {
        Self::load_inner(dir, ChatStyle::Mistral5, None)
    }

    /// Build the Mistral tokenizer directly from GGUF's embedded vocabulary.
    /// This keeps a native deployment independent of a Python tokenizer package.
    pub fn load_mistral5_gguf(archive: &crate::gguf::Archive) -> Result<Self> {
        ensure!(
            archive.string("tokenizer.ggml.pre")?.as_deref() == Some("tekken"),
            "expected Tekken tokenizer"
        );
        let words = archive.strings("tokenizer.ggml.tokens")?;
        let merges = archive
            .strings("tokenizer.ggml.merges")?
            .into_iter()
            .map(|line| {
                let (a, b) = line.split_once(' ').context("invalid Mistral BPE merge")?;
                Ok((a.to_owned(), b.to_owned()))
            })
            .collect::<Result<Vec<_>>>()?;
        let vocab: Vocab = words
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        ensure!(
            vocab.len() == words.len(),
            "duplicate Mistral vocabulary entry"
        );
        let model = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .build()
            .map_err(|e| anyhow!("Mistral BPE: {e}"))?;
        let mut tokenizer = Tokenizer::new(model);
        let split = tekken_split()?;
        tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![
            split.into(),
            ByteLevel::new(false, false, false).into(),
        ])));
        // Tekken stores GPT-2 byte-level symbols in the GGUF vocabulary. The
        // decoder must reverse that mapping or generated bytes surface as
        // literal `Ġ`/UTF-8 escape text in API responses.
        tokenizer.with_decoder(Some(DecoderWrapper::ByteLevel(ByteLevel::default())));
        let controls = [
            "[INST]",
            "[/INST]",
            "[SYSTEM_PROMPT]",
            "[/SYSTEM_PROMPT]",
            "[THINK]",
            "[/THINK]",
            "[TOOL_CALLS]",
            "[TOOL_RESULTS]",
            "[/TOOL_RESULTS]",
        ]
        .into_iter()
        .filter(|t| words.iter().any(|word| word == t))
        .map(|t| AddedToken::from(t, true))
        .collect::<Vec<_>>();
        tokenizer.add_special_tokens(&controls);
        let mut env = Environment::new();
        env.add_function(
            "raise_exception",
            |message: String| -> std::result::Result<String, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    message,
                ))
            },
        );
        env.add_filter("tojson", python_json);
        env.add_template_owned("chat", MISTRAL5_TEMPLATE.to_owned())?;
        let raw = serde_json::to_vec(&(words.clone(), archive.strings("tokenizer.ggml.merges")?))?;
        Ok(Self {
            text_boundaries: TextBoundaries::detect(&tokenizer, &raw),
            byte_pieces: BytePieces::load(&tokenizer),
            tokenizer,
            tekken: Some(TekkenTokenizer {
                vocab: words
                    .iter()
                    .enumerate()
                    .map(|(id, token)| (token.clone(), id as u32))
                    .collect(),
                special_count: archive
                    .unsigned("tokenizer.ggml.tekken_special_count")?
                    .unwrap_or(1000),
            }),
            literal_tokenizer: None,
            env,
            tokenizer_sha256: sha256(&raw),
            template_sha256: sha256(MISTRAL5_TEMPLATE.as_bytes()),
            style: ChatStyle::Mistral5,
            reasoning_vision: None,
            cpu_vision: None,
            vision: None,
        })
    }

    pub fn load_inkling_gguf(dir: &Path, archive: &crate::gguf::Archive) -> Result<Self> {
        Self::load_inner(dir, ChatStyle::Inkling, Some(archive))
    }

    pub fn with_inkling_vision(
        mut self,
        vision: Vision,
        encoder: crate::vision_cpu::Encoder,
    ) -> Result<Self> {
        ensure!(
            self.style == ChatStyle::Inkling
                && self.id(crate::ampweave::vision::IMAGE_TOKEN).is_some(),
            "expected the Inkling image placeholder"
        );
        self.vision = Some(vision);
        self.cpu_vision = Some(encoder);
        Ok(self)
    }

    pub fn is_qwen_hybrid(&self) -> bool {
        matches!(self.style, ChatStyle::QwenHybrid | ChatStyle::Qwen4)
    }

    pub fn is_qwen4(&self) -> bool {
        self.style == ChatStyle::Qwen4
    }

    pub fn is_glm5(&self) -> bool {
        self.style == ChatStyle::Glm5
    }

    pub fn is_deepseek41(&self) -> bool {
        matches!(
            self.style,
            ChatStyle::Deepseek41 | ChatStyle::Deepseek41_1214
        )
    }

    pub fn is_deepseek41_1214(&self) -> bool {
        self.style == ChatStyle::Deepseek41_1214
    }

    pub fn is_mistral5(&self) -> bool {
        self.style == ChatStyle::Mistral5
    }

    pub fn is_hy4(&self) -> bool {
        self.style == ChatStyle::Hy4
    }

    pub fn uses_reasoning_chat(&self) -> bool {
        matches!(
            self.style,
            ChatStyle::QwenHybrid
                | ChatStyle::Qwen4
                | ChatStyle::Glm5
                | ChatStyle::Mimo
                | ChatStyle::Deepseek41
                | ChatStyle::Deepseek41_1214
                | ChatStyle::Hy4
                | ChatStyle::Mistral5
        )
    }

    pub fn with_mistral5_vision(mut self, encoder: crate::vision_cpu::Encoder) -> Result<Self> {
        use crate::vision_cpu::mistral5::{BREAK, END, IMAGE};
        ensure!(
            self.is_mistral5() && self.encode("[IMG][IMG_BREAK][IMG_END]")? == [IMAGE, BREAK, END],
            "expected Mistral 5 image control tokens"
        );
        self.reasoning_vision = Some(ReasoningVision::Mistral5);
        self.cpu_vision = Some(encoder);
        Ok(self)
    }

    pub fn with_deepseek_vision(mut self, encoder: crate::vision_cpu::Encoder) -> Result<Self> {
        let processor = ReasoningVision::DeepSeek1214;
        ensure!(
            self.is_deepseek41_1214() && self.id(processor.tag()) == Some(processor.marker()),
            "DeepSeek vision requires the 1214 image token"
        );
        self.reasoning_vision = Some(processor);
        self.cpu_vision = Some(encoder);
        Ok(self)
    }

    pub fn with_qwen_vision(
        mut self,
        processor: crate::qwen_hybrid::vision::Processor,
        ids: [u32; 3],
    ) -> Result<Self> {
        ensure!(
            matches!(
                self.style,
                ChatStyle::QwenHybrid | ChatStyle::Qwen4 | ChatStyle::Mimo
            ) && self.encode(&QWEN_IMAGE.concat())? == ids,
            "vision token IDs differ from the tokenizer"
        );
        self.reasoning_vision = Some(ReasoningVision::Qwen(processor, ids[1]));
        Ok(self)
    }

    pub fn with_glm5_vision(
        mut self,
        processor: crate::glm5::vision::Processor,
        ids: [u32; 3],
    ) -> Result<Self> {
        ensure!(
            self.is_glm5() && self.encode(&GLM5_IMAGE.concat())? == ids,
            "vision token IDs differ from the GLM5 tokenizer"
        );
        self.reasoning_vision = Some(ReasoningVision::Glm5(processor, ids[1]));
        Ok(self)
    }

    pub fn reasoning_vision(&self) -> Option<&ReasoningVision> {
        self.reasoning_vision.as_ref()
    }

    pub fn is_inkling(&self) -> bool {
        self.style == ChatStyle::Inkling
    }

    fn load_inner(
        dir: &Path,
        style: ChatStyle,
        gguf: Option<&crate::gguf::Archive>,
    ) -> Result<Self> {
        let raw = fs::read(dir.join("tokenizer.json")).context("read tokenizer.json")?;
        let config: Value = serde_json::from_slice(
            &fs::read(dir.join("tokenizer_config.json")).context("read tokenizer_config.json")?,
        )?;
        let template = if matches!(style, ChatStyle::Deepseek41 | ChatStyle::Deepseek41_1214) {
            None
        } else {
            Some(match fs::read_to_string(dir.join("chat_template.jinja")) {
                Ok(text) => text,
                Err(e)
                    if e.kind() == std::io::ErrorKind::NotFound && style == ChatStyle::Mistral5 =>
                {
                    MISTRAL5_TEMPLATE.to_owned()
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => config["chat_template"]
                    .as_str()
                    .context("missing chat template")?
                    .to_owned(),
                Err(e) => return Err(e.into()),
            })
        };
        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", python_json);
        if style != ChatStyle::Default {
            env.add_function(
                "raise_exception",
                |message: String| -> std::result::Result<String, minijinja::Error> {
                    Err(minijinja::Error::new(
                        minijinja::ErrorKind::InvalidOperation,
                        message,
                    ))
                },
            );
        }
        if let Some(template) = &template {
            let render_template = if style == ChatStyle::Inkling {
                // The markers describe training spans and do not emit prompt bytes.
                env.add_filter("tojson", inkling_json);
                template
                    .replace("{%- generation -%}", "")
                    .replace("{%- endgeneration -%}", "")
            } else if style == ChatStyle::Qwen4 {
                // Keep Jinja's whitespace trimming; the tags only mark training spans.
                template
                    .replace("{%- generation -%}", "{#- generation -#}")
                    .replace("{%- endgeneration -%}", "{#- endgeneration -#}")
            } else {
                template.clone()
            };
            env.add_template_owned("chat", render_template)?;
        }
        let tokenizer = Tokenizer::from_bytes(&raw).map_err(|e| anyhow!("tokenizer: {e}"))?;
        let literal_tokenizer = if style == ChatStyle::Deepseek41_1214 {
            let mut spec: Value = serde_json::from_slice(&raw)?;
            spec["added_tokens"] = json!([]);
            spec["padding"] = Value::Null;
            spec["truncation"] = Value::Null;
            Some(
                Tokenizer::from_bytes(serde_json::to_vec(&spec)?)
                    .map_err(|e| anyhow!("literal tokenizer: {e}"))?,
            )
        } else {
            None
        };
        if let Some(archive) = gguf {
            ensure!(
                archive.string("tokenizer.ggml.model")?.as_deref() == Some("gpt2")
                    && archive.string("tokenizer.ggml.pre")?.as_deref() == Some("inkling2")
                    && archive.string("tokenizer.chat_template")?.as_deref() == template.as_deref(),
                "GGUF tokenizer or chat template does not match the Inkling tokenizer directory"
            );
            let tokens = archive.strings("tokenizer.ggml.tokens")?;
            ensure!(
                tokens.len()
                    == archive
                        .unsigned("inkling2_loop.vocab_size_unpadded")?
                        .context("missing GGUF vocabulary size")? as usize
                    && tokens
                        .iter()
                        .enumerate()
                        .all(|(i, token)| tokenizer.token_to_id(token) == Some(i as u32)),
                "GGUF token IDs differ from the Inkling tokenizer"
            );
            let merges = archive.strings("tokenizer.ggml.merges")?;
            let json: Value = serde_json::from_slice(&raw)?;
            let source = json["model"]["merges"]
                .as_array()
                .context("missing Inkling BPE merges")?;
            ensure!(
                source.len() == merges.len()
                    && source.iter().zip(&merges).all(|(a, b)| {
                        a.as_str() == Some(b.as_str())
                            || a.as_array().is_some_and(|p| {
                                p.len() == 2
                                    && b.split_once(' ').is_some_and(|(l, r)| {
                                        p[0].as_str() == Some(l) && p[1].as_str() == Some(r)
                                    })
                            })
                    }),
                "GGUF merge rules differ from the Inkling tokenizer"
            );
        }
        Ok(Self {
            text_boundaries: TextBoundaries::detect(&tokenizer, &raw),
            byte_pieces: BytePieces::load(&tokenizer),
            tokenizer,
            tekken: None,
            literal_tokenizer,
            env,
            tokenizer_sha256: sha256(&raw),
            template_sha256: sha256(
                template
                    .as_deref()
                    .map(str::as_bytes)
                    .unwrap_or(include_bytes!("chat/deepseek41.rs")),
            ),
            style,
            reasoning_vision: None,
            cpu_vision: None,
            vision: if style == ChatStyle::Inkling && gguf.is_none() {
                Inkling::read(dir)?.vision_config
            } else {
                None
            },
        })
    }

    pub fn render(&self, messages: &[Message], tools: &[Value]) -> Result<String> {
        self.render_chat(messages, tools, None)
    }

    pub fn render_chat(
        &self,
        messages: &[Message],
        tools: &[Value],
        qwen_effort: Option<&str>,
    ) -> Result<String> {
        ensure!(!messages.is_empty(), "messages must not be empty");
        if self.is_deepseek41() {
            return Ok(deepseek41::render(
                messages,
                tools,
                qwen_effort,
                self.is_deepseek41_1214(),
            )?
            .text);
        }
        let replay_hint = self.is_qwen4()
            && (qwen4::repeated_operation(messages) || qwen4::repeated_reasoning(messages));
        let mut messages: Vec<_> = messages
            .iter()
            .map(|message| {
                let mut wire = json!({
                    "role": message.role, "content": message.content.as_deref().unwrap_or(""),
                    "tool_calls": message.tool_calls, "tool_call_id": message.tool_call_id,
                });
                if let Some(reasoning) = &message.reasoning_content {
                    wire["reasoning_content"] = json!(reasoning);
                }
                wire
            })
            .collect();
        if replay_hint {
            messages.push(json!({"role": "system", "content": qwen4::REPLAY_HINT}));
        }
        if self.is_inkling() {
            return self.render_inkling(&mut messages, tools, &json!("none"));
        }
        let template = self.env.get_template("chat")?;
        if self.style == ChatStyle::Mistral5 {
            structured_arguments(&mut messages);
            return Ok(template.render(context! {
                messages => messages,
                tools => tools,
                add_generation_prompt => true,
                reasoning_effort => qwen_effort.unwrap_or("none"),
            })?);
        }
        if self.uses_reasoning_chat() {
            structured_arguments(&mut messages);
            let effort = if self.is_qwen4() {
                match qwen_effort {
                    None | Some("off" | "none" | "no_think") => "off",
                    Some("minimal" | "low") => "low",
                    Some("medium" | "high") => "high",
                    _ => "xhigh",
                }
            } else if self.is_hy4() {
                let effort = qwen_effort.unwrap_or("no_think");
                ensure!(
                    matches!(effort, "no_think" | "high" | "max"),
                    "invalid HY4 reasoning effort"
                );
                effort
            } else {
                qwen_effort.unwrap_or("xhigh")
            };
            let mut text = template.render(context! {
                messages => messages, tools => tools,
                add_generation_prompt => true,
                enable_thinking => qwen_effort.is_some() && effort != "off",
                reasoning_effort => effort,
                // Keep prior reasoning so resumed turns render the same reusable prefix.
                clear_thinking => false,
            })?;
            // The GLM template always opens the reasoning span, even when
            // clients want visible output directly.
            if self.is_glm5() && qwen_effort.is_none() && text.ends_with("<think>") {
                text.push_str("</think>");
            }
            return Ok(text);
        }
        Ok(template.render(context! {
            messages => messages, tools => tools,
            add_generation_prompt => true, enable_thinking => false,
            clear_thinking => false,
        })?)
    }

    pub fn vision(&self) -> Option<&Vision> {
        self.vision.as_ref()
    }

    pub fn render_inkling(
        &self,
        messages: &mut [Value],
        tools: &[Value],
        effort: &Value,
    ) -> Result<String> {
        ensure!(
            self.is_inkling() && !messages.is_empty(),
            "expected Inkling chat messages"
        );
        // Inkling has one instruction role. Use it in place to keep old prefix pages reusable.
        for message in messages.iter_mut() {
            if message["role"] == "developer" {
                message["role"] = json!("system");
            }
        }
        structured_arguments(messages);
        Ok(self.env.get_template("chat")?.render(context! {
            messages => messages, tools => tools, add_generation_prompt => true, reasoning_effort => effort,
        })?)
    }

    pub fn encode(&self, rendered: &str) -> Result<Vec<u32>> {
        if let Some(tekken) = &self.tekken {
            return tekken.encode(&self.tokenizer, rendered);
        }
        Ok(self
            .tokenizer
            .encode_fast(rendered, false)
            .map_err(|err| anyhow!("tokenizer: {err}"))?
            .get_ids()
            .to_vec())
    }

    /// Only ordinary text belongs to a cross-tokenizer suffix. Tekken reserves
    /// its low IDs for control symbols even if they are absent from AddedTokens.
    pub fn is_control_token(&self, id: u32) -> bool {
        if let Some(tekken) = &self.tekken {
            return id < tekken.special_count;
        }
        self.tokenizer
            .get_added_tokens_decoder()
            .get(&id)
            .is_some_and(|t| t.special)
    }

    pub fn decode_text(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(ids, false)
            .map_err(|err| anyhow!("tokenizer decode: {err}"))
    }

    pub fn encode_deepseek41_1214(
        &self,
        messages: &[Message],
        tools: &[Value],
        effort: Option<&str>,
    ) -> Result<(String, Vec<u32>)> {
        self.encode_deepseek41_parts(messages, tools, effort, false)
    }

    pub fn encode_deepseek41_parts(
        &self,
        messages: &[Message],
        tools: &[Value],
        effort: Option<&str>,
        images: bool,
    ) -> Result<(String, Vec<u32>)> {
        let literal = self
            .literal_tokenizer
            .as_ref()
            .context("expected the DeepSeek 1214 tokenizer")?;
        let prompt = deepseek41::render(messages, tools, effort, true)?;
        let mut ids = Vec::new();
        let mut cursor = 0;
        let append_literal = |ids: &mut Vec<_>, text: &str| -> Result<()> {
            if !text.is_empty() {
                ids.extend_from_slice(
                    literal
                        .encode_fast(text, false)
                        .map_err(|e| anyhow!("literal tokenizer: {e}"))?
                        .get_ids(),
                );
            }
            Ok(())
        };
        let append = |ids: &mut Vec<_>, text: &str| -> Result<()> {
            if !images {
                return append_literal(ids, text);
            }
            let vision = self
                .reasoning_vision()
                .context("missing DeepSeek vision processor")?;
            for (index, part) in text.split(vision.tag()).enumerate() {
                if index > 0 {
                    ids.push(vision.marker());
                }
                append_literal(ids, part)?;
            }
            Ok(())
        };
        for (start, token) in prompt.controls {
            append(&mut ids, &prompt.text[cursor..start])?;
            ids.push(
                self.id(token)
                    .context("missing DeepSeek 1214 control token")?,
            );
            cursor = start + token.len();
        }
        append(&mut ids, &prompt.text[cursor..])?;
        Ok((prompt.text, ids))
    }

    pub fn text_boundaries(&self) -> &TextBoundaries {
        &self.text_boundaries
    }

    pub fn id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }

    pub fn decoder(&self) -> TextDecoder<'_> {
        TextDecoder::new(&self.tokenizer, self.byte_pieces.as_ref())
    }
}

const MISTRAL5_TEMPLATE: &str = r#"<s>
{%- for message in messages if message.role in ('system', 'developer') -%}
{%- if loop.first %}[SYSTEM_PROMPT]{% else %}{{ "\n\n" }}{% endif -%}
{{- message.content -}}
{%- if loop.last %}[/SYSTEM_PROMPT]{% endif -%}
{%- endfor -%}
{%- if tools %}[AVAILABLE_TOOLS]{{ tools | tojson }}[/AVAILABLE_TOOLS]{% endif -%}
{%- if reasoning_effort != 'none' %}[MODEL_SETTINGS]{"reasoning_effort": "{{ reasoning_effort }}"}[/MODEL_SETTINGS]{% endif -%}
{%- for message in messages -%}
{%- if message.role == 'user' %}[INST]{{ message.content }}[/INST]
{%- elif message.role == 'assistant' -%}
{%- if message.reasoning_content %}[THINK]{{ message.reasoning_content }}[/THINK]{% endif -%}
{{- message.content -}}
{%- for call in message.tool_calls %}[TOOL_CALLS]{{ call.function.name }}[ARGS]{{ call.function.arguments | tojson }}{% endfor -%}
</s>
{%- elif message.role == 'tool' %}[TOOL_RESULTS]{{ message.content }}[/TOOL_RESULTS]
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt %}[THINK]{% if reasoning_effort == 'none' %}[/THINK]{% endif %}{% endif -%}"#;

fn structured_arguments(messages: &mut [Value]) {
    for m in messages {
        if let Some(calls) = m["tool_calls"].as_array_mut() {
            for call in calls {
                let arg = &mut call["function"]["arguments"];
                if let Some(s) = arg.as_str() {
                    *arg = serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.to_owned()));
                }
                if arg.is_null() {
                    *arg = json!({});
                } else if !arg.is_object() {
                    // A historical call can be incomplete after the client's output limit.
                    *arg = json!({"arguments": std::mem::take(arg)});
                }
            }
        }
    }
}

fn inkling_json(v: minijinja::Value, kw: Kwargs) -> std::result::Result<String, minijinja::Error> {
    let sort = kw.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    let _separators = kw.get::<Option<minijinja::Value>>("separators")?;
    kw.assert_all_used()?;
    let convert = |e: serde_json::Error| {
        minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string())
    };
    let mut v = serde_json::to_value(v).map_err(convert)?;
    if sort {
        v.sort_all_objects();
    }
    serde_json::to_string(&v).map_err(convert)
}

fn python_json(
    value: minijinja::Value,
    kw: Kwargs,
) -> std::result::Result<String, minijinja::Error> {
    let ascii_only = kw.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false);
    kw.assert_all_used()?;
    let mut bytes = Vec::new();
    let mut serializer =
        serde_json::Serializer::with_formatter(&mut bytes, PythonJson { ascii_only });
    value.serialize(&mut serializer).map_err(|err| {
        minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, err.to_string())
    })?;
    Ok(String::from_utf8(bytes).expect("JSON must be UTF-8"))
}

struct PythonJson {
    ascii_only: bool,
}

impl serde_json::ser::Formatter for PythonJson {
    fn write_string_fragment<W: std::io::Write + ?Sized>(
        &mut self,
        out: &mut W,
        value: &str,
    ) -> std::io::Result<()> {
        if !self.ascii_only || value.is_ascii() {
            return out.write_all(value.as_bytes());
        }
        let mut offset = 0;
        for (i, c) in value.char_indices().filter(|(_, c)| !c.is_ascii()) {
            out.write_all(&value.as_bytes()[offset..i])?;
            for word in c.encode_utf16(&mut [0; 2]) {
                write!(out, "\\u{word:04x}")?;
            }
            offset = i + c.len_utf8();
        }
        out.write_all(&value.as_bytes()[offset..])
    }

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

#[cfg(test)]
mod reasoning_history_tests {
    use super::{ChatTokenizer, Message};
    use std::path::PathBuf;

    #[test]
    fn tekken_groups_numbers_from_the_right_and_splits_case_boundaries() -> anyhow::Result<()> {
        use super::*;
        let mut tokenizer = Tokenizer::new(BPE::default());
        tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![
            tekken_split()?.into(),
            ByteLevel::new(false, false, false).into(),
        ])));
        let vocab = [
            "1", "2", "3", "4", "5", "6", "7", "12", "23", "45", "56", "67", "123", "234", "456",
            "567", "1234", "A", "b", "C", "d", "Ab", "Cd", "AbCd",
        ]
        .into_iter()
        .enumerate()
        .map(|(i, t)| (t.to_owned(), 1000 + i as u32))
        .collect();
        let tekken = TekkenTokenizer {
            vocab,
            special_count: 1000,
        };
        let tokens = |s| tekken.plain(&tokenizer, s);
        let id = |t: &str| tekken.vocab[t];
        assert_eq!(tokens("1234")?, [id("1"), id("234")]);
        assert_eq!(tokens("1234567")?, [id("1"), id("234"), id("567")]);
        assert_eq!(tokens("AbCd")?, [id("Ab"), id("Cd")]);
        Ok(())
    }

    #[test]
    fn mistral_formats_system_tools_and_continuation_in_tekken_order() -> anyhow::Result<()> {
        let mut env = minijinja::Environment::new();
        env.add_filter("tojson", super::python_json);
        let template = env.template_from_str(super::MISTRAL5_TEMPLATE)?;
        // Omitting the span lets the model start thinking even in visible-only mode.
        let visible = template.render(minijinja::context! {
            messages => serde_json::json!([{"role":"user","content":"check"}]),
            reasoning_effort => "none", add_generation_prompt => true,
        })?;
        assert_eq!(visible, "<s>[INST]check[/INST][THINK][/THINK]");
        let text = template.render(minijinja::context! {
            messages => serde_json::json!([
                {"role":"system","content":"sys"},
                {"role":"user","content":"check"},
                {"role":"assistant","reasoning_content":"plan","content":"",
                 "tool_calls":[{"function":{"name":"lookup","arguments":{"id":3}}}]},
                {"role":"tool","content":"found"}
            ]),
            tools => serde_json::json!([{"type":"function","function":{"name":"lookup"}}]),
            reasoning_effort => "low", add_generation_prompt => true,
        })?;
        assert!(text.starts_with("<s>[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT][AVAILABLE_TOOLS]"));
        assert!(
            text.ends_with(concat!(
                r#"[/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]"#,
                r#"[INST]check[/INST][THINK]plan[/THINK][TOOL_CALLS]lookup[ARGS]{"id": 3}"#,
                "</s>[TOOL_RESULTS]found[/TOOL_RESULTS][THINK]"
            )),
            "{text}"
        );
        Ok(())
    }

    #[test]
    fn glm_keeps_prior_reasoning_in_the_rendered_history() -> anyhow::Result<()> {
        let Some(model_dir) = std::env::var_os("AMPWEAVE_GLM5_TEST_MODEL").map(PathBuf::from)
        else {
            return Ok(());
        };
        if !model_dir.is_dir() {
            return Ok(());
        }
        let tokenizer = ChatTokenizer::load_glm5(&model_dir)?;
        let messages = [
            Message {
                role: "assistant".into(),
                content: Some("answer".into()),
                reasoning_content: Some("earlier reasoning".into()),
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            Message::text("user", "continue"),
        ];
        let rendered = tokenizer.render_chat(&messages, &[], None)?;
        assert!(rendered.contains("<think>earlier reasoning</think>"));
        Ok(())
    }
}
