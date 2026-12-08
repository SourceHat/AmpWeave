use super::{Archive, Contract, Layout};
use anyhow::{Context, Result, bail, ensure};
use minijinja::{Environment, context};
use serde_json::{Map, Value, json};
use std::ops::Range;
use tokenizers::{
    AddedToken, SplitDelimiterBehavior, Tokenizer,
    models::bpe::{BPE, Vocab},
    pre_tokenizers::{
        byte_level::ByteLevel,
        sequence::Sequence,
        split::{Split, SplitPattern},
    },
};

const MARKER: &str = "<<clef:";
const SEP: &str = "<<clef:sep>>";
const QUESTION: &str = "<<clef:question>>";
const OPTION: &str = "<<clef:option>>";
const QWEN35_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
enum Kind {
    Noul,
    Choice,
    Score,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Self::Noul => "noul",
            Self::Choice => "choice",
            Self::Score => "score",
        }
    }

    fn ordinal_contract(self) -> &'static str {
        match self {
            Self::Noul => "boolean",
            Self::Choice => "enum",
            Self::Score => "ordinal",
        }
    }
}

struct Question {
    id: String,
    kind: Kind,
    instructions: Value,
    options: Vec<(String, Value)>,
}

pub struct Prompt {
    pub tokens: Vec<u32>,
    pub questions: Vec<(usize, Range<usize>)>,
    pub options: Vec<(usize, Range<usize>)>,
    fields: Vec<Question>,
}

pub struct SystemOne {
    tokenizer: Tokenizer,
    template: Environment<'static>,
    contract: Contract,
    temperatures: [[Option<f64>; 5]; 3],
}

impl SystemOne {
    pub fn load(archive: &Archive, layout: &Layout) -> Result<Self> {
        let words = archive.strings("tokenizer.ggml.tokens")?;
        ensure!(
            words.len() == layout.text.vocab_size,
            "Clef vocabulary size mismatch"
        );
        let types = archive.fixed_array::<4>("tokenizer.ggml.token_type", 5, words.len())?;
        let merges = archive
            .strings("tokenizer.ggml.merges")?
            .into_iter()
            .map(|line| {
                let (a, b) = line.split_once(' ').context("invalid Clef BPE merge")?;
                ensure!(
                    !a.is_empty() && !b.is_empty() && !b.contains(' '),
                    "invalid Clef BPE merge"
                );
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
            "duplicate Clef vocabulary entry"
        );
        let model = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .build()
            .map_err(|e| anyhow::anyhow!("Clef BPE: {e}"))?;
        let mut tokenizer = Tokenizer::new(model);
        let split = Split::new(
            SplitPattern::Regex(QWEN35_SPLIT.to_owned()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(|e| anyhow::anyhow!("Clef token split: {e}"))?;
        tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![
            split.into(),
            ByteLevel::new(false, false, false).into(),
        ])));
        // The GGUF reference recognizes both control and user-defined tokens.
        let control = words
            .iter()
            .zip(types)
            .filter_map(|(t, ty)| {
                matches!(i32::from_le_bytes(ty), 3 | 4).then(|| AddedToken::from(t.clone(), true))
            })
            .collect::<Vec<_>>();
        tokenizer.add_special_tokens(&control);
        let source = archive
            .string("tokenizer.chat_template.systemone")?
            .context("missing SystemOne template")?;
        let mut template = Environment::new();
        template.add_filter(
            "tojson",
            |value: minijinja::Value, args: minijinja::value::Kwargs| {
                let _: Option<Vec<String>> = args.get("separators")?;
                args.assert_all_used()?;
                serde_json::to_string(&value).map_err(|e| {
                    minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string())
                })
            },
        );
        template.add_template_owned("systemone", source)?;
        let mut temperatures = [[None; 5]; 3];
        for kind in [Kind::Noul, Kind::Choice, Kind::Score] {
            for (i, bucket) in ["", ".2", ".3_5", ".6_10", ".11"].iter().enumerate() {
                let name = format!("clef.decision.temperature.{}{bucket}", kind.name());
                if let Some(v) = archive.float(&name)? {
                    ensure!(v.is_finite() && v > 0.0, "invalid SystemOne temperature");
                    temperatures[kind as usize][i] = Some(v.into());
                }
            }
        }
        Ok(Self {
            tokenizer,
            template,
            contract: layout.contract,
            temperatures,
        })
    }

    pub fn prepare(&self, request: &Value, context_limit: usize) -> Result<Prompt> {
        let (state, fields) = parse(self.contract, request)?;
        let opaque = self.contract == Contract::SourceHatRlcd;
        let questions = fields.iter().enumerate().map(|(i, field)| {
            let options = field.options.iter().enumerate().map(|(j, (key, description))| json!({
                "description": description,
                "key": if opaque && field.kind == Kind::Choice { format!("c{j:03}") } else { key.clone() },
            })).collect::<Vec<_>>();
            json!({
                "id": if opaque { format!("f{i:03}") } else { field.id.clone() },
                "instructions": field.instructions,
                "options": options,
                "type": field.kind.name(),
            })
        }).collect::<Vec<_>>();
        let rendered = self
            .template
            .get_template("systemone")?
            .render(context! {
                state => clean(state),
                questions => clean(json!(questions)),
                images => Vec::<String>::new(),
                sep => SEP,
                mark_question => QUESTION,
                mark_option => OPTION,
            })
            .map_err(|_| anyhow::anyhow!("SystemOne template rejected the request"))?;
        let mut prompt = Prompt {
            tokens: Vec::new(),
            questions: Vec::new(),
            options: Vec::new(),
            fields,
        };
        let mut in_field = None;
        for piece in rendered.split(SEP).filter(|p| !p.is_empty()) {
            let question = piece.strip_prefix(QUESTION);
            let option = piece.strip_prefix(OPTION);
            let encoding = self
                .tokenizer
                .encode(question.or(option).unwrap_or(piece), false)
                .map_err(|_| anyhow::anyhow!("SystemOne tokenization failed"))?;
            let start = prompt.tokens.len();
            prompt.tokens.extend_from_slice(encoding.get_ids());
            let end = prompt.tokens.len();
            ensure!(
                end <= context_limit,
                "SystemOne request exceeds the configured context"
            );
            if question.is_some() {
                ensure!(start < end, "empty SystemOne instructions");
                let i = prompt.questions.len();
                let field = prompt
                    .fields
                    .get(i)
                    .context("unexpected SystemOne instruction span")?;
                prompt.questions.push((field.kind as usize, start..end));
                in_field = Some(i);
            }
            if option.is_some() {
                ensure!(start < end, "empty SystemOne option");
                let i = in_field.context("SystemOne option without a question")?;
                prompt.options.push((i, start..end));
            }
        }
        ensure!(
            prompt.questions.len() == prompt.fields.len()
                && prompt.fields.iter().enumerate().all(|(i, field)| prompt
                    .options
                    .iter()
                    .filter(|(owner, _)| *owner == i)
                    .count()
                    == field.options.len()),
            "unexpected SystemOne template spans"
        );
        Ok(prompt)
    }

    pub fn answer(&self, model: &str, prompt: &Prompt, scores: &[f32]) -> Result<Value> {
        ensure!(
            scores.len() == prompt.options.len(),
            "incomplete SystemOne results"
        );
        let mut next = 0;
        let mut answers = Map::new();
        for field in &prompt.fields {
            let n = field.options.len();
            let bucket = match n {
                0..=2 => 1,
                3..=5 => 2,
                6..=10 => 3,
                _ => 4,
            };
            let t = self.temperatures[field.kind as usize];
            let p = probabilities(&scores[next..next + n], t[bucket].or(t[0]).unwrap_or(1.0))?;
            answers.insert(field.id.clone(), format_answer(field, &p));
            next += n;
        }
        Ok(json!({
            "model": model,
            "answers": answers,
            "usage": {"input_tokens": prompt.tokens.len(), "output_tokens": 0},
        }))
    }
}

fn parse(contract: Contract, request: &Value) -> Result<(Value, Vec<Question>)> {
    let rlcd = contract == Contract::SourceHatRlcd;
    let mut state = request
        .get("state")
        .filter(|x| !x.is_null())
        .context("state must be provided")?
        .clone();
    if let Some(images) = request.get("images").filter(|v| !v.is_null()) {
        ensure!(
            images.as_array().is_some_and(Vec::is_empty),
            "SystemOne accepts text only"
        );
    }
    if rlcd {
        let obj = state
            .as_object_mut()
            .context("SourceHat RLCD state requires a text context")?;
        ensure!(
            obj.get("context").is_some_and(Value::is_string),
            "SourceHat RLCD state requires a text context"
        );
        obj.entry("evidence").or_insert(json!([]));
        ensure!(
            obj.len() == 2
                && obj["evidence"]
                    .as_array()
                    .is_some_and(|e| e.len() <= 32 && e.iter().all(Value::is_string)),
            "SourceHat RLCD state accepts context and up to 32 text evidence items"
        );
    } else {
        let messages = state.get("messages").unwrap_or(&state);
        if let Some(messages) = messages.as_array() {
            ensure!(
                !messages
                    .iter()
                    .filter_map(|m| m["content"].as_array())
                    .flatten()
                    .any(|part| part["type"] == "image_url" && part.get("image_url").is_some()),
                "SystemOne accepts text only"
            );
        }
    }
    let q = request["questions"]
        .as_object()
        .filter(|x| !x.is_empty())
        .context("questions must be a non-empty object")?;
    ensure!(
        !rlcd || q.len() <= 4,
        "SourceHat RLCD supports at most four questions"
    );
    let mut out = Vec::with_capacity(q.len());
    for (id, field) in q {
        let instructions = field
            .get("instructions")
            .filter(|x| !x.is_null())
            .context("instructions must be provided")?;
        ensure!(
            !rlcd || nonempty_text(instructions),
            "SourceHat RLCD instructions must be non-empty text"
        );
        let criteria = &field["criteria"];
        let (kind, mut options): (_, Vec<(String, Value)>) = match field["type"].as_str() {
            Some("noul") => {
                ensure!(
                    criteria.is_null() || criteria.is_object(),
                    "noul criteria must be an object"
                );
                (
                    Kind::Noul,
                    ["true", "false"]
                        .into_iter()
                        .map(|k| (k.to_string(), criteria[k].clone()))
                        .collect(),
                )
            }
            Some("choice") => {
                let criteria = criteria
                    .as_object()
                    .filter(|v| !v.is_empty())
                    .context("choice criteria must be a non-empty object")?;
                let mut options = criteria
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect::<Vec<_>>();
                options.sort_by(|a, b| a.0.cmp(&b.0));
                (Kind::Choice, options)
            }
            Some("score") => {
                let max = if rlcd { 14 } else { 10 };
                let criteria = criteria
                    .as_array()
                    .filter(|v| (2..=max).contains(&v.len()))
                    .context(
                        "score criteria must be an array with the supported number of levels",
                    )?;
                (
                    Kind::Score,
                    criteria
                        .iter()
                        .enumerate()
                        .map(|(i, v)| (i.to_string(), v.clone()))
                        .collect(),
                )
            }
            _ => bail!("question type must be choice, score, or noul"),
        };
        ensure!(options.len() <= 255, "too many SystemOne options");
        if rlcd {
            ensure!(
                options.len() >= 2 && options.iter().all(|(_, v)| nonempty_text(v)),
                "SourceHat RLCD requires at least two non-empty option descriptions"
            );
            let descriptions = options
                .iter()
                .filter_map(|(_, v)| v.as_str())
                .collect::<std::collections::BTreeSet<_>>();
            ensure!(
                descriptions.len() == options.len(),
                "SourceHat RLCD option descriptions must be distinct"
            );
            if kind == Kind::Choice {
                options.sort_by(|a, b| a.1.as_str().cmp(&b.1.as_str()));
            }
        }
        out.push(Question {
            id: id.clone(),
            kind,
            instructions: instructions.clone(),
            options,
        });
    }
    if rlcd {
        fn sort_key(q: &Question) -> (&str, &str) {
            (
                q.instructions.as_str().unwrap_or_default(),
                q.kind.ordinal_contract(),
            )
        }
        out.sort_by(|a, b| sort_key(a).cmp(&sort_key(b)));
        ensure!(
            out.windows(2).all(|w| sort_key(&w[0]) != sort_key(&w[1])),
            "SourceHat RLCD questions must have distinct descriptions and types"
        );
    }
    Ok((state, out))
}

fn nonempty_text(v: &Value) -> bool {
    v.as_str().is_some_and(|s| !s.is_empty())
}

fn clean(v: Value) -> Value {
    match v {
        Value::String(s) => Value::String(s.replace(MARKER, "<<clef ")),
        Value::Array(v) => Value::Array(v.into_iter().map(clean).collect()),
        Value::Object(mut v) => {
            v.sort_keys();
            Value::Object(
                v.into_iter()
                    .map(|(key, value)| (key.replace(MARKER, "<<clef "), clean(value)))
                    .collect(),
            )
        }
        _ => v,
    }
}

fn probabilities(scores: &[f32], temperature: f64) -> Result<Vec<f64>> {
    ensure!(
        !scores.is_empty() && scores.iter().all(|s| s.is_finite()),
        "invalid SystemOne score"
    );
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut p = scores
        .iter()
        .map(|&s| ((s - max) as f64 / temperature).exp())
        .collect::<Vec<_>>();
    let sum: f64 = p.iter().sum();
    p.iter_mut().for_each(|v| *v /= sum);
    Ok(p)
}

fn format_answer(field: &Question, p: &[f64]) -> Value {
    let best = (1..p.len()).fold(0, |i, j| if p[j] > p[i] { j } else { i });
    let probabilities = || {
        field
            .options
            .iter()
            .zip(p)
            .map(|((k, _), &v)| (k.clone(), json!(v)))
            .collect::<Map<_, _>>()
    };
    match field.kind {
        Kind::Noul => json!({"type": "noul", "noul": p[0]}),
        Kind::Choice => {
            let u = 1.0 / p.len() as f64;
            let c = if p.len() == 1 {
                1.0
            } else {
                ((p[best] - u) / (1.0 - u)).max(0.0)
            };
            json!({"type": "choice", "choice": field.options[best].0, "probabilities": probabilities(), "confidence": c})
        }
        Kind::Score => {
            let mean = p.iter().enumerate().map(|(i, x)| i as f64 * x).sum::<f64>();
            let dist = p
                .iter()
                .enumerate()
                .map(|(i, x)| i.abs_diff(best) as f64 * x)
                .sum::<f64>();
            let mid = (p.len() - 1) as f64 / 2.0;
            let uniform =
                (0..p.len()).map(|i| (i as f64 - mid).abs()).sum::<f64>() / p.len() as f64;
            let legend = field.options.iter().cloned().collect::<Map<_, _>>();
            json!({"type": "score", "score": mean, "legend": legend, "probabilities": probabilities(), "confidence": (1.0 - dist / uniform).max(0.0)})
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rlcd_uses_descriptions_and_keeps_opaque_ids_in_responses() {
        let request = json!({
            "state": {"context": "Duplicate charge."},
            "questions": {
                "first": {"type":"choice", "instructions":"Route the request.",
                    "criteria":{"x":"Shipping","y":"Billing"}},
                "second": {"type":"noul", "instructions":"Duplicate charge?",
                    "criteria":{"false":"One","true":"Two"}}
            },
        });
        let (state, fields) = parse(Contract::SourceHatRlcd, &request).unwrap();
        assert_eq!(state["evidence"], json!([]));
        assert_eq!(fields[0].id, "second");
        assert_eq!(fields[0].options[0].0, "true");
        assert_eq!(fields[1].options[0], ("y".into(), json!("Billing")));
        let p = probabilities(&[1500.0, 1499.0], 1.0).unwrap();
        let answer = format_answer(&fields[1], &p);
        assert_eq!(answer["choice"], "y");
        assert_eq!(answer["probabilities"]["x"], json!(p[1]));
        assert!(
            parse(
                Contract::SourceHatRlcd,
                &json!({"state": "text", "questions": {}})
            )
            .is_err()
        );
    }
}
