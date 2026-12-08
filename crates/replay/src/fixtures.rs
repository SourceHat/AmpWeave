use ampweave_core::{
    chat::{ChatTokenizer, FunctionCall, Message, ToolCall},
    hash_ids,
};
use anyhow::{Context, Result, bail, ensure};
use rand::{Rng, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
    num::NonZeroUsize,
    path::{Path, PathBuf},
};

pub const SCHEMA: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    Dev,
    HeldOut,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Suite {
    DecodeCode,
    DecodeProse,
    Prefill8k,
    Prefill16k,
    Warm,
    Mixed,
    Limits,
    SlotWave,
    Tool,
    Compact,
    CompactWave,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Class {
    Decode,
    Cold2k,
    Cold8k,
    Cold16k,
    Warm,
    Limits,
    Tool,
}

impl Class {
    pub fn ttft_slo_ms(self) -> Option<f64> {
        match self {
            Self::Cold2k => Some(2_500.),
            Self::Cold8k => Some(8_000.),
            Self::Cold16k => Some(16_000.),
            Self::Warm => Some(1_500.),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Prompt {
    pub messages: Vec<Message>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<Value>,
    pub tokens: usize,
    pub ids_sha256: String,
}

impl Prompt {
    pub fn checked_render(&self, chat: &ChatTokenizer) -> Result<(String, Vec<u32>)> {
        let rendered = chat.render(&self.messages, &self.tools)?;
        let ids = chat.encode(&rendered)?;
        ensure!(
            ids.len() == self.tokens && hash_ids(&ids) == self.ids_sha256,
            "prompt token count or ID hash does not match manifest"
        );
        Ok((rendered, ids))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Primer {
    pub id: String,
    pub prompt: Prompt,
    pub seed: u64,
    pub output_cap: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "type")]
pub enum Expect {
    NonEmpty,
    Exact { text: String },
    Tool { name: String, arguments: Value },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fixture {
    pub id: String,
    pub class: Class,
    pub arrival_ms: u64,
    pub prompt: Prompt,
    pub output_cap: u32,
    pub seed: u64,
    pub expect: Expect,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primer: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Header {
    pub schema: u32,
    pub suite: Suite,
    pub split: Split,
    pub seed: u64,
    pub tokenizer_sha256: String,
    pub template_sha256: String,
    pub offer_window_ms: u64,
    pub offered_rps: Option<f64>,
    pub primers: Vec<Primer>,
}

pub struct Manifest {
    pub header: Header,
    pub fixtures: Vec<Fixture>,
}

impl Manifest {
    pub fn read(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut lines = BufReader::new(file).lines();
        let header: Header = serde_json::from_str(&lines.next().context("empty manifest")??)
            .context("manifest header")?;
        let fixtures = lines
            .enumerate()
            .map(|(i, line)| {
                serde_json::from_str(&line?).with_context(|| format!("manifest line {}", i + 2))
            })
            .collect::<Result<Vec<Fixture>>>()?;
        let manifest = Self { header, fixtures };
        manifest.validate()?;
        Ok(manifest)
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        self.validate()?;
        let mut out = BufWriter::new(File::create_new(path)?);
        serde_json::to_writer(&mut out, &self.header)?;
        writeln!(out)?;
        for row in &self.fixtures {
            serde_json::to_writer(&mut out, &row)?;
            writeln!(out)?;
        }
        out.flush()?;
        Ok(())
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.header.schema == SCHEMA && !self.fixtures.is_empty(),
            "invalid manifest"
        );
        let mut names = HashSet::new();
        let mut primers = HashMap::new();
        for primer in &self.header.primers {
            ensure!(
                !primer.id.is_empty()
                    && primer.prompt.tokens >= 8192
                    && primer.output_cap > 0
                    && names.insert(primer.id.as_str()),
                "invalid primer"
            );
            primers.insert(primer.id.as_str(), primer);
        }
        let mut last = 0;
        for row in &self.fixtures {
            ensure!(
                !row.id.is_empty()
                    && row.output_cap > 0
                    && row.prompt.tokens > 0
                    && row.arrival_ms >= last
                    && names.insert(row.id.as_str()),
                "invalid request row: {}",
                row.id
            );
            if self.header.suite == Suite::Mixed {
                ensure!(
                    row.arrival_ms < self.header.offer_window_ms
                        && row.class.ttft_slo_ms().is_some(),
                    "invalid mixed arrival"
                );
            }
            ensure!(
                match &row.primer {
                    Some(id) => row.class == Class::Warm && primers.contains_key(id.as_str()),
                    None => row.class != Class::Warm,
                },
                "invalid primer reference"
            );
            last = row.arrival_ms;
        }
        Ok(())
    }

    pub fn verify_prompts(&self, chat: &ChatTokenizer) -> Result<()> {
        self.verify_prompts_with(chat, |_, _, _| Ok(()))
    }

    fn verify_prompts_with(
        &self,
        chat: &ChatTokenizer,
        mut visit: impl FnMut(&str, bool, &[u32]) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            chat.tokenizer_sha256 == self.header.tokenizer_sha256
                && chat.template_sha256 == self.header.template_sha256,
            "manifest tokenizer or template is from a different snapshot"
        );
        let mut primers = HashMap::new();
        for primer in &self.header.primers {
            let (_, ids) = primer.prompt.checked_render(chat)?;
            visit(&primer.id, false, &ids)?;
            primers.insert(primer.id.as_str(), ids);
        }
        for row in &self.fixtures {
            let (_, ids) = row
                .prompt
                .checked_render(chat)
                .with_context(|| row.id.clone())?;
            if let Some(id) = &row.primer {
                ensure!(
                    ids.len() == 8704 && common_prefix(&ids, &primers[id.as_str()]) == 8192,
                    "returning request {} must match exactly 8192 primer IDs with 512 fresh IDs",
                    row.id,
                );
            }
            let cold = matches!(row.class, Class::Cold2k | Class::Cold8k | Class::Cold16k);
            visit(&row.id, cold, &ids)?;
        }
        Ok(())
    }
}

struct ColdPrefixes {
    limit: NonZeroUsize,
    seen: HashMap<Vec<u32>, (String, bool)>,
}

impl ColdPrefixes {
    fn observe(&mut self, path: &Path, id: &str, cold: bool, ids: &[u32]) -> Result<()> {
        let Some(prefix) = ids.get(..self.limit.get()) else {
            return Ok(());
        };
        if let Some((first, first_cold)) = self.seen.get(prefix) {
            ensure!(
                !cold && !*first_cold,
                "cold prefix collision: {} ({id}) and {first} share at least {} leading tokens",
                path.display(),
                self.limit
            );
        } else {
            self.seen.insert(
                prefix.to_vec(),
                (format!("{} ({id})", path.display()), cold),
            );
        }
        Ok(())
    }
}

pub fn verify_manifests(
    chat: &ChatTokenizer,
    paths: &[PathBuf],
    cold_prefix_limit: Option<NonZeroUsize>,
) -> Result<usize> {
    let mut audit = cold_prefix_limit.map(|limit| ColdPrefixes {
        limit,
        seen: HashMap::new(),
    });
    let mut requests = 0;
    for path in paths {
        let manifest = Manifest::read(path).with_context(|| format!("read {}", path.display()))?;
        manifest.verify_prompts_with(chat, |id, cold, ids| {
            if let Some(audit) = &mut audit {
                audit.observe(path, id, cold, ids)?;
            }
            Ok(())
        })?;
        requests += manifest.fixtures.len();
    }
    Ok(requests)
}

pub struct Generate {
    pub suite: Suite,
    pub split: Split,
    pub seed: u64,
    pub concurrency: usize,
    pub offered_rps: f64,
    pub window_ms: u64,
    pub decode_cap: u32,
}

fn mix_classes(rng: &mut ChaCha8Rng) -> [(Class, bool); 20] {
    let mut slots = [(Class::Cold2k, false); 20];
    slots[7..11].fill((Class::Cold8k, false));
    slots[11..14].fill((Class::Cold16k, false));
    slots[14..17].fill((Class::Warm, false));
    slots[17..].fill((Class::Warm, true));
    slots.shuffle(rng);
    slots
}

pub fn generate(chat: &ChatTokenizer, spec: &Generate) -> Result<Manifest> {
    ensure!(
        (1..=4).contains(&spec.concurrency),
        "concurrency must be 1-4"
    );
    ensure!(
        matches!(spec.decode_cap, 192 | 256),
        "decode cap must be 192 or 256"
    );
    let mut rng = ChaCha8Rng::seed_from_u64(
        spec.seed
            ^ match spec.split {
                Split::Dev => 0xce1b_f2e2_5a1c_0001,
                Split::HeldOut => 0xce1b_f2e2_5a1c_0002,
            },
    );
    let mut header = Header {
        schema: SCHEMA,
        suite: spec.suite,
        split: spec.split,
        seed: spec.seed,
        tokenizer_sha256: chat.tokenizer_sha256.clone(),
        template_sha256: chat.template_sha256.clone(),
        offer_window_ms: 0,
        offered_rps: None,
        primers: vec![],
    };
    let mut schedule = vec![];
    let mut warm = vec![];
    match spec.suite {
        Suite::Mixed => {
            ensure!(
                (0.001..=100.).contains(&spec.offered_rps) && spec.window_ms > 0,
                "invalid offered rate/window"
            );
            header.offer_window_ms = spec.window_ms;
            header.offered_rps = Some(spec.offered_rps);
            for tools in [false, true] {
                let (base, primer) = warm_base(chat, rng.random(), tools)?;
                warm.push(base);
                header.primers.push(primer);
            }
            let mut i = 0;
            let mut classes = mix_classes(&mut rng);
            loop {
                let at = (i as f64 * 1_000. / spec.offered_rps).floor() as u64;
                if at >= spec.window_ms {
                    break;
                }
                ensure!(i < 100_000, "manifest has too many fixtures");
                if i > 0 && i % 20 == 0 {
                    classes = mix_classes(&mut rng);
                }
                let (class, tools) = classes[i % 20];
                let target = match class {
                    Class::Cold2k => 2048,
                    Class::Cold8k => 8192,
                    Class::Cold16k => 16384,
                    Class::Warm => 8704,
                    _ => unreachable!(),
                };
                schedule.push((at, class, target, 192, tools));
                i += 1;
            }
        }
        Suite::Warm => {
            let (base, primer) = warm_base(chat, rng.random(), false)?;
            warm.push(base);
            header.primers.push(primer);
            schedule.push((0, Class::Warm, 8704, 8, false));
        }
        Suite::DecodeCode | Suite::DecodeProse => schedule.extend(
            (0..spec.concurrency).map(|_| (0, Class::Decode, 2048, spec.decode_cap, false)),
        ),
        Suite::Prefill8k => schedule.push((0, Class::Cold8k, 8192, 8, false)),
        Suite::Prefill16k => schedule.push((0, Class::Cold16k, 16384, 8, false)),
        Suite::Limits => schedule.push((0, Class::Limits, 32704, 64, false)),
        Suite::SlotWave => {
            schedule.extend([2048, 4096, 8192, 16384].map(|n| (0, Class::Limits, n, 64, false)))
        }
        Suite::Compact => schedule.push((0, Class::Limits, 8128, 64, false)),
        Suite::CompactWave => {
            schedule.extend([2048, 4096].map(|n| (0, Class::Limits, n, 64, false)))
        }
        Suite::Tool => schedule.push((0, Class::Tool, 512, 128, true)),
    }
    let mut fixtures = Vec::with_capacity(schedule.len());
    for (index, (at, class, target, cap, tools)) in schedule.into_iter().enumerate() {
        let seed = rng.random::<u64>();
        let tag = format!("{seed:016x}");
        let (messages, definitions, expect, primer) = if class == Class::Warm {
            let (p, expect) = returning(chat, &warm[usize::from(tools)], &tag, target, tools, cap)?;
            (
                p.messages,
                p.tools,
                expect,
                Some(header.primers[usize::from(tools)].id.clone()),
            )
        } else {
            let (messages, definitions, expect) = cold(chat, spec.suite, &tag, target, tools)?;
            (messages, definitions, expect, None)
        };
        let (prompt, _) = prompt(chat, messages, definitions)?;
        ensure!(
            prompt.tokens == target,
            "expected {target} rendered IDs, got {}",
            prompt.tokens
        );
        fixtures.push(Fixture {
            id: format!("req-{index:06}-{tag}"),
            class,
            arrival_ms: at,
            prompt,
            output_cap: cap,
            seed: seed & 0x7fff_ffff,
            expect,
            primer,
        });
    }
    let manifest = Manifest { header, fixtures };
    manifest.validate()?;
    Ok(manifest)
}

fn prompt(
    chat: &ChatTokenizer,
    messages: Vec<Message>,
    tools: Vec<Value>,
) -> Result<(Prompt, Vec<u32>)> {
    let ids = chat.encode(&chat.render(&messages, &tools)?)?;
    let p = Prompt {
        messages,
        tools,
        tokens: ids.len(),
        ids_sha256: hash_ids(&ids),
    };
    Ok((p, ids))
}

fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

fn tool() -> Value {
    json!({"type":"function","function":{
        "name":"lookup_fixture","description":"Read the synthetic fixture record by key.",
        "parameters":{"type":"object","properties":{"key":{"type":"string"}},"required":["key"],"additionalProperties":false}
    }})
}

fn text_lines(n: usize, tag: &str, code: bool) -> String {
    let mut result = String::new();
    for i in 0..n {
        if code {
            result.push_str(&format!(
                "def tile_{i}(size, fill=0):\n    return [fill for col in range(size)]\n"
            ));
        } else {
            result.push_str(&format!(
                "Record {tag}-{i}: surveys noted wind, water depth and two passing cargo vessels.\n"
            ));
        }
    }
    result
}

fn body_with_fit<T>(
    target: usize,
    mut build: impl FnMut(usize, usize) -> Result<(usize, T)>,
) -> Result<T> {
    let (base, _) = build(0, 0)?;
    let (sample, _) = build(8, 0)?;
    ensure!(
        target >= base && sample > base,
        "fixture skeleton exceeds target"
    );
    let mut rows = (target - base).saturating_sub(24) * 8 / (sample - base);
    for _ in 0..12 {
        let (n, exact) = build(rows, 0)?;
        if n == target {
            return Ok(exact);
        }
        if n < target && target - n <= 256 {
            let mut padding = target - n;
            for _ in 0..5 {
                let (actual, exact) = build(rows, padding)?;
                if actual == target {
                    return Ok(exact);
                }
                padding = (padding as isize + target as isize - actual as isize).max(0) as usize;
            }
            // The first pad word can split a token at the template boundary.
            // Make room for a longer pad if this row count skips the target.
            if rows == 0 {
                break;
            }
            rows -= 1;
            continue;
        }
        let step = n.abs_diff(target) * 8 / (sample - base);
        rows = if n > target {
            rows.saturating_sub(step.max(1))
        } else {
            rows + step.max(1)
        };
    }
    bail!("could not generate exact {target}-token fixture")
}

fn cold(
    chat: &ChatTokenizer,
    suite: Suite,
    tag: &str,
    target: usize,
    with_tool: bool,
) -> Result<(Vec<Message>, Vec<Value>, Expect)> {
    let code = suite == Suite::DecodeCode || (suite == Suite::Mixed && target == 2048);
    let retrieval = matches!(suite, Suite::Limits | Suite::Compact);
    let mut markers = Vec::new();
    let (instruction, expect) = if with_tool {
        (
            "Call lookup_fixture exactly once for key EXAMPLE.".to_owned(),
            Expect::Tool {
                name: "lookup_fixture".into(),
                arguments: json!({"key":"EXAMPLE"}),
            },
        )
    } else if retrieval {
        markers = (0..3)
            .map(|i| format!("M{}{}", i + 1, &tag[i * 4..i * 4 + 4]))
            .collect();
        ("Return the three marked identifiers in order, separated by one space. Output only the identifiers.".into(),
         Expect::Exact { text: markers.join(" ") })
    } else if matches!(suite, Suite::Prefill8k | Suite::Prefill16k) {
        (
            "Output exactly HARBOR and nothing else.".into(),
            Expect::Exact {
                text: "HARBOR".into(),
            },
        )
    } else if code {
        (
            "Write a documented Python LRU cache and tests. Include at least three edge cases."
                .into(),
            Expect::NonEmpty,
        )
    } else {
        ("Write a detailed story of at least four paragraphs about the survey, with dialogue and a new plot.".into(), Expect::NonEmpty)
    };
    let tools = if with_tool { vec![tool()] } else { vec![] };
    let messages = body_with_fit(target, |rows, pad| {
        let body = if retrieval {
            markers
                .iter()
                .enumerate()
                .map(|(i, marker)| {
                    format!(
                        "{}\nMarked identifier: {marker}.\n",
                        text_lines(
                            rows / 3 + usize::from(i < rows % 3),
                            &format!("{tag}-{i}"),
                            code
                        )
                    )
                })
                .collect::<String>()
        } else {
            text_lines(rows, tag, code)
        };
        let messages = vec![
            Message::text(
                "system",
                format!("{tag} Synthetic benchmark. Follow the final instruction."),
            ),
            Message::text(
                "user",
                format!("{body}Notes:{}\n\n{instruction}", " x".repeat(pad)),
            ),
        ];
        Ok((
            chat.encode(&chat.render(&messages, &tools)?)?.len(),
            messages,
        ))
    })?;
    Ok((messages, tools, expect))
}

fn warm_base(chat: &ChatTokenizer, seed: u64, with_tool: bool) -> Result<(Message, Primer)> {
    let tag = format!("{seed:016x}");
    let tools = if with_tool { vec![tool()] } else { vec![] };
    let (system, primed) = body_with_fit(8192, |rows, pad| {
        let body = format!(
            "{tag} Synthetic archive. Follow the latest instruction.\n{}Notes:{}",
            text_lines(rows, &tag, false),
            " x".repeat(pad)
        );
        let system = Message::text("system", body);
        let (p, a) = prompt(
            chat,
            vec![system.clone(), Message::text("user", "Alpha. Reply READY.")],
            tools.clone(),
        )?;
        let b =
            chat.encode(&chat.render(&[system.clone(), Message::text("user", "Beta.")], &tools)?)?;
        Ok((common_prefix(&a, &b), (system, p)))
    })?;
    Ok((
        system,
        Primer {
            id: format!("primer-{tag}"),
            prompt: primed,
            seed: seed & 0x7fff_ffff,
            output_cap: 8,
        },
    ))
}

fn returning(
    chat: &ChatTokenizer,
    base: &Message,
    tag: &str,
    target: usize,
    with_tool: bool,
    cap: u32,
) -> Result<(Prompt, Expect)> {
    let tools = if with_tool { vec![tool()] } else { vec![] };
    let (task, expect) = if cap == 8 {
        (
            "Output exactly HARBOR and nothing else.",
            Expect::Exact {
                text: "HARBOR".into(),
            },
        )
    } else {
        (
            "Explain the recorded result using at least four short paragraphs.",
            Expect::NonEmpty,
        )
    };
    let p = body_with_fit(target, |rows, pad| {
        let mut messages = vec![base.clone()];
        if with_tool {
            messages.push(Message::text(
                "user",
                "Beta. Read the synthetic record named CLOSED.",
            ));
            messages.push(Message {
                role: "assistant".into(),
                content: Some(String::new()),
                reasoning_content: None,
                tool_call_id: None,
                tool_calls: vec![ToolCall {
                    id: "call_fixture".into(),
                    kind: "function".into(),
                    function: FunctionCall {
                        name: "lookup_fixture".into(),
                        arguments: r#"{"key":"CLOSED"}"#.into(),
                    },
                }],
            });
            let mut result = Message::text("tool", r#"{"status":"closed","count":3}"#);
            result.tool_call_id = Some("call_fixture".into());
            messages.push(result);
        } else {
            messages.push(Message::text(
                "user",
                "Beta. Summarize the synthetic archive.",
            ));
            messages.push(Message::text(
                "assistant",
                "It lists harbor survey observations.",
            ));
        }
        messages.push(Message::text(
            "user",
            format!(
                "{tag}\n{}Notes:{}\n{task}",
                text_lines(rows, tag, false),
                " x".repeat(pad)
            ),
        ));
        let (p, _) = prompt(chat, messages, tools.clone())?;
        Ok((p.tokens, p))
    })?;
    Ok((p, expect))
}

#[cfg(test)]
mod tests {
    use super::{ColdPrefixes, body_with_fit};
    use std::{num::NonZeroUsize, path::Path};

    #[test]
    fn prefix_audit_preserves_warm_reuse_but_rejects_cold_collisions_in_either_order() {
        let a = Path::new("a.jsonl");
        let b = Path::new("b.jsonl");
        let mut audit = ColdPrefixes {
            limit: NonZeroUsize::new(3).unwrap(),
            seen: Default::default(),
        };
        audit.observe(a, "primer", false, &[1, 2, 3, 4]).unwrap();
        audit.observe(b, "return", false, &[1, 2, 3, 5]).unwrap();
        audit.observe(b, "short", true, &[1, 2]).unwrap();
        audit.observe(b, "distinct cold", true, &[1, 2, 4]).unwrap();

        let collision = audit.observe(b, "cold", true, &[1, 2, 3]).unwrap_err();
        assert!(collision.to_string().contains("a.jsonl (primer)"));
        let collision = audit.observe(a, "decode", false, &[1, 2, 4]).unwrap_err();
        assert!(collision.to_string().contains("b.jsonl (distinct cold)"));
    }

    #[test]
    fn fits_prompt_when_first_pad_word_splits_a_boundary_token() {
        let (rows, pad, count) = body_with_fit(8192, |rows, pad| {
            let report = 70 + 31 * rows + rows.saturating_sub(8) + rows.saturating_sub(121);
            let count = report + if pad > 0 { pad + 1 } else { 0 };
            Ok((count, (rows, pad, count)))
        })
        .unwrap();

        assert_eq!(count, 8192);
        assert!(rows < 250 && pad > 1);
    }
}
