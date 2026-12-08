//! Compare one-row and drafted decode within the same loaded GLM5 rank layout.
use ampweave_core::{
    ampweave::PAGE,
    chat::{ChatTokenizer, Message},
    glm5::Checkpoint,
    scheduler::{Batch, GenerationRow, ScoreRow, Work},
};
use ampweave_cuda::native::glm5::runner::{Runner, Settings, Transport};
use anyhow::{Context, Result, ensure};
use std::{path::PathBuf, time::Instant};

const OUTPUT: usize = 56;

struct Run {
    tokens: Vec<u32>,
    margins: Vec<f32>,
    phases: Vec<&'static str>,
    proposed: usize,
    accepted: usize,
}

fn top_two(row: &[f32]) -> Result<(u32, f32)> {
    let mut id = 0;
    let [mut a, mut b] = [f32::NEG_INFINITY; 2];
    for (i, &v) in row.iter().enumerate() {
        ensure!(v.is_finite(), "invalid GLM5 verification logit");
        if v > a {
            (id, a, b) = (i as u32, v, a);
        } else if v > b {
            b = v;
        }
    }
    ensure!(row.len() >= 2, "missing GLM5 vocabulary scores");
    Ok((id, a - b))
}

fn run(model: &mut Runner, prompt: &[u32], draft: bool) -> Result<Run> {
    let id = 1;
    model.schedule(&[id], &[], &[])?;
    let mut cursor = 0;
    let mut order = Run {
        tokens: Vec::new(),
        margins: Vec::new(),
        phases: Vec::new(),
        proposed: 0,
        accepted: 0,
    };
    for chunk in prompt.chunks(256) {
        let end = cursor + chunk.len();
        let batch = Batch {
            epoch: 0,
            items: vec![Work {
                id,
                start_pos: cursor,
                tokens: chunk.to_vec(),
                pages: (0..end.div_ceil(PAGE) as u32).collect(),
                logits: end == prompt.len(),
                prefill: true,
                save_state: false,
            }],
        };
        let logits = model.forward(&batch)?;
        if end == prompt.len() {
            let (token, margin) = top_two(&logits[0].1)?;
            order.tokens.push(token);
            order.margins.push(margin);
            order.phases.push("prefill");
        }
        cursor = end;
    }
    while order.tokens.len() < OUTPUT {
        let lookahead = usize::from(
            draft
                && order.tokens.len() + 1 < OUTPUT
                && (cursor + 1).div_ceil(PAGE) == (cursor + 2).div_ceil(PAGE),
        );
        let batch = Batch {
            epoch: 0,
            items: vec![Work {
                id,
                start_pos: cursor,
                tokens: vec![*order.tokens.last().unwrap()],
                pages: (0..(cursor + 1).div_ceil(PAGE) as u32).collect(),
                logits: true,
                prefill: false,
                save_state: false,
            }],
        };
        if draft {
            let (_, result) = model
                .score_draft(&batch, true, &[lookahead])?
                .pop()
                .context("missing GLM5 draft result")?;
            match result {
                GenerationRow::Single(ScoreRow::Greedy(id)) => {
                    order.tokens.push(id);
                    order.phases.push("target_only");
                    cursor += 1;
                }
                GenerationRow::Verified { tokens, proposed } => {
                    order.proposed += proposed;
                    order.accepted += tokens.len() - 1;
                    order.phases.push(if tokens.len() == 2 {
                        "accepted"
                    } else {
                        "rejected"
                    });
                    if tokens.len() == 2 {
                        order.phases.push("after_accepted");
                    }
                    cursor += tokens.len();
                    order.tokens.extend(tokens);
                }
                _ => anyhow::bail!("unexpected GLM5 draft score type"),
            }
        } else {
            let logits = model.forward(&batch)?;
            let (token, margin) = top_two(&logits[0].1)?;
            order.tokens.push(token);
            order.margins.push(margin);
            cursor += 1;
        }
    }
    model.schedule(&[], &[], &[])?;
    Ok(order)
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().context("missing GLM5 directory")?);
    let pool = args.next().context("missing pool size")?.parse::<usize>()?;
    let context = args.next().context("missing context")?.parse::<usize>()?;
    let matmul_width = args
        .next()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(0);
    let prefixes = args
        .map(|value| value.parse())
        .collect::<std::result::Result<Vec<usize>, _>>()?;
    ensure!(
        prefixes
            .iter()
            .all(|&n| n >= 128 && n.saturating_add(OUTPUT) < context),
        "invalid long-prefix verification fixture"
    );
    let cards = std::env::var("CUDA_VISIBLE_DEVICES")?
        .split(',')
        .map(str::to_owned)
        .collect::<Vec<_>>();
    ensure!(
        cards.iter().all(|x| x.starts_with("GPU-")),
        "use admitted GPU UUIDs"
    );
    let tokenizer = ChatTokenizer::load_glm5(&dir)?;
    let start = Instant::now();
    let mut model = Runner::load_with_small_matmul_width(
        &cards,
        Checkpoint::open(&dir)?,
        Settings {
            context,
            pool,
            slots: 4,
            rows: 512,
            vram_limit: Some(63_488 << 20),
            transport: Transport::Host,
            draft_snapshot: Some(dir),
            vision: None,
        },
        matmul_width,
    )?;
    model.warmup(0)?;
    let load_s = start.elapsed().as_secs_f64();
    let mut pair = Vec::new();
    let cases = [
        "abacus",
        "compass",
        "lighthouse",
        "telescope",
        "quartz",
        "chess",
    ]
    .into_iter()
    .map(|word| (word, None))
    .chain(prefixes.into_iter().map(|n| ("sextant", Some(n))));
    for (word, prefix) in cases {
        let text = format!(
            "Write a detailed two-paragraph explanation of how a {word} works. Use plain text."
        );
        let mut prompt = tokenizer.encode(&tokenizer.render_chat(
            &[Message::text("user", text)],
            &[],
            None,
        )?)?;
        if let Some(prefix) = prefix {
            let filler =
                tokenizer.encode(" A numbered sample with a different repeated pattern.")?;
            ensure!(
                !filler.is_empty() && prefix >= prompt.len(),
                "invalid GLM5 filler"
            );
            let offset = prompt.len() / 2;
            prompt.splice(
                offset..offset,
                filler.into_iter().cycle().take(prefix - prompt.len()),
            );
        }
        let a = run(&mut model, &prompt, false)?;
        let b = run(&mut model, &prompt, true)?;
        let equal = a
            .tokens
            .iter()
            .zip(&b.tokens)
            .take_while(|(a, b)| a == b)
            .count();
        let margin = a.margins.get(equal).map_or("null".into(), f32::to_string);
        let phase = b
            .phases
            .get(equal)
            .map_or("null".into(), |p| format!(r#""{p}""#));
        pair.push(format!(
            r#"{{"prefix_tokens":{},"match_prefix":{equal},"exact":{},"first_mismatch_target_margin":{margin},"first_mismatch_phase":{phase},"proposed":{},"accepted":{}}}"#,
            prompt.len(), equal == OUTPUT, b.proposed, b.accepted,
        ));
    }
    println!(r#"{{"startup_s":{load_s},"samples":[{}]}}"#, pair.join(","));
    Ok(())
}
