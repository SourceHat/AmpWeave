//! Compare decisions from identical synthetic spans against the causal reference.
use ampweave_core::gguf::{
    Archive,
    clef::{Contract, Layout, Prompt, SystemOne},
};
use ampweave_cuda::native::{
    Gpu,
    qwen_hybrid::clef::{Diagnostic, Runner},
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    io::Write,
    path::PathBuf,
    process::{Command, Stdio},
    time::Instant,
};

fn fixture(contract: Contract, case: usize) -> Value {
    let cases = [
        "My card was charged twice for one order. Please refund the duplicate.",
        "My order has not been delivered and tracking has paused.",
        "The replacement fan rattles and its blades look bent.",
        "My order arrived yesterday. The single charge was correct.",
        "A cancelled order never shipped, but the single payment is still pending.",
        "Three duplicate orders were billed twice each. Please cancel the duplicates.",
    ];
    let context = cases[case];
    let notes = "All earlier orders were closed. ".repeat(case * 13);
    let state = if contract == Contract::SourceHatRlcd {
        json!({ "context": context, "evidence": [notes] })
    } else {
        json!({ "ticket": context, "notes": notes })
    };
    json!({
        "state": state,
        "questions": {
            "route": {"type":"choice","instructions":"Which team should handle this ticket?",
                "criteria":{"hardware":"Broken equipment.",
                    "billing":"Payments and refunds.","shipping":"Delivery issues."}},
            "duplicate": {"type":"noul","instructions":"Was there a duplicate charge?",
                "criteria":{"false":"No duplicate charge.","true":"At least one duplicate charge."}},
            "impact": {"type":"score","instructions":"How severe is the issue?",
                "criteria":["No impact","Small impact","Large impact"]},
        }
    })
}

fn reference(prompts: &[Prompt], args: &[PathBuf], width: usize) -> Result<(Vec<f32>, [u32; 2])> {
    let mut payload = Vec::new();
    let mut word = |v: usize| -> Result<()> {
        payload.extend(u32::try_from(v)?.to_le_bytes());
        Ok(())
    };
    word(prompts.len())?;
    for p in prompts {
        word(p.tokens.len())?;
        word(p.options.len())?;
        let mut order = vec![0; p.tokens.len()];
        for (kind, span) in &p.questions {
            order[span.clone()].fill(1 + kind);
        }
        for (_, span) in &p.options {
            order[span.clone()].fill(4);
        }
        for (token, kind) in p.tokens.iter().zip(order) {
            word(*token as usize)?;
            word(kind)?;
        }
    }
    let mut child = Command::new(&args[0])
        .arg(&args[1])
        .arg(&args[2])
        .arg("--scores-hidden")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let mut input = child.stdin.take().context("missing reference pipe")?;
    input.write_all(&payload)?;
    drop(input);
    let result = child.wait_with_output()?;
    ensure!(
        result.status.success(),
        "decision reference exit {:?}",
        result.status.code()
    );
    let values = result
        .stdout
        .chunks_exact(4)
        .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
        .collect::<Vec<_>>();
    ensure!(
        result.stdout.len()
            == 4 * prompts
                .iter()
                .map(|p| p.options.len() + p.tokens.len() * width)
                .sum::<usize>()
            && values.iter().all(|x| x.is_finite()),
        "invalid decision reference frame"
    );
    // The reference emits only numeric mask counts on stderr.
    let status = String::from_utf8(result.stderr)?;
    ensure!(
        status.contains("force_causal=1"),
        "missing causal reference receipt"
    );
    let count = |key: &str| -> Result<u32> {
        Ok(status
            .split_whitespace()
            .find_map(|s| s.strip_prefix(key))
            .context("missing attention count")?
            .parse()?)
    };
    Ok((
        values,
        [count("attention_ops=")?, count("already_causal=")?],
    ))
}

fn probability_delta(a: &Value, b: &Value) -> Result<f64> {
    let a = a["answers"].as_object().context("missing native answers")?;
    let b = b["answers"]
        .as_object()
        .context("missing reference answers")?;
    let mut max = 0_f64;
    for (name, x) in a {
        let y = b.get(name).context("missing reference question")?;
        if let Some(p) = x["noul"].as_f64() {
            max = max.max((p - y["noul"].as_f64().context("missing reference noul")?).abs());
        }
        if let Some(p) = x["probabilities"].as_object() {
            for (key, value) in p {
                let lhs = value.as_f64().context("invalid native probability")?;
                let rhs = y["probabilities"][key]
                    .as_f64()
                    .context("missing reference probability")?;
                max = max.max((lhs - rhs).abs());
            }
        }
    }
    Ok(max)
}

fn main() -> Result<()> {
    let args = std::env::args_os()
        .skip(1)
        .map(PathBuf::from)
        .collect::<Vec<_>>();
    ensure!(
        args.len() >= 3,
        "expected reference executable, GGUF and library directory"
    );
    let mut diagnostic = Diagnostic::default();
    for opt in &args[3..] {
        match opt.to_str() {
            Some("--dense-kv") => diagnostic.dense_kv = true,
            Some("--round-gguf-activation") => diagnostic.round_gguf_activation = true,
            Some("--int8-projection") => diagnostic.int8_projection = true,
            _ => anyhow::bail!("unknown Clef diagnostic option"),
        }
    }
    let pack = Archive::open(&args[1])?;
    let layout = Layout::read(&pack)?;
    let api = SystemOne::load(&pack, &layout)?;
    let prompts = (0..6)
        .map(|case| api.prepare(&fixture(layout.contract, case), 4096))
        .collect::<Result<Vec<_>>>()?;
    let now = Instant::now();
    let width = layout.text.hidden_size;
    let (expected, mask) = reference(&prompts, &args, width)?;
    let reference_seconds = now.elapsed().as_secs_f64();
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one GPU UUID"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    let mut runner =
        Runner::load_with_diagnostic(gpu, pack, layout, 4096, 1024, Some(38 << 30), diagnostic)?;
    let mut next = 0;
    let mut rows = Vec::new();
    for prompt in &prompts {
        let want = &expected[next..next + prompt.options.len()];
        next += want.len();
        let hidden_end = next + prompt.tokens.len() * width;
        let head = runner.probe_head(prompt, &expected[next..hidden_end])?;
        next = hidden_end;
        let got = runner.score(prompt, || false)?;
        ensure!(
            [got.as_slice(), head.as_slice()]
                .iter()
                .all(|scores| scores.len() == want.len() && scores.iter().all(|x| x.is_finite())),
            "invalid native scores"
        );
        let top = |values: &[f32]| {
            values
                .iter()
                .enumerate()
                .max_by(|x, y| x.1.total_cmp(y.1))
                .map(|(i, _)| i)
        };
        let answer = api.answer("local", prompt, want)?;
        let compare = |scores: &[f32]| -> Result<Value> {
            let matches = (0..prompt.questions.len())
                .filter(|&i| {
                    let from = prompt.options.partition_point(|(owner, _)| *owner < i);
                    let to = prompt.options.partition_point(|(owner, _)| *owner <= i);
                    top(&want[from..to]) == top(&scores[from..to])
                })
                .count();
            let logit_delta = scores
                .iter()
                .zip(want)
                .map(|(a, b)| (a - b).abs())
                .fold(0_f32, f32::max);
            let delta = probability_delta(&api.answer("local", prompt, scores)?, &answer)?;
            Ok(
                json!({"matching_decisions": matches, "max_logit_delta": logit_delta,
                      "max_probability_delta": delta}),
            )
        };
        rows.push(
            json!({"input_tokens": prompt.tokens.len(), "full": compare(&got)?,
                         "reference_hidden": compare(&head)?}),
        );
    }
    println!(
        "{}",
        json!({"cases": rows, "reference_seconds": reference_seconds,
                          "dense_kv": diagnostic.dense_kv,
                          "round_gguf_activation": diagnostic.round_gguf_activation,
                          "int8_projection": diagnostic.int8_projection,
                          "attention_ops": mask[0], "already_causal": mask[1]})
    );
    Ok(())
}
