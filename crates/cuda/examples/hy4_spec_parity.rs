//! Compare the original 8.0 bpw HY4 target and DFly2 at fixed batch widths.
use ampweave_core::{
    chat::{ChatTokenizer, Message},
    hy4::{Checkpoint, Draft},
    scheduler::PromptTokens,
};
use ampweave_cuda::native::hy4::{
    pipeline::{Pipeline, Score, Segment, Settings, Transport, diagnostic},
    serving::Serving,
};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{env, io, path::Path, time::Instant};

#[path = "support/spec_replay.rs"]
mod spec_replay;

const REPLAY: spec_replay::Limits = spec_replay::Limits {
    context: 524_288,
    pool: 1_400_064,
    slots: 4,
    idle_chunk: 256,
    mixed_chunk: 64,
    steps: 100,
};

const PROMPTS: [&str; 4] = [
    "List the integers from 11 up to 75, separated by commas. Include each once.",
    "Write a short, three-paragraph explanation of why shadows move across a sundial.",
    "Explain in two paragraphs why a spinning top eventually falls over.",
    "Describe how to test whether two plants receive different amounts of light.",
];

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1).collect::<Vec<_>>();
    let single_query = args.last().is_some_and(|arg| arg == "--single-query");
    let serial_geometry = args
        .last()
        .is_some_and(|arg| arg == "--serial-attention-geometry");
    let grouped = args.last().is_some_and(|arg| arg == "--grouped");
    let trace_first = args.last().is_some_and(|arg| arg == "--trace-first");
    if single_query || serial_geometry || grouped || trace_first {
        args.pop();
    }
    ensure!(
        args.len() == 4,
        "expected FIXED EXPERTS ENGRAM DRAFT [--single-query|--serial-attention-geometry|--grouped|--trace-first]"
    );
    let devices = env::var("CUDA_VISIBLE_DEVICES")?
        .split(',')
        .map(str::to_owned)
        .collect::<Vec<_>>();
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some()
            && devices.len() == 3
            && devices.iter().all(|d| d.starts_with("GPU-")),
        "expected three Meshify-admitted GPU UUIDs"
    );
    let pack = Checkpoint::open(
        Path::new(&args[0]),
        Path::new(&args[1]),
        Path::new(&args[2]),
    )?;
    let draft = Draft::open(Path::new(&args[3]), &pack.text)?;
    let chat = ChatTokenizer::load_hy4(Path::new(&args[0]))?;
    let bos = chat
        .id("<\u{ff5c}hy_start:opensource\u{ff5c}>")
        .context("missing HY4 start token")?;
    let settings = Settings {
        context: REPLAY.context,
        kv_tokens: REPLAY.pool,
        state_slots: Serving::state_slots(REPLAY.slots),
        batch_rows: REPLAY.idle_chunk,
        workspace_bytes: 2 << 30,
        vram_limit: Some(63_500 << 20),
    };
    let start = Instant::now();
    let mut pipeline = Pipeline::load_drafting(
        &devices,
        &pack,
        settings,
        Transport::RequirePeer,
        Some((&draft, REPLAY.slots)),
    )?;
    if grouped {
        pipeline.enable_grouped_attention_decode();
    } else if single_query {
        pipeline.enable_single_query_decode();
    }
    if trace_first {
        pipeline.forward(&[Segment {
            slot: 0,
            start: 0,
            preceding: &[],
            tokens: &[bos],
            pages: &[0],
            positions: None,
            score: Score::Last,
        }])?;
        let load_seconds = start.elapsed().as_secs_f64();
        let input = chat.render(&[Message::text("user", PROMPTS[1])], &[])?;
        let trace = diagnostic::first_verification(&mut pipeline, &chat.encode(&input)?)?;
        serde_json::to_writer(
            io::stdout().lock(),
            &json!({
                "comparison_complete": true, "load_seconds": load_seconds,
                "context": REPLAY.context, "kv_tokens": REPLAY.pool, "trace": trace,
            }),
        )?;
        return Ok(());
    }
    let mut model = Serving::new(pipeline, REPLAY.slots)?;
    model.warmup(bos)?;
    let depth = model.draft_depth();
    ensure!(depth > 0, "HY4 draft was not loaded");
    let load_seconds = start.elapsed().as_secs_f64();
    let prompts = PROMPTS
        .into_iter()
        .map(|text| {
            let prompt = chat.render(&[Message::text("user", text)], &[])?;
            Ok(chat.encode(&prompt)?.into())
        })
        .collect::<Result<Vec<PromptTokens>>>()?;
    let mut cases = Vec::new();
    let mut timings = Vec::new();
    let stop = [pack.text.eos_token_id];
    for (first, width) in [(0, 1), (1, 1), (0, 2), (0, 4)] {
        let batch = &prompts[first..first + width];
        let mut run = |depth| -> Result<_> {
            let begin = Instant::now();
            let rows = spec_replay::decode(&mut model, batch, &stop, depth, REPLAY)?;
            Ok((rows, begin.elapsed().as_secs_f64()))
        };
        let (before, before_s) = run(0)?;
        let (candidate, draft_s) = run(depth)?;
        let (after, after_s) = run(0)?;
        timings.push(json!({
            "first_prompt": first, "width": width, "seconds": [before_s, draft_s, after_s],
        }));
        for i in 0..width {
            cases.push(json!({
                "width": width, "sample": first + i, "prompt_tokens": batch[i].len(),
                "controls": spec_replay::compare(&before[i], &after[i]),
                "draft_vs_before": spec_replay::compare(&before[i], &candidate[i]),
                "draft_vs_after": spec_replay::compare(&after[i], &candidate[i]),
            }));
        }
    }
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({
            "comparison_complete": true, "load_seconds": load_seconds,
            "depth": depth, "context": REPLAY.context, "kv_tokens": REPLAY.pool,
            "single_query_reads": !grouped,
            "serial_attention_geometry": !grouped && !single_query, "cases": cases, "timings": timings,
        }),
    )?;
    Ok(())
}
