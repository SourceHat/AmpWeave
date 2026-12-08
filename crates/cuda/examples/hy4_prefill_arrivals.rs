//! Replay controlled arrivals on the original two-rank HY4 target.
use ampweave_core::{
    chat::{ChatTokenizer, Message},
    hy4::{Checkpoint, Draft},
};
use ampweave_cuda::native::hy4::{
    pipeline::{
        Pipeline, Settings, Transport,
        diagnostic::{
            packed_draft_panel, packed_four_panel, prefill_arrivals, prefill_latency_panel,
        },
    },
    serving::Serving,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{env, fs::OpenOptions, io::Write, path::Path, time::Instant};

fn optional_panel(result: Result<Value>) -> Value {
    match result {
        Ok(result) => json!({"completed":true,"result":result}),
        Err(_) => json!({"completed":false}),
    }
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1).collect::<Vec<_>>();
    let mut stable = false;
    let mut stable_reads = false;
    let mut preserve_lanes = false;
    let mut bench = false;
    let mut steps = 100;
    if let Some(index) = args.iter().position(|arg| arg == "--steps") {
        steps = args
            .get(index + 1)
            .and_then(|s| s.to_str())
            .context("expected replay steps")?
            .parse()?;
        args.drain(index..=index + 1);
    }
    args.retain(|arg| {
        if arg == "--stable-projections" {
            stable = true;
            false
        } else if arg == "--stable-prefill-reads" {
            stable_reads = true;
            false
        } else if arg == "--preserve-lanes" {
            preserve_lanes = true;
            false
        } else if arg == "--bench-prefill" {
            bench = true;
            false
        } else {
            true
        }
    });
    ensure!(
        args.len() == 5,
        "expected FIXED EXPERTS ENGRAM DRAFT REPORT [--stable-projections] [--stable-prefill-reads] [--preserve-lanes] [--steps N] [--bench-prefill]"
    );
    let devices = env::var("CUDA_VISIBLE_DEVICES")?
        .split(',')
        .map(str::to_owned)
        .collect::<Vec<_>>();
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some()
            && devices.len() == 2
            && devices.iter().all(|uuid| uuid.starts_with("GPU-")),
        "use a managed two-GPU job"
    );
    let fixed = Path::new(&args[0]);
    let pack = Checkpoint::open(fixed, Path::new(&args[1]), Path::new(&args[2]))?;
    let draft = Draft::open(Path::new(&args[3]), &pack.text)?;
    let chat = ChatTokenizer::load_hy4(fixed)?;
    let prompts = [
        "List the integers from 11 up to 75, separated by commas. Include each once.",
        "Write a short, three-paragraph explanation of why shadows move across a sundial.",
    ]
    .map(|text| {
        chat.render(&[Message::text("user", text)], &[])
            .and_then(|s| chat.encode(&s))
    });
    let [peer, probe] = prompts;
    let (peer, probe) = (peer?, probe?);
    let longer = bench.then(|| {
        let text = format!(
            "Summarize this explanation of sundials in one sentence. {}",
            "A sundial marks the apparent motion of the sun as its shadow crosses the dial face. ".repeat(8),
        );
        chat.render(&[Message::text("user", &text)], &[]).and_then(|s| chat.encode(&s))
    }).transpose()?;
    let settings = Settings {
        context: 524_288,
        kv_tokens: 1_400_064,
        batch_rows: 259,
        state_slots: Serving::state_slots_with_parallel_prefill(4),
        workspace_bytes: 2 << 30,
        vram_limit: Some(63_500 << 20),
    };
    if let Some(longer) = &longer {
        ensure!(
            (128..=settings.batch_rows).contains(&(peer.len() + longer.len())),
            "benchmark pair must exercise the wider prefill"
        );
    }
    let started = Instant::now();
    let mut model = Pipeline::load_drafting(
        &devices,
        &pack,
        settings,
        Transport::RequirePeer,
        Some((&draft, 4)),
    )?;
    let load_seconds = started.elapsed().as_secs_f64();
    let marker = Path::new(&args[4]).with_extension("load.json");
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(marker)?;
    serde_json::to_writer(
        file,
        &json!({"load_seconds":load_seconds,"devices":devices.len()}),
    )?;
    let started = Instant::now();
    let report = prefill_arrivals(
        &mut model,
        [&peer, &probe],
        steps,
        stable && !preserve_lanes,
        stable_reads && !preserve_lanes,
        preserve_lanes,
    )?;
    let prefill = longer
        .as_ref()
        .map(|p| prefill_latency_panel(&mut model, [&peer, p], preserve_lanes))
        .transpose()?;
    let draft =
        preserve_lanes.then(|| optional_panel(packed_draft_panel(&mut model, [&peer, &probe])));
    let four = longer
        .as_ref()
        .filter(|p| preserve_lanes && p.len() >= 128 && peer.len() >= 7)
        .map(|p| {
            optional_panel(packed_four_panel(
                &mut model,
                [&peer, &probe, &peer[..7], &p[..128]],
            ))
        });
    let mut out = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[4])
        .context("create numeric report")?;
    serde_json::to_writer_pretty(
        &mut out,
        &json!({
            "comparison_complete": true, "load_seconds": load_seconds, "run_seconds":started.elapsed().as_secs_f64(),
            "context_tokens":settings.context, "kv_tokens":settings.kv_tokens, "arrival":report,
            "prefill_latency":prefill,
            "draft_after_prefill":draft,
            "four_lane_prefill":four,
        }),
    )?;
    writeln!(out)?;
    Ok(())
}
