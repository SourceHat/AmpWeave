//! Compare committed token IDs in memory using the serving scheduler.
use ampweave_core::chat::{ChatTokenizer, Message};
use ampweave_cuda::native::{
    flash_next::{
        pipeline::{DraftLimits, Limits, Pipeline, Transport},
        serving::Serving,
    },
    inkling_q8::Encoding,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{env, fs::File, io, path::Path, time::Instant};

const CONTEXT: usize = 262_144;
const POOL: usize = 1_356_032;
const SLOTS: usize = 6;
#[path = "support/spec_replay.rs"]
mod spec_replay;

const REPLAY: spec_replay::Limits = spec_replay::Limits {
    context: CONTEXT,
    pool: POOL,
    slots: SLOTS,
    idle_chunk: 512,
    mixed_chunk: 256,
    steps: 56,
};
const TOPICS: [&str; SLOTS] = [
    "a piano",
    "a windmill",
    "a lens",
    "a compass",
    "a sundial",
    "a spring",
];

fn main() -> Result<()> {
    let dir = env::args_os()
        .nth(1)
        .context("expected Flash Next checkpoint")?;
    let dir = Path::new(&dir);
    let partitioned = env::args_os()
        .skip(2)
        .any(|arg| arg == "--partitioned-projections");
    let prefetched = env::args_os()
        .skip(2)
        .any(|arg| arg == "--prefetched-projections");
    let thin = env::args_os()
        .skip(2)
        .any(|arg| arg == "--thin-projections");
    let fused = env::args_os()
        .skip(2)
        .any(|arg| arg == "--fused-residual-mix");
    let paired = env::args_os()
        .skip(2)
        .any(|arg| arg == "--paired-expert-projections");
    ensure!(
        [partitioned, prefetched, thin, fused, paired]
            .into_iter()
            .filter(|&x| x)
            .count()
            <= 1,
        "test one projection variant at a time"
    );
    let candidate = partitioned || prefetched || thin || fused || paired;
    let devices = env::var("CUDA_VISIBLE_DEVICES")?
        .split(',')
        .map(str::to_owned)
        .collect::<Vec<_>>();
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some()
            && devices.len() == 2
            && devices.iter().all(|d| d.starts_with("GPU-")),
        "expected two Meshify-admitted GPU UUIDs"
    );
    let tokenizer = ChatTokenizer::load_qwen_hybrid(dir)?;
    let generation: Value =
        serde_json::from_reader(File::open(dir.join("generation_config.json"))?)?;
    let stop: Vec<u32> = serde_json::from_value(generation["eos_token_id"].clone())?;
    let limits = Limits {
        context: CONTEXT,
        pool: POOL,
        rows: 512,
        slots: Serving::state_slots(SLOTS),
        rewind: 2,
        cache_encoding: Encoding::Rotated,
        partitioned_projections: partitioned,
        vision: true,
        draft: Some(DraftLimits {
            active_slots: SLOTS,
            depth: 2,
            int8_head: false,
            expert_precision: Default::default(),
        }),
        vram_limit_bytes: None,
        reserve_bytes: 2 << 30,
        workspace_bytes: 1 << 30,
    };
    let begin = Instant::now();
    let mut pipeline = Pipeline::load(dir, &devices, limits, Transport::RequirePeer)?;
    pipeline.set_stable_matmul(true);
    let peers = pipeline.peer_edges();
    let mut model = Serving::new(pipeline, SLOTS)?;
    model.warmup(*stop.first().context("empty EOS list")?)?;
    let load_seconds = begin.elapsed().as_secs_f64();
    let mut cases = Vec::new();
    let mut timings = Vec::new();
    for width in [1, SLOTS] {
        for sample in 0..2 {
            let prompts = (0..width).map(|i| {
                let user = Message::text("user", format!(
                    "Essay {}, entry {}: Explain how {} works in two detailed paragraphs. Use plain text.",
                    sample + 1, i + 1, TOPICS[(sample+i) % TOPICS.len()]
                ));
                let ids = tokenizer.encode(&tokenizer.render(&[user], &[])?)?;
                Ok(ids.into())
            }).collect::<Result<Vec<_>>>()?;
            let mut run = |active, depth| -> Result<_> {
                model.schedule(&[], &[], &[])?;
                model.select_partitioned_projections(active && partitioned)?;
                model.select_prefetched_projections(
                    thin || fused || paired || (active && prefetched),
                )?;
                model.select_thin_projections(active && thin)?;
                model.select_fused_residual_mix(active && fused)?;
                model.select_paired_expert_projections(active && paired)?;
                let begin = Instant::now();
                let result = spec_replay::decode(&mut model, &prompts, &stop, depth, REPLAY)?;
                Ok((result, begin.elapsed().as_secs_f64()))
            };
            let old_before = candidate.then(|| run(false, 2)).transpose()?;
            let (plain, target_seconds) = run(candidate, 0)?;
            let (one, _) = run(candidate, 1)?;
            let (two, draft_seconds) = run(candidate, 2)?;
            let (repeat, _) = run(candidate, 0)?;
            let old_after = candidate.then(|| run(false, 2)).transpose()?;
            timings.push(json!({
                "width": width, "sample": sample,
                "target_seconds": target_seconds,
                "draft_seconds": draft_seconds,
                "unpartitioned_seconds": old_before.as_ref().zip(old_after.as_ref())
                    .map(|(before, after)| [before.1, after.1]),
            }));
            for i in 0..width {
                cases.push(json!({
                    "width": width, "sample": sample, "lane": i, "prompt_tokens": prompts[i].len(),
                    "target_exact": plain[i].ids == repeat[i].ids,
                    "depth_one": spec_replay::compare(&plain[i], &one[i]),
                    "depth_two": spec_replay::compare(&plain[i], &two[i]),
                    "unpartitioned_exact": old_before.as_ref().zip(old_after.as_ref())
                        .map(|(before, after)| before.0[i].ids == two[i].ids
                            && before.0[i].ids == after.0[i].ids),
                }));
            }
        }
    }
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({
            "comparison_complete": true, "load_seconds": load_seconds, "verified_peer": peers,
            "partitioned_projections": partitioned,
            "prefetched_projections": prefetched,
            "thin_projections": thin,
            "paired_expert_projections": paired,
            "context": CONTEXT, "kv_tokens": POOL, "cases": cases, "timings": timings,
        }),
    )?;
    Ok(())
}
