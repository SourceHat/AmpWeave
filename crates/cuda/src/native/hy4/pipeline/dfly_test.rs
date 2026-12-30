//! Exercise the full released drafter on a small resident subset of the target.
use super::*;
use half::bf16;
use serde_json::json;
use std::{env, fs::OpenOptions, os::unix::fs::OpenOptionsExt, path::PathBuf, time::Instant};

#[test]
#[ignore = "requires one admitted CUDA GPU and the original HY4 and DFly2 packs"]
fn original_draft_survives_prefix_fork_and_partial_target_commit() -> Result<()> {
    let started = Instant::now();
    let dir = |name| -> Result<PathBuf> { Ok(PathBuf::from(env::var(name)?)) };
    let job = crate::gpu_job_id()?;
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        !job.is_empty() && device.starts_with("GPU-") && !device.contains(','),
        "expected one admitted GPU"
    );
    let checkpoint = Checkpoint::open(
        &dir("AMPWEAVE_HY4_FIXED")?,
        &dir("AMPWEAVE_HY4_EXPERTS")?,
        &dir("AMPWEAVE_HY4_ENGRAM")?,
    )?;
    let t = &checkpoint.text;
    let mut draft = Draft::open(&dir("AMPWEAVE_HY4_DRAFT")?, t)?;
    let selected = [0, 1]
        .into_iter()
        .chain(draft.config.target_kv_layers.iter().copied())
        .collect::<Vec<_>>();
    let count = selected.len();
    // Use the same fixed-width verification path as a serving rank with DFly2.
    let small_matmul = env::var("AMPWEAVE_HY4_PROBE_MATMUL_WIDTH")
        .map_or(Ok(VERIFY_ROWS), |n| n.parse::<usize>())?;
    let mut gpu = Gpu::open_ampweave(&device)?;
    gpu.full_precision_reduction(true)?;
    gpu.set_small_matmul_width(small_matmul)?;
    let embed = Embedding::load(&gpu, &checkpoint)?;
    let head = Head::load(&gpu, &checkpoint)?;
    let window = WindowShape::new(t.sliding_window.min(4096), 6, 2 * PAGE, 4096)?;
    let pool = 10 * PAGE;
    let layers = selected
        .iter()
        .map(|&i| DecoderLayer::load(&gpu, &checkpoint, i))
        .collect::<Result<Vec<_>>>()?;
    let caches = layers
        .iter()
        .map(|l| l.cache(&gpu, pool, window))
        .collect::<Result<Vec<_>>>()?;
    let work = DecoderLayer::shared_workspace(
        &gpu,
        &layers,
        2 * PAGE,
        t.compressed_indexer_compress_ratio * t.compressed_indexer_group_topk,
        window.width(),
    )?;
    let ranks = vec![Rank {
        layers,
        caches,
        work,
        gpu,
    }];
    let plan = vec![Stage {
        layers: 0..count,
        estimated_bytes: 0,
    }];
    // Only this fixture has a noncontiguous trunk. Cache and draft rank
    // references use the compact fixture's local layer indices.
    draft.config.target_kv_layers = (2..count).collect();
    let runtime = dfly::Runtime::load(&ranks, &plan, &draft, 2)?;
    let mut model = Pipeline {
        embed,
        head,
        draft: Some(runtime),
        draft_contexts: None,
        ranks,
        plan,
        attention: selected.iter().map(|&i| t.layer_types[i]).collect(),
        window,
        pool,
        group: t.compressed_indexer_compress_ratio,
        budget: t.compressed_indexer_group_topk,
        vocab: t.vocab_size,
        eos: t.eos_token_id,
        model_context: t.max_position_embeddings,
        lookback: t.engram_max_ngram_size - 1,
        decode_reads: DecodeReads::Grouped,
        stable_prefill_reads: false,
        preserve_prefill_lanes: false,
        transfers: Transfers {
            mode: Transport::Host,
            draft_paths: Default::default(),
        },
    };
    model.enable_draft_contexts(&draft.config)?;
    let load_seconds = started.elapsed().as_secs_f64();
    let tokens = [0, 1].map(|lane| {
        (0..PAGE)
            .map(|i| (1000 + 17 * i + 31 * lane) as u32)
            .collect::<Vec<_>>()
    });
    let seed_pages = [[1], [2]];
    let seed = (0..2)
        .map(|lane| Segment {
            slot: lane,
            start: 0,
            preceding: &[],
            tokens: &tokens[lane],
            pages: &seed_pages[lane],
            positions: None,
            score: Score::Last,
        })
        .collect::<Vec<_>>();
    let anchor = model.verify_greedy(&seed, |rows| {
        ensure!(rows.iter().all(Option::is_some), "invalid HY4 fixture seed");
        Ok(vec![PAGE, PAGE])
    })?;
    let anchor = [
        anchor[0].context("first HY4 seed")?,
        anchor[1].context("second HY4 seed")?,
    ];
    model.fork_prefix(0, 2)?;
    model.fork_prefix(1, 3)?;
    let req = |base| {
        (0..2)
            .map(|i| (base + i, PAGE, anchor[i]))
            .collect::<Vec<_>>()
    };
    let width = draft.config.block_size;
    let proposals = model.propose(&req(0), width)?;
    let forked = model.propose(&req(2), width)?;
    ensure!(
        proposals == forked && proposals.iter().all(|p| p.len() == width - 1),
        "DFly2 prefix fork changed its predictions"
    );
    let block = (0..2)
        .map(|i| {
            std::iter::once(anchor[i])
                .chain(proposals[i].iter().copied())
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let owned: [[u32; 2]; 4] = [[1, 3], [2, 4], [1, 5], [2, 6]];
    let kept = [1, 2];
    let step = |slot_base: usize, take_trial: bool| {
        (0..2)
            .map(|i| Segment {
                slot: slot_base + i,
                start: PAGE,
                preceding: &tokens[i][PAGE - model_lookback(t)..],
                tokens: &block[i][..if take_trial { width } else { kept[i] }],
                pages: owned[slot_base + i].as_slice(),
                positions: None,
                score: Score::All,
            })
            .collect::<Vec<_>>()
    };
    let trial = model.verify_greedy(&step(0, true), |_| Ok(kept.to_vec()))?;
    let clean = model.verify_greedy(&step(2, false), |_| Ok(kept.to_vec()))?;
    let mut rms = 0_f64;
    for (i, &n) in kept.iter().enumerate() {
        ensure!(
            model.position(i) == Some(PAGE + n),
            "HY4 partial commit changed its cursor"
        );
        let (g, a) = model.draft_hidden(i).context("missing accepted anchor")?;
        let (_, b) = model.draft_hidden(i + 2).context("missing clean anchor")?;
        let a = g.download(a)?;
        let b = g.download(b)?;
        let (square, energy) = a.iter().zip(b).fold((0_f64, 0_f64), |(d, n), (&a, b)| {
            let a = f64::from(bf16::from_bits(a).to_f32());
            let b = f64::from(bf16::from_bits(b).to_f32());
            (d + (a - b).powi(2), n + b * b)
        });
        rms = rms.max((square / energy.max(1e-20)).sqrt());
    }
    let exact = trial[..1] == clean[..1] && trial[width..width + 2] == clean[1..];
    let passed = exact && rms <= 0.01;
    let output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o640)
        .open(dir("AMPWEAVE_HY4_REPORT")?)?;
    serde_json::to_writer_pretty(
        output,
        &json!({
            "passed":passed, "released_target_layers":count, "released_draft_layers": count - 2,
            "load_seconds":load_seconds, "requests":2, "proposal_count":2 * (width - 1),
            "prefix_fork_exact":true, "scored_committed_tokens_exact":exact,
        "small_matmul_width":small_matmul,
            "anchor_relative_rms":rms, "seconds":started.elapsed().as_secs_f64(),
        }),
    )?;
    ensure!(
        passed,
        "HY4 partial verification differs from the clean target"
    );
    Ok(())
}

fn model_lookback(t: &ampweave_core::hy4::Text) -> usize {
    t.engram_max_ngram_size - 1
}
