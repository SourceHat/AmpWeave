#![cfg(feature = "native")]

use ampweave_core::{
    ampweave::{Budget, Checkpoint},
    model::SnapshotSeal,
    scheduler::{InklingPrefixPolicy, Pending, PromptTokens, RequestId, Scheduler, SnapshotKey},
};
use ampweave_cuda::native::{Gpu, inkling::InklingRunner};
use anyhow::{Context, Result, ensure};
use std::{io::Write, path::PathBuf, time::Instant};

struct Prefill {
    cached: usize,
    source: Option<SnapshotKey>,
    logits: Vec<f32>,
    seconds: f64,
}

fn prefill(
    runner: &mut InklingRunner,
    scheduler: &mut Scheduler,
    id: RequestId,
    prompt: PromptTokens,
    scope: u8,
) -> Result<Prefill> {
    let now = Instant::now();
    scheduler
        .submit(Pending {
            id,
            prompt,
            max_output: 1,
            scope: [scope; 32],
            received: now,
        })
        .map_err(|e| anyhow::anyhow!("fixture admission: {e:?}"))?;
    let mut admission = None;
    loop {
        let turn = scheduler.next_turn()?;
        let restore: Vec<_> = turn
            .admitted
            .iter()
            .filter_map(|a| a.restore_state.map(|key| (a.id, key)))
            .collect();
        if let Some(a) = turn.admitted.first() {
            ensure!(a.id == id && admission.is_none());
            admission = Some((a.cached_tokens, a.restore_state));
        }
        let (live, retained) = scheduler.state_owners();
        runner.schedule(&live, &restore, &retained)?;
        let batch = turn
            .batch
            .context("fixture stopped before returning logits")?;
        let rows = runner.forward(&batch)?;
        for item in &batch.items {
            if let Some(key) = item.snapshot_key() {
                runner.snapshot(key)?;
            }
        }
        scheduler.completed(batch)?;
        if let Some((request, logits)) = rows.into_iter().next() {
            ensure!(request == id);
            let (cached, source) = admission.context("fixture request was not admitted")?;
            scheduler.finish(id);
            return Ok(Prefill {
                cached,
                source,
                logits,
                seconds: now.elapsed().as_secs_f64(),
            });
        }
    }
}

fn exact(a: &Prefill, b: &Prefill) -> bool {
    a.logits.len() == b.logits.len()
        && a.logits
            .iter()
            .zip(&b.logits)
            .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits())
}

#[test]
#[ignore = "requires an admitted CUDA GPU and a complete AmpWeave checkpoint"]
fn edited_tail_restores_the_same_logits_as_cold_prefill() -> Result<()> {
    const CONTEXT: usize = 32_768;
    const POOL: usize = 65_536;
    const TOKENS: usize = 16_832;
    const ANCHOR: usize = 12_544;
    const FINAL: usize = 16_640;
    let root = PathBuf::from(std::env::var_os("AMPWEAVE_CHECKPOINT").context("checkpoint path")?);
    let gpu = Gpu::open_ampweave(&std::env::var("CUDA_VISIBLE_DEVICES")?)?;
    let seal = SnapshotSeal::read(&root.join("snapshot.lock.json"))?;
    let checkpoint = Checkpoint::open(&root, &seal)?;
    let policy = InklingPrefixPolicy::EditedTail;
    let bytes = |p: InklingPrefixPolicy| {
        Budget::new(
            &checkpoint.config.text_config,
            checkpoint.manifest.weight_bytes,
            CONTEXT,
            POOL,
            2,
            p.rings(),
            0,
        )
        .map(|budget| budget.required())
    };
    let additional_ring_bytes = bytes(policy)? - bytes(InklingPrefixPolicy::Exact)?;
    let eos = checkpoint.config.eos_token_id;
    let mut runner = InklingRunner::load_with_prefix_policy(
        gpu,
        checkpoint,
        CONTEXT,
        POOL,
        2,
        256,
        Some(36_u64 << 30),
        policy,
    )?;
    runner.warmup(eos)?;
    let mut scheduler =
        Scheduler::new_inkling_with_prefix_policy(POOL, 2, CONTEXT, CONTEXT, policy)?;
    scheduler.set_chunks(256, 256)?;

    let original: PromptTokens = (0..TOKENS).map(|i| 17 + (i % 29) as u32).collect();
    let mut edited = original.to_vec();
    edited[16_380] = 414;
    let edited = PromptTokens::from(edited);
    let cold = prefill(&mut runner, &mut scheduler, 1, edited.clone(), 2)?;
    let fresh = prefill(&mut runner, &mut scheduler, 2, original.clone(), 1)?;
    let repeat = prefill(&mut runner, &mut scheduler, 3, original, 1)?;
    let branch = prefill(&mut runner, &mut scheduler, 4, edited, 1)?;
    ensure!(
        cold.cached == 0 && fresh.cached == 0,
        "expected isolated cold prefixes"
    );
    ensure!(
        repeat.cached == FINAL
            && repeat.source
                == Some(SnapshotKey {
                    request: 2,
                    tokens: FINAL
                }),
        "exact checkpoint changed"
    );
    ensure!(
        branch.cached == ANCHOR
            && branch.source
                == Some(SnapshotKey {
                    request: 2,
                    tokens: ANCHOR
                }),
        "edited prompt did not restore its anchor"
    );
    ensure!(exact(&fresh, &repeat), "exact checkpoint changed logits");
    ensure!(exact(&cold, &branch), "edited checkpoint changed logits");

    if let Some(path) = std::env::var_os("AMPWEAVE_BRANCH_REPORT") {
        let receipt = format!(
            "{{\"passed\":true,\"tokens\":{TOKENS},\"exact_cached\":{FINAL},\"edited_cached\":{ANCHOR},\"additional_ring_bytes\":{additional_ring_bytes},\"cold_seconds\":{},\"edited_seconds\":{}}}\n",
            cold.seconds, branch.seconds,
        );
        std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(path)?
            .write_all(receipt.as_bytes())?;
    }
    Ok(())
}
