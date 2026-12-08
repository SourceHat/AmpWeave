#![cfg(feature = "native")]

use ampweave_core::{
    ampweave::Checkpoint,
    model::SnapshotSeal,
    scheduler::{Batch, RequestId, ScoreRow, SnapshotKey, Work},
};
use ampweave_cuda::native::{Gpu, inkling::InklingRunner};
use anyhow::{Context, Result, ensure};
use std::path::PathBuf;

#[test]
#[ignore = "requires an admitted CUDA GPU and a complete AmpWeave checkpoint"]
fn cold_and_restored_prefix_logits_are_bit_identical() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("AMPWEAVE_CHECKPOINT").context("checkpoint path")?);
    let gpu = Gpu::open_ampweave(&std::env::var("CUDA_VISIBLE_DEVICES")?)?;
    let seal = SnapshotSeal::read(&root.join("snapshot.lock.json"))?;
    let model = Checkpoint::open(&root, &seal)?;
    let warmup_token = model.config.eos_token_id;
    let mut runner = InklingRunner::load(gpu, model, 2048, 4096, 2, 256, Some(32_u64 << 30))?;
    runner.warmup(warmup_token)?;
    let launch = |r: &mut InklingRunner, id, start, count, pages: Vec<u32>, logits| {
        r.forward(&Batch {
            epoch: 0,
            items: vec![Work {
                id,
                start_pos: start,
                tokens: (start..start + count)
                    .map(|i| 17 + (i % 19) as u32)
                    .collect(),
                pages: pages.into(),
                logits,
                prefill: true,
                save_state: false,
            }],
        })
    };
    runner.schedule(&[1], &[], &[])?;
    // Past one full local ring, the snapshot has both wrapped ring rows and
    // convolution history. The restored request writes to a different global page.
    let aligned = 1280;
    for base in (0..aligned).step_by(256) {
        launch(
            &mut runner,
            1,
            base,
            256,
            (0..=(base as u32 / 256)).collect(),
            false,
        )?;
    }
    let prefix = SnapshotKey {
        request: 1,
        tokens: aligned,
    };
    runner.snapshot(prefix)?;
    let cold = launch(&mut runner, 1, aligned, 63, vec![0, 1, 2, 3, 4, 5], true)?;
    runner.schedule(&[2], &[(2, prefix)], &[prefix])?;
    let warm = launch(&mut runner, 2, aligned, 63, vec![0, 1, 2, 3, 4, 6], true)?;
    ensure!(cold.len() == 1 && warm.len() == 1 && cold[0].1.len() == warm[0].1.len());
    ensure!(
        cold[0]
            .1
            .iter()
            .zip(&warm[0].1)
            .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()),
        "cold and restored Inkling logits differ"
    );
    runner.schedule(&[2, 3], &[(3, prefix)], &[prefix])?;
    launch(&mut runner, 3, aligned, 63, vec![0, 1, 2, 3, 4, 7], false)?;
    for pos in aligned + 63..aligned + 65 {
        let next = |id, page, prefill| Batch {
            epoch: 0,
            items: vec![Work {
                id,
                start_pos: pos,
                tokens: vec![17 + (pos % 19) as u32],
                pages: vec![0, 1, 2, 3, 4, page].into(),
                logits: true,
                prefill,
                save_state: false,
            }],
        };
        let graph = runner.forward(&next(2, 6, false))?;
        let eager = runner.forward(&next(3, 7, true))?;
        ensure!(
            runner.has_decode_replay(),
            "Inkling did not capture its decode graph"
        );
        ensure!(
            graph[0]
                .1
                .iter()
                .zip(&eager[0].1)
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "replay changed decode logits at position {pos}"
        );
    }
    let pos = aligned + 65;
    let decode = |id, page, prefill| Batch {
        epoch: 0,
        items: vec![Work {
            id,
            start_pos: pos,
            tokens: vec![17 + (pos % 19) as u32],
            pages: vec![0, 1, 2, 3, 4, page].into(),
            logits: true,
            prefill,
            save_state: false,
        }],
    };
    let eager = runner.forward(&decode(3, 7, true))?;
    let expected = eager[0]
        .1
        .iter()
        .enumerate()
        .reduce(|a, b| if b.1 > a.1 { b } else { a })
        .context("missing eager logits")?
        .0 as u32;
    runner.enable_gpu_greedy()?;
    let greedy = runner.score(&decode(2, 6, false), true)?;
    ensure!(
        matches!(greedy[0].1,ScoreRow::Greedy(id) if id==expected),
        "device greedy selection differs from eager logits"
    );

    // Make a short reference, then reuse the slots and interleave two distinct
    // prompts. The second request must not overwrite the first one's page map.
    runner.schedule(&[4], &[], &[])?;
    launch(&mut runner, 4, 0, 256, vec![8], false)?;
    let alone = launch(&mut runner, 4, 256, 63, vec![8, 9], true)?;
    runner.schedule(&[5, 6], &[], &[])?;
    launch(&mut runner, 5, 0, 256, vec![10], false)?;
    runner.forward(&Batch {
        epoch: 0,
        items: vec![Work {
            id: 6,
            start_pos: 0,
            tokens: (0..256).map(|i| 40 + (i % 13) as u32).collect(),
            pages: vec![12].into(),
            logits: false,
            prefill: true,
            save_state: false,
        }],
    })?;
    let interleaved = launch(&mut runner, 5, 256, 63, vec![10, 11], true)?;
    ensure!(
        alone[0].1.len() == interleaved[0].1.len()
            && alone[0]
                .1
                .iter()
                .zip(&interleaved[0].1)
                .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()),
        "reuse or interleaving changed Inkling page-table results"
    );

    // Use the same two prompts in fresh slots and compare each selected token
    // with CPU selection over the unpadded rows.
    let pair = |first: RequestId, page: u32| Batch {
        epoch: 0,
        items: (0..2)
            .map(|i| Work {
                id: first + i,
                start_pos: 0,
                tokens: (0..32).map(|j| 13 + (j % 17) + 23 * i as u32).collect(),
                pages: vec![page + i as u32].into(),
                logits: true,
                prefill: true,
                save_state: false,
            })
            .collect(),
    };
    runner.schedule(&[7, 8], &[], &[])?;
    let cpu = runner.forward(&pair(7, 0))?;
    runner.schedule(&[9, 10], &[], &[])?;
    let device = runner.score(&pair(9, 2), true)?;
    ensure!(cpu.len() == 2 && device.len() == 2);
    for ((original, logits), (served, winner)) in cpu.into_iter().zip(device) {
        let expected = logits
            .iter()
            .enumerate()
            .reduce(|a, b| if b.1 > a.1 { b } else { a })
            .context("missing concurrent logits")?
            .0 as u32;
        ensure!(
            served == original + 2 && matches!(winner, ScoreRow::Greedy(id) if id == expected),
            "batched device greedy selection differs from eager logits"
        );
    }
    Ok(())
}
