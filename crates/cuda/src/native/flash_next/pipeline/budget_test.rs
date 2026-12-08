use super::*;
use ampweave_core::glm5::placement::InsufficientBudget;

#[test]
fn mixed_verification_has_space_for_a_full_prompt_chunk_and_all_proposals() {
    assert_eq!(Limits::serving_batch_rows(128, 192, 5, 2, true), 204);
    assert_eq!(Limits::serving_batch_rows(128, 192, 5, 8, true), 228);
    assert_eq!(Limits::serving_batch_rows(128, 192, 5, 2, false), 196);
    assert_eq!(Limits::serving_batch_rows(128, 192, 5, 0, true), 196);
    assert_eq!(Limits::serving_batch_rows(2048, 192, 5, 2, true), 2048);
    assert_eq!(Limits::serving_batch_rows(128, 1, 64, 8, true), 576);
}

#[test]
fn automatic_kv_sizes_slots_and_preserves_prefill_and_prefix_buffers() -> Result<()> {
    let limits = Limits {
        pool: PAGE * 2,
        context: PAGE * 16,
        rows: 512,
        slots: 4,
        rewind: 0,
        cache_encoding: Encoding::Rotated,
        partitioned_projections: false,
        vision: false,
        draft: None,
        vram_limit_bytes: None,
        reserve_bytes: 0,
        workspace_bytes: 0,
    };
    let plan = |available| {
        plan_auto_serving(
            PrefixLaunch {
                active: 4,
                exact: Some(1),
                tune_prefill: true,
                auto_kv: None,
            },
            AutoKv {
                utilization: 1.0,
                tokens_per_slot: Some(PAGE * 4),
            },
            true,
            limits,
            |l| {
                let used = l.workspace_bytes + (l.pool / PAGE + l.slots) as u64 * (1 << 20);
                ensure!(l.context <= l.pool);
                ampweave_core::glm5::placement::partition(
                    &[used],
                    &[Budget {
                        available,
                        fixed: 0,
                    }],
                )
            },
        )
    };
    for (mib, pool, context, states, rows) in [
        (8, 4, 4, 4, 512),
        (16, 12, 12, 4, 512),
        (18, 13, 13, 5, 512),
        (1544, 1026, 16, 6, 1024),
        (1600, 58, 16, 6, 2048),
    ] {
        let (retained, sized, _) = plan(mib << 20)?;
        assert_eq!(retained, RecurrentPrefixRetention::exact(1));
        assert_eq!(
            (sized.pool, sized.context, sized.slots, sized.rows),
            (pool * PAGE, context * PAGE, states, rows)
        );
    }
    assert!(matches!(plan(5 << 20), Err(e) if e.is::<InsufficientBudget>()));
    Ok(())
}

#[test]
#[ignore = "reads a local Qwen4 weight index; no GPU needed"]
fn qwen4_real_checkpoint_prefix_budget() -> Result<()> {
    let path = std::env::var_os("AMPWEAVE_QWEN4_TEST_CHECKPOINT")
        .context("set AMPWEAVE_QWEN4_TEST_CHECKPOINT to a native Qwen4 checkpoint")?;
    let path = Path::new(&path);
    let layout = DecoderLayout::read(path)?;
    ensure!(layout.is_qwen4_moe());
    let archive = layout.open_weights(path)?;
    let limits = Limits {
        context: 16_384,
        pool: 65_536,
        rows: 512,
        slots: 4,
        rewind: 2,
        cache_encoding: Encoding::Rotated,
        partitioned_projections: false,
        vision: false,
        draft: Some(DraftLimits {
            active_slots: 4,
            depth: 2,
            int8_head: false,
            expert_precision: Default::default(),
        }),
        vram_limit_bytes: Some(52 << 30),
        reserve_bytes: 2 << 30,
        workspace_bytes: 1 << 30,
    };
    let tuned = |limits, exact, auto| {
        plan_serving(
            PrefixLaunch {
                active: 4,
                exact,
                tune_prefill: auto,
                auto_kv: None,
            },
            true,
            auto,
            limits,
            |limits| plan_ranks(&layout, &archive, Some(&archive), None, &[64 << 30], limits),
        )
    };
    let plan = |limits, exact| tuned(limits, exact, false);
    let (entries, roomy, ordinary) = plan(limits, None)?;
    assert_eq!(
        (entries, roomy.slots),
        (RecurrentPrefixRetention::exact(4), 9)
    );
    let cap = ordinary[0].estimated_bytes - 1;
    let lower = Limits {
        vram_limit_bytes: Some(cap),
        ..limits
    };
    let (entries, tight, reduced) = plan(lower, None)?;
    assert_eq!(
        (entries, tight.slots),
        (RecurrentPrefixRetention::exact(3), 8)
    );
    assert!(reduced[0].estimated_bytes <= cap);
    assert!(matches!(plan(lower, Some(4)), Err(e) if e.is::<InsufficientBudget>()));
    println!(
        "four_prefix_bytes={} three_prefix_bytes={} tight_cap_bytes={cap}",
        ordinary[0].estimated_bytes, reduced[0].estimated_bytes
    );
    let int8 = Limits {
        draft: limits.draft.map(|d| DraftLimits {
            int8_head: true,
            ..d
        }),
        ..limits
    };
    let (_, _, with_int8) = plan(int8, Some(4))?;
    let added = with_int8[0].estimated_bytes - ordinary[0].estimated_bytes;
    let t = &layout.text;
    assert_eq!(
        added as usize,
        t.vocab_size.next_multiple_of(8) * t.hidden_size
            + 4 * t.vocab_size
            + 4 * (t.hidden_size + 4)
    );
    assert!(matches!(
        plan(Limits { vram_limit_bytes: Some(ordinary[0].estimated_bytes), ..int8 }, Some(4)),
        Err(e) if e.is::<InsufficientBudget>()
    ));
    println!("int8_proposal_head_added_bytes={added}");
    let compact = |precision| Limits {
        draft: limits.draft.map(|d| DraftLimits {
            expert_precision: precision,
            ..d
        }),
        ..limits
    };
    let (_, _, only) = plan(compact(DraftExpertPrecision::Int8), Some(4))?;
    let (_, _, both) = plan(compact(DraftExpertPrecision::Compare), Some(4))?;
    let x = layout.experts;
    let fp16_bank = (6 * x.experts * x.hidden * x.width) as u64;
    let int8_bank = (x.experts * (3 * x.hidden * x.width + 4 * (2 * x.width + x.hidden))) as u64;
    let conversion = 16 << 20;
    assert_eq!(both[0].estimated_bytes - only[0].estimated_bytes, fp16_bank);
    assert_eq!(
        both[0].estimated_bytes - ordinary[0].estimated_bytes,
        int8_bank + conversion
    );
    println!("int8_draft_experts_only_bytes={}", only[0].estimated_bytes);
    let long = Limits {
        context: 65_536,
        ..limits
    };
    let (retained, roomy, with_edits) = plan(long, None)?;
    assert_eq!((retained.exact, retained.anchors, roomy.slots), (4, 4, 13));
    let cap = with_edits[0].estimated_bytes - 1;
    let (retained, tight, reduced) = plan(
        Limits {
            vram_limit_bytes: Some(cap),
            ..long
        },
        None,
    )?;
    assert_eq!((retained.exact, retained.anchors, tight.slots), (4, 3, 12));
    assert!(reduced[0].estimated_bytes <= cap);
    let (retained, pinned, _) = plan(long, Some(4))?;
    assert_eq!(
        (retained, pinned.slots),
        (RecurrentPrefixRetention::exact(4), 9)
    );
    let (old_quota, old_limits, base) = plan(long, None)?;
    let (wide_quota, wide, expanded) = tuned(long, None, true)?;
    let (mid_quota, mid, _) = tuned(
        Limits {
            vram_limit_bytes: Some(expanded[0].estimated_bytes - 1),
            ..long
        },
        None,
        true,
    )?;
    let (tight_quota, tight, _) = tuned(
        Limits {
            vram_limit_bytes: Some(base[0].estimated_bytes),
            ..long
        },
        None,
        true,
    )?;
    assert_eq!((wide.rows, mid.rows, tight.rows), (2048, 1024, 512));
    assert_eq!(wide_quota, old_quota);
    assert_eq!(mid_quota, old_quota);
    assert_eq!(tight_quota, old_quota);
    for option in [wide, mid, tight] {
        assert_eq!(
            (option.pool, option.slots, option.rewind),
            (old_limits.pool, old_limits.slots, old_limits.rewind)
        );
    }
    println!(
        "automatic_prefill_rows=[{},{},{}] prefix_slots={} planned_wide_bytes={}",
        wide.rows, mid.rows, tight.rows, old_limits.slots, expanded[0].estimated_bytes
    );
    println!(
        "four_edit_slots_bytes={} three_edit_slots_bytes={}",
        with_edits[0].estimated_bytes, reduced[0].estimated_bytes
    );
    Ok(())
}
