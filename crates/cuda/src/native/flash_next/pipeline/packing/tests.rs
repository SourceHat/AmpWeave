use super::*;
use crate::native::inkling_q8::Encoding;
use serde_json::json;
use std::{hint::black_box, time::Instant};

const LIMITS: Limits = Limits {
    context: 262_144,
    pool: 1_356_032,
    rows: 512,
    slots: 9,
    rewind: 2,
    cache_encoding: Encoding::Rotated,
    partitioned_projections: false,
    vision: false,
    draft: None,
    vram_limit_bytes: None,
    reserve_bytes: 0,
    workspace_bytes: 0,
};

fn segment(slot: usize, position: usize, rows: usize, pages: PageIds) -> Segment<'static> {
    Segment {
        preceding: &[],
        tokens: &[17, 19, 23][..rows],
        position,
        slot,
        pages,
        reset: false,
        score: true,
    }
}

#[test]
fn checked_pages_cover_a_shorter_view_and_unchanged_peers() -> Result<()> {
    let a = segment(0, 2 * PAGE - 2, 3, vec![0, 1, 2].into());
    let b = segment(1, 2 * PAGE - 2, 1, vec![0, 3].into());
    let initial = Packed::new(LIMITS, &[a.clone(), b.clone()], None)?;
    // Commit one token of the draft and omit the speculative next page.
    let later = segment(0, 2 * PAGE - 1, 1, a.pages.prefix(2).unwrap());
    let jobs = [b, later];
    let derived = Packed::new(LIMITS, &jobs, Some(&initial.checked))?;
    assert!(Rc::ptr_eq(&derived.checked, &initial.checked));
    let independent = Packed::new(LIMITS, &jobs, None)?;
    assert_eq!(derived.ids, independent.ids);
    assert_eq!(derived.rows, independent.rows);
    assert_eq!(derived.positions, independent.positions);
    Ok(())
}

#[test]
fn changed_tables_or_earlier_writes_still_reject_aliased_pages() -> Result<()> {
    let a = segment(0, PAGE + 7, 1, vec![0, 1].into());
    let b = segment(1, PAGE + 7, 1, vec![0, 2].into());
    let initial = Packed::new(LIMITS, &[a.clone(), b.clone()], None)?;
    let earlier = segment(0, PAGE - 1, 1, a.pages.prefix(1).unwrap());
    let changed = segment(1, b.position, 1, a.pages.clone());
    let duplicate = segment(1, 2 * PAGE + 7, 1, vec![0, 0, 3].into());
    for jobs in [[earlier, b], [a.clone(), changed], [a, duplicate]] {
        assert_eq!(
            Packed::new(LIMITS, &jobs, Some(&initial.checked))
                .err()
                .unwrap()
                .to_string(),
            "aliased Flash Next page"
        );
    }
    Ok(())
}

#[test]
fn dense_and_sparse_checks_keep_prefix_sharing_and_reject_outside_pool() -> Result<()> {
    let dense = Limits {
        context: 4 * PAGE,
        pool: 4 * PAGE,
        ..LIMITS
    };
    let a = segment(0, PAGE + 7, 1, vec![0, 1].into());
    let b = segment(1, PAGE + 7, 1, vec![0, 2].into());
    for limits in [LIMITS, dense] {
        let valid = Packed::new(limits, &[a.clone(), b.clone()], None)?;
        let conflict = segment(1, b.position, 1, a.pages.clone());
        let outside = segment(
            1,
            b.position,
            1,
            vec![0, (limits.pool / PAGE) as u32].into(),
        );
        for (job, error) in [
            (conflict, "aliased Flash Next page"),
            (outside, "Flash Next page outside the KV pool"),
        ] {
            assert_eq!(
                Packed::new(limits, &[a.clone(), job], Some(&valid.checked))
                    .err()
                    .unwrap()
                    .to_string(),
                error,
            );
        }
    }
    let too_far = [segment(1, b.position, 1, vec![0, 4].into())];
    let previous = Packed::new(LIMITS, &too_far, None)?;
    assert!(Packed::new(dense, &too_far, Some(&previous.checked)).is_err());
    Ok(())
}

#[test]
fn steady_decode_reuses_the_check_until_a_page_is_added() -> Result<()> {
    let mut checks = PageChecks::default();
    let a = segment(0, 2 * PAGE - 2, 1, vec![0, 1].into());
    let b = segment(1, PAGE + 4, 1, vec![0, 2].into());
    let first = checks.pack(LIMITS, &[a.clone(), b.clone()], None)?;
    let next = segment(0, a.position + 1, 1, a.pages.clone());
    let steady = checks.pack(LIMITS, &[b.clone(), next], None)?;
    assert!(Rc::ptr_eq(&steady.checked, &first.checked));

    let conflict = segment(0, 2 * PAGE, 1, vec![0, 1, 2].into());
    assert!(checks.pack(LIMITS, &[conflict, b.clone()], None).is_err());
    let extended = segment(0, 2 * PAGE, 1, vec![0, 1, 3].into());
    let advanced = checks.pack(LIMITS, &[extended.clone(), b], None)?;
    assert!(!Rc::ptr_eq(&advanced.checked, &steady.checked));
    let next = segment(0, extended.position + 1, 1, extended.pages);
    let reused = checks.pack(LIMITS, &[next], None)?;
    assert!(Rc::ptr_eq(&reused.checked, &advanced.checked));
    Ok(())
}

#[test]
#[ignore = "CPU page packing benchmark"]
fn benchmark_reused_page_checks() -> Result<()> {
    fn pass(
        limits: Limits,
        stages: &[Vec<Segment<'_>>],
        previous: &mut Option<PageChecks>,
    ) -> Result<()> {
        for jobs in &stages[1..] {
            let jobs = black_box(jobs);
            let packed = match previous {
                Some(checks) => checks.pack(limits, jobs, None)?,
                None => Packed::new(limits, jobs, None)?,
            };
            black_box(packed);
        }
        Ok(())
    }

    let limits = Limits {
        context: 524_288,
        ..LIMITS
    };
    let cases = [
        ("single_2k", &[8][..], false),
        (
            "six_full_pool",
            &[1024, 1024, 1024, 1024, 1024, 177][..],
            false,
        ),
        ("six_shared_262k", &[1024; 6][..], true),
        ("four_shared_475k", &[1856; 4][..], true),
    ];
    for (name, lengths, shared) in cases {
        let mut next = 0u32;
        let initial = lengths
            .iter()
            .enumerate()
            .map(|(slot, &pages)| {
                let ids = if shared {
                    (0..(pages - 1) as u32)
                        .chain([(pages - 1 + slot) as u32])
                        .collect()
                } else {
                    let start = next;
                    next += pages as u32;
                    (start..next).collect()
                };
                segment(slot, pages * PAGE - 4, 1, ids)
            })
            .collect::<Vec<_>>();
        let mut stages = vec![initial.clone()];
        for (advance, rows) in [(0, 1), (1, 1), (0, 3), (1, 2)] {
            stages.push(
                initial
                    .iter()
                    .map(|j| segment(j.slot, j.position + advance, rows, j.pages.clone()))
                    .collect(),
            );
        }
        let input = Packed::new(limits, &initial, None)?;
        for jobs in &stages[1..] {
            let reference = Packed::new(limits, jobs, None)?;
            let candidate = Packed::new(limits, jobs, Some(&input.checked))?;
            assert!(Rc::ptr_eq(&candidate.checked, &input.checked));
            assert_eq!(candidate.ids, reference.ids);
            assert_eq!(candidate.positions, reference.positions);
            assert_eq!(candidate.rows, reference.rows);
        }
        let mut micros = [[0.; 6]; 3];
        let iterations = if lengths.len() > 1 { 96 } else { 1024 };
        // Alternate arms on every sample to avoid grouping cold and warm runs.
        #[expect(clippy::needless_range_loop)]
        for sample in 0..6 {
            for (arm, reuse) in [false, true, false].into_iter().enumerate() {
                let mut previous = reuse.then(|| PageChecks(Some(Rc::clone(&input.checked))));
                pass(limits, &stages, &mut previous)?;
                let start = Instant::now();
                for _ in 0..iterations {
                    pass(limits, &stages, &mut previous)?;
                }
                micros[arm][sample] = start.elapsed().as_secs_f64() * 1e6 / iterations as f64;
            }
        }
        println!(
            "AMPWEAVE_PACK {}",
            json!({
                "name": name, "lanes": lengths.len(), "referenced_pages": lengths.iter().sum::<usize>(),
                "turns_per_iteration": stages.len() - 1, "iterations": iterations, "microseconds": micros,
            })
        );
    }
    Ok(())
}
