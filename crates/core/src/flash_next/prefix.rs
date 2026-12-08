use crate::{
    glm5::placement::InsufficientBudget,
    scheduler::{InklingPrefixPolicy, RecurrentPrefixRetention},
};
use anyhow::{Context, Result, ensure};

pub const MAX_STATE_SLOTS: usize = 64;

pub fn state_slots(active: usize, retained: RecurrentPrefixRetention) -> Result<usize> {
    ensure!(
        retained.exact != 0 || retained.anchors == 0,
        "edited checkpoints require retained exact prefixes"
    );
    let states = active
        .checked_add(retained.exact)
        .and_then(|n| n.checked_add(retained.anchors))
        .and_then(|n| n.checked_add(usize::from(retained.exact != 0)))
        .context("Flash Next prefix state slots overflow")?;
    ensure!(
        active > 0 && states <= MAX_STATE_SLOTS,
        "Flash Next needs {states} state slots for {active} requests, {} exact prefixes and {} edit checkpoints; supports up to {MAX_STATE_SLOTS} total state slots",
        retained.exact,
        retained.anchors,
    );
    Ok(states)
}

/// Select a feasible prefix quota before allocating the model. The placement
/// callback receives the total number of active, retained and staging slots.
/// Protect the exact quota before assigning remaining room to edit checkpoints.
pub fn choose<T>(
    active: usize,
    exact: Option<usize>,
    adaptive: bool,
    context: usize,
    mut place: impl FnMut(usize) -> Result<T>,
) -> Result<(RecurrentPrefixRetention, T)> {
    let disabled = RecurrentPrefixRetention::exact(0);
    let active_states = state_slots(active, disabled)?;
    let room = MAX_STATE_SLOTS.saturating_sub(active_states + 1);
    let default = InklingPrefixPolicy::EXACT_LIMIT.min(room);
    if let Some(entries) = exact.or_else(|| (!adaptive).then_some(default)) {
        let retained = RecurrentPrefixRetention::exact(entries);
        let plan = place(state_slots(active, retained)?)
            .with_context(|| format!("place Flash Next with {entries} retained prefixes"))?;
        return Ok((retained, plan));
    }
    let preferred = active.max(default);
    let can_anchor = context > RecurrentPrefixRetention::MIN_ANCHORED_PREFIX;
    let target = (preferred * (1 + usize::from(can_anchor))).min(room);
    for total in (1..=target).rev() {
        let retained = RecurrentPrefixRetention {
            exact: preferred.min(total),
            anchors: total.saturating_sub(preferred),
        };
        match place(state_slots(active, retained)?) {
            Ok(plan) => return Ok((retained, plan)),
            Err(e) if e.is::<InsufficientBudget>() => {}
            Err(e) => return Err(e),
        }
    }
    let plan = place(active_states).context("place Qwen4 with no retained prefixes")?;
    Ok((disabled, plan))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glm5::placement::{Budget, partition};

    #[test]
    fn automatic_quota_uses_the_largest_fitting_plan() -> Result<()> {
        let planner = |available| {
            move |states| {
                partition(
                    &[80],
                    &[Budget {
                        available,
                        fixed: 100 + 2 * states as u64,
                    }],
                )
                .context("plan trunk")
            }
        };
        let exact = RecurrentPrefixRetention::exact;
        assert_eq!(choose(4, None, true, 16_384, planner(198))?.0, exact(4));
        assert_eq!(choose(4, None, true, 16_384, planner(196))?.0, exact(3));
        assert_eq!(choose(4, None, true, 16_384, planner(194))?.0, exact(2));
        assert_eq!(choose(4, None, true, 16_384, planner(188))?.0, exact(0));
        assert!(
            choose(4, None, true, 16_384, planner(187))
                .unwrap_err()
                .is::<InsufficientBudget>()
        );
        assert!(
            choose(4, Some(4), true, 16_384, planner(196))
                .unwrap_err()
                .is::<InsufficientBudget>()
        );
        assert_eq!(choose(4, Some(0), true, 16_384, planner(198))?.0, exact(0));
        assert_eq!(choose(4, None, false, 65_536, planner(198))?.0, exact(2));
        for (budget, count, anchors) in [(206, 4, 4), (202, 4, 2), (198, 4, 0), (194, 2, 0)] {
            assert_eq!(
                choose(4, None, true, 65_536, planner(budget))?.0,
                RecurrentPrefixRetention {
                    exact: count,
                    anchors
                },
            );
        }
        assert_eq!(choose(4, Some(4), true, 65_536, planner(206))?.0, exact(4),);
        Ok(())
    }

    #[test]
    fn invalid_model_or_geometry_is_not_a_capacity_fallback() {
        let mut calls = 0;
        let result = choose(4, None, true, 65_536, |_| -> Result<()> {
            calls += 1;
            anyhow::bail!("invalid checkpoint")
        });
        assert_eq!(calls, 1);
        assert_eq!(result.unwrap_err().to_string(), "invalid checkpoint");
        assert!(state_slots(4, RecurrentPrefixRetention::exact(usize::MAX)).is_err());
    }

    #[test]
    fn large_batches_leave_only_the_available_prefix_states() -> Result<()> {
        for adaptive in [false, true] {
            assert_eq!(
                choose(62, None, adaptive, 131_072, Ok)?,
                (RecurrentPrefixRetention::exact(1), MAX_STATE_SLOTS),
            );
            assert_eq!(
                choose(MAX_STATE_SLOTS, None, adaptive, 131_072, Ok)?,
                (RecurrentPrefixRetention::exact(0), MAX_STATE_SLOTS),
            );
        }
        assert!(choose(62, Some(2), true, 131_072, Ok).is_err());
        Ok(())
    }
}
