//! Estimate per-layer residency and find contiguous ranges under device budgets.
use super::{Attention, Checkpoint, DRAFT_REWIND, TEXT};
use crate::ampweave::PAGE;
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::ops::Range;

/// Budget for one already selected GPU. Fixed bytes include its I/O edge,
/// shared working buffers and any headroom specified by the caller.
#[derive(Clone, Copy)]
pub struct Budget {
    pub available: u64,
    pub fixed: u64,
}

#[derive(Debug)]
pub struct InsufficientBudget;

impl std::fmt::Display for InsufficientBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("trunk does not fit the selected GPU budgets")
    }
}

impl std::error::Error for InsufficientBudget {}

#[derive(Debug, Serialize)]
pub struct Stage {
    pub layers: Range<usize>,
    pub estimated_bytes: u64,
}

/// A larger pool may require different layer boundaries. Keep the placement
/// from the largest successful trial, not the one computed for the floor.
pub fn largest_pool<T>(
    floor: usize,
    mut plan: impl FnMut(usize) -> Result<T>,
) -> Result<(usize, T)> {
    let limit = crate::scheduler::MAX_PAGED_KV_TOKENS;
    ensure!(
        (PAGE..=limit).contains(&floor) && floor.is_multiple_of(PAGE),
        "invalid KV floor"
    );
    let mut best = plan(floor)?;
    let (mut low, mut high) = (floor / PAGE, limit / PAGE);
    while low < high {
        let pages = (low + high).div_ceil(2);
        match plan(pages * PAGE) {
            Ok(candidate) => {
                best = candidate;
                low = pages;
            }
            Err(e) if e.is::<InsufficientBudget>() => high = pages - 1,
            Err(e) => return Err(e),
        }
    }
    Ok((low * PAGE, best))
}

#[cfg(test)]
#[test]
fn pool_growth_is_limited_by_each_rank_and_propagates_non_capacity_errors() -> Result<()> {
    let devices = [
        Budget {
            available: 10 * PAGE as u64,
            fixed: 0,
        },
        Budget {
            available: 7 * PAGE as u64,
            fixed: PAGE as u64,
        },
    ];
    let fit = |tokens: usize| partition(&[tokens as u64, tokens as u64], &devices);
    let (tokens, plan) = largest_pool(PAGE, fit)?;
    assert_eq!(tokens, 6 * PAGE);
    assert_eq!(plan[1].estimated_bytes, 7 * PAGE as u64);
    assert!(
        largest_pool(7 * PAGE, fit)
            .unwrap_err()
            .is::<InsufficientBudget>()
    );
    let bad = largest_pool(PAGE, |n| {
        ensure!(n == PAGE, "bad layout");
        Ok(())
    });
    assert_eq!(bad.unwrap_err().to_string(), "bad layout");
    Ok(())
}

/// Original text trunk payload plus allocated cache/state. Working buffers,
/// runtime rounding, and tensors outside the trunk are separate costs.
pub fn estimate_trunk(
    pack: &Checkpoint,
    kv_tokens: usize,
    state_slots: usize,
    q8: bool,
) -> Result<Vec<u64>> {
    let t = &pack.text;
    ensure!(
        (PAGE..=i32::MAX as usize).contains(&kv_tokens)
            && kv_tokens.is_multiple_of(PAGE)
            && (1..=128).contains(&state_slots)
            && matches!(t.index_kpool, 2 | 4 | 8)
            && (32..=1024).contains(&t.kv_lora_rank)
            && t.kv_lora_rank.is_multiple_of(32)
            && (1..=256).contains(&t.index_head_dim),
        "unsupported GLM5 memory estimate geometry"
    );
    let linear = &t.linear_attn_config;
    let (h, d, k) = (
        linear.num_heads as u64,
        linear.head_dim as u64,
        linear.short_conv_kernel_size as u64,
    );
    let recurrent = (h * d * d * 4 + 3 * h * d * k * 2) * state_slots as u64;
    let latent = t.kv_lora_rank as u64;
    let pooled = (kv_tokens / t.index_kpool * t.index_head_dim * 2) as u64;
    let tail = (state_slots * (t.index_kpool + DRAFT_REWIND - 1) * t.index_head_dim * 4) as u64;
    let latent_bytes = if q8 { latent + latent / 16 } else { 2 * latent };
    let sparse = latent_bytes * kv_tokens as u64 + pooled + tail;
    let mut layers = t
        .layer_types
        .iter()
        .map(|a| match a {
            Attention::LinearAttention => recurrent,
            Attention::DeepseekSparseAttention => sparse,
        })
        .collect::<Vec<_>>();
    for (key, tensor) in &pack.weights.tensors {
        let Some(rest) = key.strip_prefix(TEXT) else {
            continue;
        };
        let (layer, _) = rest.split_once('.').context("invalid GLM5 layer key")?;
        if let Some(bytes) = layers.get_mut(layer.parse::<usize>()?) {
            *bytes = bytes
                .checked_add(tensor.byte_len())
                .context("GLM5 resident bytes overflow")?;
        }
    }
    Ok(layers)
}

/// Among fitting contiguous partitions, minimize the largest fraction of a
/// rank's allowed memory. Device ordering and exchange costs belong to the caller.
pub fn partition(layers: &[u64], devices: &[Budget]) -> Result<Vec<Stage>> {
    ensure!(layers.iter().all(|&n| n > 0), "invalid trunk layer sizes");
    let mut totals = vec![0u64];
    for &bytes in layers {
        totals.push(
            totals
                .last()
                .unwrap()
                .checked_add(bytes)
                .context("trunk size overflow")?,
        );
    }
    partition_by(layers.len(), devices, |span| {
        Ok(totals[span.end] - totals[span.start])
    })
}

/// The estimate for each range is nondecreasing as layers are added.
pub(crate) fn partition_by(
    n: usize,
    devices: &[Budget],
    bytes: impl FnMut(Range<usize>) -> Result<u64>,
) -> Result<Vec<Stage>> {
    partition_where(n, devices, bytes, |_| true)
}

pub(crate) fn partition_where(
    n: usize,
    devices: &[Budget],
    mut bytes: impl FnMut(Range<usize>) -> Result<u64>,
    allowed: impl Fn(&Range<usize>) -> bool,
) -> Result<Vec<Stage>> {
    ensure!(
        !devices.is_empty() && devices.len() <= n,
        "invalid trunk partition budgets"
    );
    if devices.iter().any(|d| d.fixed >= d.available) {
        return Err(InsufficientBudget.into());
    }
    let mut costs = vec![vec![None; n + 1]; devices.len() + 1];
    costs[0][0] = Some((0u128, 0usize, 0u64));
    for (i, d) in devices.iter().enumerate() {
        let last = n - (devices.len() - i - 1);
        for start in i..last {
            let Some((peak, _, _)) = costs[i][start] else {
                continue;
            };
            #[allow(clippy::needless_range_loop)]
            for end in start + 1..=last {
                let range = start..end;
                if !allowed(&range) {
                    continue;
                }
                let used = bytes(range)?;
                if used > d.available - d.fixed {
                    break;
                }
                let reserved = used + d.fixed;
                let load = (u128::from(reserved) * (1u128 << 64)) / u128::from(d.available);
                let score = peak.max(load);
                if costs[i + 1][end].is_none_or(|(best, _, _)| score < best) {
                    costs[i + 1][end] = Some((score, start, reserved));
                }
            }
        }
    }
    let mut stages = Vec::with_capacity(devices.len());
    let mut end = n;
    for i in (0..devices.len()).rev() {
        let (_, start, estimated_bytes) = costs[i + 1][end].ok_or(InsufficientBudget)?;
        stages.push(Stage {
            layers: start..end,
            estimated_bytes,
        });
        end = start;
    }
    stages.reverse();
    Ok(stages)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_the_headroom_budgets_on_their_devices() -> Result<()> {
        let plan = partition(
            &[15, 5, 20, 10],
            &[
                Budget {
                    available: 40,
                    fixed: 15,
                },
                Budget {
                    available: 40,
                    fixed: 5,
                },
            ],
        )?;
        assert_eq!(plan[0].layers, 0..2);
        assert_eq!(plan[1].layers, 2..4);
        assert_eq!(
            plan.iter().map(|s| s.estimated_bytes).collect::<Vec<_>>(),
            [35, 35]
        );
        // Aggregate capacity is enough, but the large middle layer cannot fit
        // next to either of its neighbors in a two-rank contiguous layout.
        assert!(
            partition(
                &[6, 9, 6],
                &[
                    Budget {
                        available: 11,
                        fixed: 0
                    },
                    Budget {
                        available: 11,
                        fixed: 0
                    },
                ]
            )
            .is_err()
        );
        Ok(())
    }
}
