use super::{AttentionLayout, CachePool, Compression, Fp8MlaPages, WindowShape};
use crate::{
    glm5::placement::{Budget, Stage, partition_where},
    model::WeightArchive,
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct CacheUse {
    pub owner: usize,
    pub mode: Compression,
    pub writes: bool,
    pub index_keys: bool,
}

/// Latents and index keys are retained across batches. Selected rows and
/// candidate blocks only cross a stage boundary for the current batch.
#[derive(Debug, Eq, PartialEq, Serialize)]
pub struct Dependencies {
    pub caches: Vec<CacheUse>,
    pub remote_selections: Vec<usize>,
    pub remote_candidates: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct Rank {
    #[serde(flatten)]
    pub stage: Stage,
    pub dependencies: Dependencies,
}

/// The load-time sample includes windows, the draft, and all fixed arenas.
/// Even a rank with no compressed layers must retain its workspace.
pub fn cache_room(budget: Budget, initial_free: u64, free: u64) -> Result<u64> {
    let used = initial_free.saturating_sub(free);
    budget
        .available
        .checked_sub(used)
        .and_then(|left| left.min(free).checked_sub(budget.fixed))
        .context("DeepSeek resident state exceeds the rank budget after reserving workspace")
}

/// On SM80 the asynchronous pool backs combined growth in 32 MiB blocks.
/// Do not spend a partial block from the workspace.
pub fn whole_pool_bytes(room: u64) -> u64 {
    const POOL_BLOCK: u64 = 32 << 20;
    room / POOL_BLOCK * POOL_BLOCK
}

/// Bound replacement allocations while their one-page seeds are still live.
/// Latent and index planes allocate separately; check free memory after sync.
pub fn cache_page_limit(room: u64, strides: &[u64], ceiling: u64) -> u64 {
    const GRANULE: u64 = 2 << 20;
    let room = whole_pool_bytes(room);
    let mut low = 0;
    let mut high = ceiling;
    while low < high {
        let pages = low + (high - low).div_ceil(2);
        let fits = strides.iter().try_fold(room, |left, stride| {
            left.checked_sub(
                stride
                    .checked_mul(pages)?
                    .checked_next_multiple_of(GRANULE)?,
            )
        });
        if fits.is_some() {
            low = pages;
        } else {
            high = pages - 1;
        }
    }
    low
}

fn gpu_weight(name: &str, draft: bool) -> bool {
    !name.starts_with("vision.")
        && !name.starts_with("aligner.")
        && !name.contains(".engram.embed.")
        && (draft || !name.starts_with("mtp."))
}

impl AttentionLayout {
    pub fn dependencies(&self, range: Range<usize>) -> Result<Dependencies> {
        ensure!(
            !range.is_empty() && range.end <= self.layers.len(),
            "invalid DeepSeek stage range"
        );
        let mut caches = BTreeMap::new();
        let mut selections = BTreeSet::new();
        let mut candidates = None;
        for layer in &self.layers[range.clone()] {
            let Some(shared) = layer.shared else { continue };
            let use_ = caches.entry(shared.kv_source).or_insert(CacheUse {
                owner: shared.kv_source,
                mode: shared.compression,
                writes: range.contains(&shared.kv_source),
                index_keys: false,
            });
            use_.index_keys |= layer.selects_rows();
            if !range.contains(&shared.index_source) {
                selections.insert(shared.index_source);
            }
            if layer.selects_rows()
                && let Some(spec) = self.candidates
                && layer.layer > spec.source
                && !range.contains(&spec.source)
            {
                candidates = Some(spec.source);
            }
        }
        Ok(Dependencies {
            caches: caches.into_values().collect(),
            remote_selections: selections.into_iter().collect(),
            remote_candidates: candidates,
        })
    }

    /// Pin weights and cache mirrors to the rank that consumes them.
    /// Caller budgets account for workspace, allocator headroom and any
    /// components outside the main checkpoint.
    pub fn place(
        &self,
        weights: &WeightArchive,
        pool: CachePool,
        window: WindowShape,
        window_page: usize,
        budgets: &[Budget],
    ) -> Result<Vec<Rank>> {
        self.place_with_capture(weights, pool, window, window_page, budgets, None)
    }

    pub fn place_with_capture(
        &self,
        weights: &WeightArchive,
        pool: CachePool,
        window: WindowShape,
        window_page: usize,
        budgets: &[Budget],
        first_capture_layer: Option<usize>,
    ) -> Result<Vec<Rank>> {
        ensure!(
            window_page > 0
                && window.width() == self.window
                && window.context() <= self.context
                && first_capture_layer.is_none_or(|i| i < self.layers.len()),
            "invalid DeepSeek stage cache geometry"
        );
        if let Some(manifest) = weights.fitq() {
            return self.place_fitq(
                manifest,
                pool,
                window,
                window_page,
                budgets,
                first_capture_layer,
            );
        }
        let window_bytes =
            Fp8MlaPages::new(window.rows().div_ceil(window_page), window_page)?.bytes() as u64;
        let mut trunk = vec![window_bytes; self.layers.len()];
        let mut first = 0u64;
        let mut last = 0u64;
        for (name, tensor) in &weights.tensors {
            // The tower and aligner run on the host, and Engram rows are
            // gathered from disk. Only load the MTP head when DSpark is on.
            if !gpu_weight(name, first_capture_layer.is_some()) {
                continue;
            }
            let bin = if let Some(suffix) = name.strip_prefix("layers.") {
                let (layer, _) = suffix
                    .split_once('.')
                    .context("unindexed DeepSeek layer tensor")?;
                trunk
                    .get_mut(layer.parse::<usize>()?)
                    .context("DeepSeek layer outside trunk")?
            } else if name.starts_with("mtp.") || name.starts_with("head.") || name == "norm.weight"
            {
                &mut last
            } else {
                &mut first
            };
            *bin = bin
                .checked_add(tensor.byte_len())
                .context("DeepSeek weight size overflow")?;
        }
        self.place_counted(
            trunk,
            first,
            last,
            pool,
            window,
            budgets,
            first_capture_layer,
        )
    }

    /// Keep each matrix intact. A TP=1 checkpoint can still use multiple
    /// contiguous pipeline stages, including the shared-cache mirrors.
    pub fn place_fitq(
        &self,
        manifest: &crate::fitq::Manifest,
        pool: CachePool,
        window: WindowShape,
        window_page: usize,
        budgets: &[Budget],
        capture: Option<usize>,
    ) -> Result<Vec<Rank>> {
        self.place_fitq_with_draft(manifest, pool, window, window_page, budgets, capture, None)
    }

    /// An external draft replaces, rather than supplements, the embedded MTP.
    #[allow(clippy::too_many_arguments)]
    pub fn place_fitq_with_draft(
        &self,
        manifest: &crate::fitq::Manifest,
        pool: CachePool,
        window: WindowShape,
        window_page: usize,
        budgets: &[Budget],
        capture: Option<usize>,
        external_bytes: Option<u64>,
    ) -> Result<Vec<Rank>> {
        ensure!(
            window_page > 0
                && window.width() == self.window
                && window.context() <= self.context
                && external_bytes.is_none_or(|b| b > 0 && capture.is_some())
                && capture.is_none_or(|i| i < self.layers.len()),
            "invalid FITQ cache geometry"
        );
        let window_bytes =
            Fp8MlaPages::new(window.rows().div_ceil(window_page), window_page)?.bytes() as u64;
        let mut trunk = vec![window_bytes; self.layers.len()];
        let (mut first, mut last) = (0u64, external_bytes.unwrap_or(0));
        for (name, r) in &manifest.tensors {
            if r.role == "table"
                || r.role == "vision"
                || name.starts_with("VISION.")
                || (name.starts_with("mtp.") && (capture.is_none() || external_bytes.is_some()))
            {
                continue;
            }
            let bin = if r.layer >= 0 {
                trunk
                    .get_mut(r.layer as usize)
                    .context("FITQ layer outside trunk")?
            } else if name.starts_with("mtp.")
                || name.starts_with("head.")
                || name.starts_with("HEAD.")
                || name == "norm.weight"
            {
                &mut last
            } else {
                &mut first
            };
            for (_, ty, dims) in r.expected(name, manifest)? {
                let n = dims
                    .iter()
                    .try_fold(ty.bytes(), |s, &d| s.checked_mul(d as u64))
                    .context("FITQ part overflow")?;
                *bin = bin.checked_add(n).context("FITQ stage overflow")?;
            }
            if r.kind == crate::fitq::Kind::Int8Row && r.role == "embedding" {
                *bin = bin
                    .checked_add((r.shape[0] * r.shape[1]) as u64)
                    .context("FITQ embedding overflow")?;
            }
        }
        self.place_counted(trunk, first, last, pool, window, budgets, capture)
    }

    #[allow(clippy::too_many_arguments)]
    fn place_counted(
        &self,
        trunk: Vec<u64>,
        first: u64,
        last: u64,
        pool: CachePool,
        window: WindowShape,
        budgets: &[Budget],
        first_capture_layer: Option<usize>,
    ) -> Result<Vec<Rank>> {
        let mut sums = vec![0u64];
        for bytes in trunk {
            sums.push(
                sums.last()
                    .unwrap()
                    .checked_add(bytes)
                    .context("DeepSeek trunk size overflow")?,
            );
        }
        partition_where(
            self.layers.len(),
            budgets,
            |range| {
                let mut bytes = sums[range.end] - sums[range.start];
                let mut add = |extra: u64| -> Result<()> {
                    bytes = bytes
                        .checked_add(extra)
                        .context("DeepSeek stage size overflow")?;
                    Ok(())
                };
                if range.start == 0 {
                    add(first)?;
                }
                if range.end == self.layers.len() {
                    add(last)?;
                }
                for used in self.dependencies(range)?.caches {
                    add(pool.latent(used.mode)?.bytes() as u64)?;
                    if used.index_keys {
                        add(pool.index(used.mode)?.bytes() as u64)?;
                    }
                    if used.writes && used.mode == Compression::GatedPair {
                        add((window.slots() * 2 * self.head_dim * size_of::<f32>()) as u64)?;
                    }
                }
                Ok(bytes)
            },
            |r| r.end < self.layers.len() || first_capture_layer.is_none_or(|i| r.start <= i),
        )?
        .into_iter()
        .map(|stage| {
            let dependencies = self.dependencies(stage.layers.clone())?;
            Ok(Rank {
                stage,
                dependencies,
            })
        })
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek::{CandidateBlocks, LayerAttention, SharedAttention};

    #[test]
    fn host_weights_and_disabled_draft_do_not_shrink_gpu_placement() {
        for name in [
            "vision.norm.weight",
            "aligner.w2.weight",
            "layers.4.engram.embed.weight",
            "layers.4.engram.embed.scale",
        ] {
            assert!(!gpu_weight(name, true));
        }
        assert!(gpu_weight("layers.4.engram.wkv.weight", false));
        assert!(gpu_weight("embed.weight", false));
        assert!(!gpu_weight("mtp.0.attn.weight", false));
        assert!(gpu_weight("mtp.0.attn.weight", true));
    }

    #[test]
    fn live_rank_budget_charges_fixed_only_ranks_and_individual_mirrors() -> Result<()> {
        const MIB: u64 = 1 << 20;
        let budget = Budget {
            available: 80 * MIB,
            fixed: 8 * MIB,
        };
        let room = |free| cache_room(budget, 100 * MIB, free * MIB);
        assert!(room(27).is_err());
        assert_eq!(cache_page_limit(room(28)?, &[], 500), 500);
        assert_eq!(cache_page_limit(room(28)?, &[1], 500), 0);
        assert_eq!(cache_page_limit(room(60)?, &[MIB, MIB / 4], 500), 24);
        assert_eq!(cache_page_limit(room(60)?, &[MIB], 500), 32);
        assert_eq!(cache_page_limit(room(60)?, &[MIB], 4), 4);
        assert_eq!(cache_page_limit(room(60)?, &[u64::MAX], 500), 0);
        Ok(())
    }

    #[test]
    fn cache_growth_fits_whole_pool_blocks_across_planes() {
        const MIB: u64 = 1 << 20;
        // A 1214 rank with two latent planes and one index plane. At 3,668
        // pages the planes charge 906 MiB but the pool grows by 928 MiB.
        let strides = [74_880, 149_760, 33_792];
        let limit = |room| cache_page_limit(room, &strides, 3_920);
        assert_eq!(limit(951_975_936), 3_626);
        assert_eq!(limit(928 * MIB - 1), 3_626);
        assert_eq!(limit(928 * MIB), 3_752);
    }

    #[test]
    fn downstream_ranks_import_only_the_state_they_use() -> Result<()> {
        let mode = Compression::PerToken;
        let layers = (0..6)
            .map(|layer| LayerAttention {
                layer,
                shared: (layer != 0).then_some(SharedAttention {
                    compression: mode,
                    kv_source: 1,
                    index_source: if layer < 4 { 1 } else { 4 },
                }),
            })
            .collect();
        let layout = AttentionLayout {
            hidden: 6144,
            context: 524288,
            query_heads: 64,
            head_dim: 512,
            rotary_dim: 64,
            query_rank: 512,
            output_rank: 512,
            output_groups: 8,
            window: 1024,
            epsilon: 1e-6,
            index_heads: 64,
            index_dim: 128,
            index_top: 256,
            candidates: Some(CandidateBlocks {
                source: 1,
                size: 8,
                top: 2048,
            }),
            layers,
        };
        assert_eq!(
            layout.dependencies(0..2)?.caches,
            [CacheUse {
                owner: 1,
                mode,
                writes: true,
                index_keys: true,
            }]
        );
        assert_eq!(
            layout.dependencies(2..4)?,
            Dependencies {
                caches: vec![CacheUse {
                    owner: 1,
                    mode,
                    writes: false,
                    index_keys: false
                }],
                remote_selections: vec![1],
                remote_candidates: None,
            }
        );
        assert_eq!(
            layout.dependencies(4..6)?,
            Dependencies {
                caches: vec![CacheUse {
                    owner: 1,
                    mode,
                    writes: false,
                    index_keys: true
                }],
                remote_selections: vec![],
                remote_candidates: Some(1),
            }
        );
        assert!(layout.dependencies(4..7).is_err());
        Ok(())
    }
}
