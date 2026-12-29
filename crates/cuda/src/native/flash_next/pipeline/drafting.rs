use super::{
    Const, Gpu, Head, Limits, Packed, Pipeline, Ptr, ScorePanels, Segment, VerificationScores,
    shared_score_tail, spans, status,
};
use crate::native::flash_next::{
    draft,
    layer::{self, DraftRewind},
    prompt_lookup::Hint,
};
use ampweave_core::{
    ampweave::PAGE,
    flash_next::DecoderLayout,
    model::WeightArchive,
    scheduler::{
        CompactDraftLane, DraftLane, DraftVerification, GenerationRow, SampledDraft, ScoreRow,
    },
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::{ops::Range, sync::Arc};

unsafe extern "C" {
    fn ampweave_flash_next_to_half(stream: Ptr, src: Const, dest: Ptr, count: usize) -> i32;
}

type Half = CudaSlice<u16>;
type Float = CudaSlice<f32>;

pub(super) struct Runtime {
    model: draft::Draft,
    work: draft::Workspace,
    state: layer::State,
    carry: Vec<Half>,
    ends: Vec<Option<usize>>,
    hidden_input: Half,
    embedding: Half,
    stack: Float,
    mixed: Half,
    width: usize,
}

pub(super) fn fixed_bytes(
    layout: &DecoderLayout,
    archive: &WeightArchive,
    mixer: &WeightArchive,
    limits: Limits,
) -> Result<u64> {
    let t = &layout.text;
    let weights = archive
        .tensors
        .range("mtp.".to_owned()..)
        .take_while(|(k, _)| k.starts_with("mtp."))
        .map(|(_, tensor)| tensor.byte_len())
        .sum::<u64>();
    let prefix = "mtp.hyper_connection_mixer.";
    let mixer_bytes = mixer
        .tensors
        .range(prefix.to_owned()..)
        .take_while(|(name, _)| name.starts_with(prefix))
        .map(|(_, t)| t.byte_len())
        .sum::<u64>();
    ensure!(
        weights > 0 && mixer_bytes > 0,
        "missing Flash Next draft weights"
    );
    let mixer = if std::ptr::eq(archive, mixer) {
        0
    } else {
        mixer_bytes
    };
    let width = layout.streams * t.hidden_size;
    let cache = limits.pool
        * (t.q8_bytes_per_attention_visit() + layout.index.pooled_bytes_per_token())
        + limits.slots * (layout.index.group - 1 + limits.rewind) * layout.index.width * 2;
    // Account for the separate draft arena and reconstructed projections as well as its cache.
    // The rank checks its measured total against the configured cap after loading.
    let workspace = (256 << 20) + limits.rows * (56 * width + 16 * t.q_width());
    let int8 = if let Some(d) = limits.draft.filter(|d| d.int8_head) {
        ensure!(
            archive.tensors.contains_key("lm_head.weight"),
            "INT8 proposals require a dense Qwen4 head"
        );
        super::Int8Head::bytes(
            t.hidden_size,
            t.vocab_size,
            d.active_slots
                .min(limits.rows)
                .min(super::Int8Head::MAX_ROWS),
        )?
    } else {
        0
    };
    let (removed, added) = limits
        .draft
        .context("missing draft budget geometry")?
        .expert_precision
        .bank_budget(archive, layout.experts)?;
    let weights = weights
        .checked_sub(removed)
        .context("draft budget underflow")?
        + added;
    Ok(weights + mixer + (cache + workspace + 2 * limits.slots * width) as u64 + int8)
}

impl Runtime {
    pub(super) fn allocate_kv(&mut self, gpu: &Gpu, limits: Limits) -> Result<()> {
        self.state = self.model.state_with_encoding(
            gpu,
            limits.pool,
            limits.slots,
            limits.rewind,
            limits.cache_encoding,
        )?;
        Ok(())
    }

    pub(super) fn load(
        gpu: &Gpu,
        archive: &WeightArchive,
        mixer: &WeightArchive,
        layout: Arc<DecoderLayout>,
        limits: Limits,
    ) -> Result<Self> {
        let hidden = layout.text.hidden_size;
        let width = hidden * layout.streams;
        let d = limits.draft.context("missing Flash Next draft limits")?;
        let model =
            draft::Draft::load_with_experts(gpu, archive, mixer, layout, d.expert_precision)?;
        let state = model.state_with_encoding(
            gpu,
            limits.pool,
            limits.slots,
            limits.rewind,
            limits.cache_encoding,
        )?;
        Ok(Self {
            work: model.runtime_workspace(
                gpu,
                limits.rows,
                limits.vision,
                d.active_slots.min(limits.rows),
            )?,
            model,
            state,
            carry: (0..limits.slots)
                .map(|_| gpu.zeros(width))
                .collect::<Result<_>>()?,
            ends: vec![None; limits.slots],
            hidden_input: gpu.zeros(limits.rows * width)?,
            embedding: gpu.zeros(limits.rows * hidden)?,
            stack: gpu.zeros(limits.rows * width)?,
            mixed: gpu.zeros(d.active_slots.min(limits.rows) * hidden)?,
            width,
        })
    }

    pub(super) fn copy_snapshot(&mut self, gpu: &Gpu, from: usize, to: usize) -> Result<()> {
        let at = self.ends[from].context("missing Flash Next draft snapshot")?;
        ensure!(
            at.is_multiple_of(PAGE),
            "Flash Next draft snapshot is not page aligned"
        );
        let (left, right) = self.carry.split_at_mut(from.max(to));
        let (src, dst) = if from < to {
            (&left[from], &mut right[0])
        } else {
            (&right[0], &mut left[to])
        };
        gpu.stream.memcpy_dtod(src, dst)?;
        self.ends[to] = Some(at);
        Ok(())
    }

    fn shift(
        &mut self,
        gpu: &Gpu,
        target: &Float,
        item: &Lesson<'_, '_>,
        out: Range<usize>,
    ) -> Result<()> {
        let w = self.width;
        if item.skip > 0 {
            return convert(
                gpu,
                target,
                &mut self.hidden_input,
                (item.row + item.skip - 1) * w,
                out.start * w,
                out.len() * w,
            );
        }
        let mut first = self
            .hidden_input
            .slice_mut(out.start * w..(out.start + 1) * w);
        if item.job.position == 0 {
            gpu.stream.memset_zeros(&mut first)?;
        } else {
            gpu.stream
                .memcpy_dtod(&self.carry[item.job.slot], &mut first)?;
        }
        if out.len() > 1 {
            convert(
                gpu,
                target,
                &mut self.hidden_input,
                item.row * w,
                (out.start + 1) * w,
                (out.len() - 1) * w,
            )?;
        }
        Ok(())
    }
}

fn convert(
    gpu: &Gpu,
    source: &Float,
    dest: &mut Half,
    from: usize,
    to: usize,
    count: usize,
) -> Result<()> {
    ensure!(
        count <= source.len().saturating_sub(from) && count <= dest.len().saturating_sub(to),
        "invalid Flash Next draft state span"
    );
    status(
        unsafe {
            ampweave_flash_next_to_half(
                gpu.raw(),
                gpu.read(source).wrapping_byte_add(from * 4),
                gpu.write(dest).wrapping_byte_add(to * 2),
                count,
            )
        },
        "round Flash Next draft state",
    )
}

pub(super) struct Commit {
    rows: usize,
    skip: usize,
}

struct Lesson<'a, 'input> {
    job: &'a Segment<'input>,
    row: usize,
    commit: usize,
    skip: usize,
}

struct CompactReadback {
    picked: Vec<Option<u32>>,
    resolved: Vec<DraftVerification>,
    peers: Vec<Vec<f32>>,
}

struct CompactPanel<'a> {
    first: usize,
    sampled: &'a [usize],
    peers: &'a [usize],
    ranges: &'a [(usize, Range<usize>)],
}

fn valid_cutoff(cutoff: f32) -> bool {
    cutoff.is_finite() && cutoff < 0.0
}

fn proposals_at(proposals: &[Vec<u32>], index: usize) -> &[u32] {
    proposals.get(index).map_or(&[], Vec::as_slice)
}

impl<'a> CompactPanel<'a> {
    fn take(&mut self, width: usize) -> Option<Self> {
        if self.sampled.is_empty() {
            return None;
        }
        let mut end = self.first + self.sampled.len().min(width);
        let lanes = self.ranges.partition_point(|(_, rows)| rows.end <= end);
        // Leave a request's full causal score sequence in the same panel.
        if let Some((_, rows)) = self.ranges.get(lanes) {
            end = end.min(rows.start);
        }
        let peers = self.peers.partition_point(|&row| row < end);
        let panel = Self {
            first: self.first,
            sampled: &self.sampled[..end - self.first],
            peers: &self.peers[..peers],
            ranges: &self.ranges[..lanes],
        };
        self.sampled = &self.sampled[end - self.first..];
        self.ranges = &self.ranges[lanes..];
        self.peers = &self.peers[peers..];
        self.first = end;
        Some(panel)
    }
}

impl Head {
    #[allow(clippy::too_many_arguments)]
    fn compact_panel(
        &mut self,
        gpu: &Gpu,
        residual: &Float,
        greedy: &[usize],
        panel: CompactPanel<'_>,
        proposals: &[Vec<u32>],
        sampling: &mut SampledDraft<'_>,
        width: usize,
    ) -> Result<CompactReadback> {
        let CompactPanel {
            first,
            sampled,
            peers,
            ranges,
        } = panel;
        if ranges.is_empty() {
            let (picked, scores) =
                self.score_verification(gpu, residual, greedy, sampled, width)?;
            return Ok(CompactReadback {
                picked,
                resolved: Vec::new(),
                peers: scores.into_peers(peers.iter().map(|i| i - first).collect()),
            });
        }
        let config = sampling
            .compact
            .as_mut()
            .context("missing compact sampler")?;
        let tail = if self.can_share_scores(gpu) {
            shared_score_tail(greedy.len(), sampled.len(), self.panel_rows).map_or(0, |(g, _)| g)
        } else {
            0
        };
        let mut cutoffs = Vec::with_capacity(sampled.len() - peers.len());
        let mut source = Vec::with_capacity(cutoffs.capacity());
        let mut compact_ranges = Vec::with_capacity(ranges.len());
        for (index, range) in ranges {
            let start = cutoffs.len();
            cutoffs.resize(start + range.len(), config.cutoffs[*index]);
            source.extend(range.clone().map(|i| (tail + i - first) as i32));
            compact_ranges.push(start..cutoffs.len());
        }
        let (leading, shared_greedy) = greedy.split_at(greedy.len() - tail);
        let mut picked = self.pick(gpu, residual, leading, width)?;
        if tail == 0 {
            self.project_trunk(gpu, residual, sampled, width)?;
        } else {
            let combined = [shared_greedy, sampled].concat();
            self.project_trunk(gpu, residual, &combined, width)?;
            picked.extend(self.greedy(gpu, tail)?);
        }
        let compact = self
            .compact
            .as_mut()
            .context("missing compact score scratch")?;
        let data = compact.download(gpu, &self.logits, tail + sampled.len(), &source, &cutoffs)?;
        let views = compact.views(&data, &cutoffs).collect::<Vec<_>>();
        ensure!(views.len() == cutoffs.len());
        let lanes = ranges
            .iter()
            .zip(compact_ranges)
            .map(|((index, _), range)| CompactDraftLane {
                index: *index,
                proposals: proposals_at(proposals, *index),
                scores: &views[range],
            })
            .collect::<Vec<_>>();
        let mut resolved = (config.verify)(&lanes)?;
        ensure!(
            resolved.len() == lanes.len(),
            "wrong compact verification lane count"
        );

        // Read back only retries and unmarked rows before reusing the panel.
        let mut needed = peers.to_vec();
        let mut retries = Vec::new();
        for (i, ((index, range), result)) in ranges.iter().zip(&resolved).enumerate() {
            if result.is_none() {
                needed.extend(range.clone());
                retries.push((i, *index, range));
            }
        }
        needed.sort_unstable();
        let panels = needed
            .chunk_by(|&left, &right| left + 1 == right)
            .map(|rows| {
                self.download_panel(
                    gpu,
                    tail + rows[0] - first..tail + rows[rows.len() - 1] - first + 1,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let scores = ScorePanels {
            vocabulary: self.vocabulary,
            panels,
        };
        let position = |row| {
            needed
                .binary_search(&row)
                .ok()
                .context("missing verification readback row")
        };
        if !retries.is_empty() {
            let views = scores.rows().collect::<Vec<_>>();
            let lanes = retries
                .iter()
                .map(|&(_, index, range)| {
                    let first = position(range.start)?;
                    Ok(DraftLane {
                        index,
                        proposals: proposals_at(proposals, index),
                        scores: &views[first..first + range.len()],
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let full = (sampling.verify)(&lanes)?;
            ensure!(
                full.len() == retries.len(),
                "wrong full-score retry lane count"
            );
            for ((i, _, _), row) in retries.into_iter().zip(full) {
                resolved[i] = Some(row);
            }
        }
        let peers = peers
            .iter()
            .map(|&row| position(row))
            .collect::<Result<Vec<_>>>()?;
        Ok(CompactReadback {
            picked,
            resolved: resolved
                .into_iter()
                .collect::<Option<_>>()
                .context("unresolved Flash Next draft lane")?,
            peers: scores.into_peers(peers),
        })
    }
}

fn coordinates(gpu: &Gpu, packed: &Packed) -> Result<(CudaSlice<i32>, Option<CudaSlice<i32>>)> {
    Ok((
        gpu.upload(&packed.positions)?,
        packed
            .coords
            .as_deref()
            .map(|v| gpu.upload(v))
            .transpose()?,
    ))
}

impl Pipeline {
    pub(in crate::native::flash_next) fn select_int8_draft_experts(
        &mut self,
        on: bool,
    ) -> Result<()> {
        self.ranks
            .last_mut()
            .and_then(|rank| rank.draft.as_mut())
            .context("no Qwen4 draft loaded")?
            .model
            .select_draft_int8(on)
    }

    pub fn draft_depth(&self) -> usize {
        self.limits.draft.map_or(0, |d| d.depth)
    }

    /// Draft only rows with a nonzero depth. Other rows can consume target logits.
    pub fn generate(
        &mut self,
        jobs: &[Segment<'_>],
        greedy: bool,
        depths: &[usize],
    ) -> Result<Vec<GenerationRow>> {
        self.generate_with_sampling(jobs, greedy, depths, None)
    }

    pub fn generate_with_sampling(
        &mut self,
        jobs: &[Segment<'_>],
        greedy: bool,
        depths: &[usize],
        sampling: Option<SampledDraft<'_>>,
    ) -> Result<Vec<GenerationRow>> {
        self.generate_with_hints(jobs, greedy, depths, sampling, &[])
    }

    pub(in crate::native::flash_next) fn generate_with_hints(
        &mut self,
        jobs: &[Segment<'_>],
        greedy: bool,
        depths: &[usize],
        mut sampling: Option<SampledDraft<'_>>,
        hints: &[Hint],
    ) -> Result<Vec<GenerationRow>> {
        ensure!(
            depths.is_empty() || depths.len() == jobs.len(),
            "invalid Flash Next draft depths"
        );
        ensure!(
            hints.is_empty() || hints.len() == jobs.len(),
            "invalid Flash Next prompt hints"
        );
        ensure!(
            sampling
                .as_ref()
                .is_none_or(|s| !greedy && s.lanes.len() == jobs.len()),
            "invalid Flash Next sampled lanes"
        );
        if !greedy && depths.iter().all(|&depth| depth == 0) {
            if self.supports_sampled_scoring()
                && let Some(sampling) = sampling.as_mut().filter(|s| s.compact.is_some())
            {
                let packed = self.pack(jobs, None)?;
                self.trunk(jobs, &packed, &[], None)?;
                if self.limits.draft.is_some() {
                    self.teach(jobs, &packed, None)?;
                }
                let selected = self.score_targets(jobs, &packed, &[], false, Some(sampling))?;
                if selected.iter().all(Option::is_none) {
                    self.finish()?;
                }
                return Ok(selected.into_iter().flatten().map(|(row, _)| row).collect());
            }
            return Ok(self
                .forward(jobs)?
                .into_iter()
                .map(|row| GenerationRow::Single(ScoreRow::Logits(row)))
                .collect());
        }
        let normal = self.pack(jobs, None)?;
        if depths.iter().all(|&depth| depth == 0) {
            self.trunk(jobs, &normal, &[], None)?;
            let rows = jobs
                .iter()
                .zip(&normal.rows)
                .filter(|(job, _)| job.score)
                .map(|(_, r)| r.end - 1)
                .collect::<Vec<_>>();
            let picked = self.pick(&rows)?;
            if self.limits.draft.is_some() {
                let commit = picked.iter().any(Option::is_none).then(|| {
                    let mut scores = picked.iter();
                    jobs.iter()
                        .map(|job| Commit {
                            rows: if job.score && scores.next().is_some_and(Option::is_none) {
                                0
                            } else {
                                job.tokens.len()
                            },
                            skip: 0,
                        })
                        .collect::<Vec<_>>()
                });
                self.teach(jobs, &normal, commit.as_deref())?;
            }
            if picked.is_empty() || self.limits.draft.is_some() {
                self.finish()?;
            }
            return Ok(picked
                .into_iter()
                .map(|id| GenerationRow::Single(ScoreRow::from_pick(id)))
                .collect());
        }
        let limits = self.limits.draft.context("Flash Next MTP is disabled")?;
        let extra = depths.iter().zip(jobs).try_fold(0, |n, (&depth, job)| {
            if depth == 0 {
                return Ok(n);
            }
            ensure!(
                depth <= limits.depth
                    && job.score
                    && !job.reset
                    && job.position > 0
                    && job.tokens.len() == 1
                    && job.slot < limits.active_slots
                    && job.end() + depth <= self.limits.context
                    && (job.end() + depth).div_ceil(PAGE) == job.pages.len(),
                "Flash Next draft exceeds its owned page or state"
            );
            Ok(n + depth)
        })?;
        ensure!(
            extra + normal.ids.len() <= self.limits.rows,
            "Flash Next verification exceeds its batch arena"
        );
        let hint = |i: usize| hints.get(i).map_or(&[][..], |item| item.tokens(depths[i]));
        let proposals = if hints.is_empty() {
            self.propose(jobs, depths, &normal)?
        } else {
            let neural_depths = depths
                .iter()
                .enumerate()
                .map(|(i, &depth)| if hint(i).is_empty() { depth } else { 0 })
                .collect::<Vec<_>>();
            let mut proposals = self.propose(jobs, &neural_depths, &normal)?;
            for (i, proposal) in proposals.iter_mut().enumerate() {
                proposal.extend_from_slice(hint(i));
            }
            proposals
        };
        let tokens = jobs
            .iter()
            .zip(&proposals)
            .map(|(j, p)| (!p.is_empty()).then(|| [j.tokens, p.as_slice()].concat()))
            .collect::<Vec<_>>();
        let verify = jobs
            .iter()
            .zip(&tokens)
            .map(|(j, v)| Segment {
                tokens: v.as_deref().unwrap_or(j.tokens),
                ..j.clone()
            })
            .collect::<Vec<_>>();
        let packed = self.pack(&verify, Some(&normal))?;
        let checkpoints = jobs
            .iter()
            .zip(&proposals)
            .map(|(j, p)| (!p.is_empty()).then_some(self.limits.slots + j.slot))
            .collect::<Vec<_>>();
        self.trunk(&verify, &packed, &checkpoints, None)?;

        let scored = self.score_targets(jobs, &packed, &proposals, greedy, sampling.as_mut())?;
        let mut commit = Vec::new();
        let mut output = Vec::new();
        let mut rejected = Vec::new();
        for (i, selected) in scored.into_iter().enumerate() {
            let proposal = &proposals[i];
            let Some((row, committed)) = selected else {
                commit.push(Commit {
                    rows: verify[i].tokens.len(),
                    skip: 0,
                });
                continue;
            };
            output.push(row);
            if committed == 0 {
                commit.push(Commit { rows: 0, skip: 0 });
                continue;
            }
            if proposal.is_empty() {
                commit.push(Commit {
                    rows: verify[i].tokens.len(),
                    skip: 0,
                });
                continue;
            }
            let accepted = committed - 1;
            if accepted != proposal.len() {
                rejected.push(DraftRewind {
                    slot: jobs[i].slot,
                    checkpoint: checkpoints[i].context("missing Flash Next checkpoint")?,
                    committed: jobs[i].position + committed,
                    accepted,
                });
            }
            commit.push(Commit {
                rows: committed,
                // Lookup did not advance the neural draft on the known input.
                skip: usize::from(hint(i).is_empty()),
            });
        }
        self.reject(&rejected)?;
        self.teach(&verify, &packed, Some(&commit))?;
        self.finish()?;
        Ok(output)
    }

    fn score_targets(
        &mut self,
        jobs: &[Segment<'_>],
        packed: &Packed,
        proposals: &[Vec<u32>],
        greedy: bool,
        mut sampling: Option<&mut SampledDraft<'_>>,
    ) -> Result<Vec<Option<DraftVerification>>> {
        let mut offsets = Vec::with_capacity(jobs.len());
        let mut rows = Vec::new();
        let mut sampled_rows = Vec::new();
        let mut sampled_lanes = Vec::new();
        let mut peer_rows = Vec::new();
        let head = self
            .ranks
            .last()
            .and_then(|rank| rank.head.as_ref().map(|head| (head, &rank.gpu)));
        // An ordinary target turn keeps the original head row order and panel shape.
        let device_greedy_peers = !proposals.is_empty()
            && sampling.is_some()
            && head.is_some_and(|(head, gpu)| head.can_share_scores(gpu));
        let compact_peers = sampling
            .as_ref()
            .and_then(|s| s.compact.as_ref())
            .filter(|_| head.is_some_and(|(head, _)| head.compact.is_some()));
        for (i, (job, range)) in jobs.iter().zip(&packed.rows).enumerate() {
            let proposal = proposals_at(proposals, i);
            let start = rows.len();
            if job.score {
                let target_rows = range.end - 1 - proposal.len()..range.end;
                let marked = sampling.as_ref().is_some_and(|s| s.lanes[i]);
                if !greedy && (proposal.is_empty() && !device_greedy_peers || marked) {
                    let start = sampled_rows.len();
                    sampled_rows.extend(target_rows);
                    let compact_peer = marked
                        && compact_peers.is_some_and(|c| {
                            c.cutoffs.get(i).is_some_and(|&cutoff| valid_cutoff(cutoff))
                        });
                    if proposal.is_empty() && !compact_peer {
                        peer_rows.push(start);
                    } else {
                        sampled_lanes.push((i, start..sampled_rows.len()));
                    }
                } else {
                    rows.extend(target_rows);
                }
            }
            offsets.push(start..rows.len());
        }
        let compact = if !sampled_lanes.is_empty()
            && let Some(sampling) = sampling.as_mut()
        {
            self.try_compact_scores(
                &rows,
                &sampled_rows,
                &peer_rows,
                &sampled_lanes,
                proposals,
                sampling,
            )?
        } else {
            None
        };
        let (picked, verified, peers) = match compact {
            Some(CompactReadback {
                picked,
                resolved,
                peers,
            }) => (picked, resolved, peers),
            None => {
                let (picked, sampled) = self.score_verification(&rows, &sampled_rows)?;
                let views = sampled.rows().collect::<Vec<_>>();
                ensure!(
                    views.len() == sampled_rows.len(),
                    "wrong Flash Next sampled score count"
                );
                let resolved = if sampled_lanes.is_empty() {
                    Vec::new()
                } else {
                    let sample = sampling
                        .as_mut()
                        .context("missing Flash Next target sampler")?;
                    let lanes = sampled_lanes
                        .iter()
                        .map(|&(index, ref range)| DraftLane {
                            index,
                            proposals: proposals_at(proposals, index),
                            scores: &views[range.clone()],
                        })
                        .collect::<Vec<_>>();
                    (sample.verify)(&lanes)?
                };
                (picked, resolved, sampled.into_peers(peer_rows))
            }
        };
        ensure!(
            verified.len() == sampled_lanes.len(),
            "wrong Flash Next verification lane count"
        );
        let mut verified = sampled_lanes
            .iter()
            .map(|&(index, _)| index)
            .zip(verified)
            .peekable();
        let mut peers = peers.into_iter();
        let mut output = Vec::with_capacity(jobs.len());
        for (i, range) in offsets.into_iter().enumerate() {
            let row = if !jobs[i].score {
                None
            } else if let Some((_, result)) = verified.next_if(|(index, _)| *index == i) {
                Some(result)
            } else if range.is_empty() {
                let scores = peers.next().context("missing Flash Next sampled scores")?;
                Some((GenerationRow::Single(ScoreRow::Logits(scores)), 1))
            } else {
                Some(GenerationRow::verify_greedy(
                    proposals_at(proposals, i),
                    &picked[range],
                )?)
            };
            output.push(row);
        }
        ensure!(peers.next().is_none(), "excess Flash Next sampled scores");
        Ok(output)
    }

    fn try_compact_scores(
        &mut self,
        greedy: &[usize],
        sampled: &[usize],
        peers: &[usize],
        ranges: &[(usize, Range<usize>)],
        proposals: &[Vec<u32>],
        sampling: &mut SampledDraft<'_>,
    ) -> Result<Option<CompactReadback>> {
        let Some(config) = sampling.compact.as_ref() else {
            return Ok(None);
        };
        let width = self.layout.streams * self.layout.text.hidden_size;
        let rank = self
            .ranks
            .last_mut()
            .context("missing Flash Next output rank")?;
        rank.gpu.ctx.bind_to_thread()?;
        let head = rank
            .head
            .as_mut()
            .context("missing Flash Next vocabulary head")?;
        if head.compact.is_none() {
            return Ok(None);
        }
        // Check all lanes before invoking any sampler callbacks.
        for (index, range) in ranges {
            let cutoff = *config
                .cutoffs
                .get(*index)
                .context("missing compact score cutoff")?;
            if range.len() > head.panel_rows || !valid_cutoff(cutoff) {
                return Ok(None);
            }
        }
        let mut remaining = CompactPanel {
            first: 0,
            sampled,
            peers,
            ranges,
        };
        if sampled.len() <= head.panel_rows {
            return head
                .compact_panel(
                    &rank.gpu,
                    &rank.residual,
                    greedy,
                    remaining,
                    proposals,
                    sampling,
                    width,
                )
                .map(Some);
        }
        let mut result = CompactReadback {
            picked: Vec::new(),
            resolved: Vec::with_capacity(ranges.len()),
            peers: Vec::with_capacity(peers.len()),
        };
        while let Some(panel) = remaining.take(head.panel_rows) {
            let last = remaining.sampled.is_empty();
            let next = head.compact_panel(
                &rank.gpu,
                &rank.residual,
                if last { greedy } else { &[] },
                panel,
                proposals,
                sampling,
                width,
            )?;
            result.picked.extend(next.picked);
            result.resolved.extend(next.resolved);
            result.peers.extend(next.peers);
        }
        Ok(Some(result))
    }

    fn score_verification(
        &mut self,
        greedy: &[usize],
        sampled: &[usize],
    ) -> Result<VerificationScores> {
        let rank = self
            .ranks
            .last_mut()
            .context("missing Flash Next output rank")?;
        rank.gpu.ctx.bind_to_thread()?;
        let width = self.layout.streams * self.layout.text.hidden_size;
        rank.head
            .as_mut()
            .context("missing Flash Next vocabulary head")?
            .score_verification(&rank.gpu, &rank.residual, greedy, sampled, width)
    }

    fn pick(&mut self, rows: &[usize]) -> Result<Vec<Option<u32>>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let rank = self
            .ranks
            .last_mut()
            .context("missing Flash Next output rank")?;
        rank.gpu.ctx.bind_to_thread()?;
        let width = self.layout.streams * self.layout.text.hidden_size;
        rank.head
            .as_mut()
            .context("missing Flash Next vocabulary head")?
            .pick(&rank.gpu, &rank.residual, rows, width)
    }

    fn propose(
        &mut self,
        jobs: &[Segment<'_>],
        depths: &[usize],
        checked: &Packed,
    ) -> Result<Vec<Vec<u32>>> {
        let mut out = vec![Vec::new(); jobs.len()];
        let mut previous = vec![0; jobs.len()];
        for step in 0..depths.iter().copied().max().unwrap_or(0) {
            let indices = depths
                .iter()
                .enumerate()
                .filter_map(|(i, &d)| (d > step && out[i].len() == step).then_some(i))
                .collect::<Vec<_>>();
            if indices.is_empty() {
                break;
            }
            let ids = indices
                .iter()
                .map(|&i| {
                    if step == 0 {
                        jobs[i].tokens[0]
                    } else {
                        out[i][step - 1]
                    }
                })
                .collect::<Vec<_>>();
            let round = indices
                .iter()
                .zip(&ids)
                .map(|(&i, id)| Segment {
                    preceding: &[],
                    tokens: std::slice::from_ref(id),
                    position: jobs[i].position + step,
                    score: false,
                    ..jobs[i].clone()
                })
                .collect::<Vec<_>>();
            let packed = self.pack(&round, Some(checked))?;
            self.draft_embed(&round, &packed)?;
            let rank = self
                .ranks
                .last_mut()
                .context("missing Flash Next draft rank")?;
            let gpu = &rank.gpu;
            let (model, head) = (
                rank.draft
                    .as_mut()
                    .context("missing Flash Next draft runtime")?,
                rank.head
                    .as_mut()
                    .context("missing Flash Next draft head")?,
            );
            let w = model.width;
            for (r, (&i, job)) in indices.iter().zip(&round).enumerate() {
                if step == 0 {
                    ensure!(
                        model.ends[job.slot] == Some(job.position),
                        "missing Flash Next target carry"
                    );
                    gpu.stream.memcpy_dtod(
                        &model.carry[job.slot],
                        &mut model.hidden_input.slice_mut(r * w..(r + 1) * w),
                    )?;
                } else {
                    convert(
                        gpu,
                        &model.stack,
                        &mut model.hidden_input,
                        previous[i] * w,
                        r * w,
                        w,
                    )?;
                }
                previous[i] = r;
            }
            let table = rank.pages.stage(gpu, &round)?;
            let spans = spans(&round, &packed, &table);
            let (positions, coords) = coordinates(gpu, &packed)?;
            model.model.propose_with_positions(
                gpu,
                &mut model.work,
                &mut model.state,
                &model.hidden_input,
                &model.embedding,
                &mut model.stack,
                &mut model.mixed,
                (&positions, coords.as_ref()),
                &spans,
            )?;
            for (i, token) in indices.into_iter().zip(head.pick_mixed(
                gpu,
                &model.mixed,
                round.len(),
                self.layout.text.hidden_size,
            )?) {
                if let Some(token) = token {
                    out[i].push(token);
                }
            }
        }
        Ok(out)
    }

    pub(super) fn teach(
        &mut self,
        jobs: &[Segment<'_>],
        packed: &Packed,
        commit: Option<&[Commit]>,
    ) -> Result<()> {
        let lessons = jobs
            .iter()
            .zip(&packed.rows)
            .enumerate()
            .map(|(i, (job, rows))| {
                let (n, skip) = commit.map_or((job.tokens.len(), 0), |c| (c[i].rows, c[i].skip));
                Lesson {
                    job,
                    row: rows.start,
                    commit: n,
                    skip,
                }
            })
            .filter(|l| l.commit != 0)
            .collect::<Vec<_>>();
        let training = lessons
            .iter()
            .filter(|l| l.commit > l.skip)
            .map(|l| {
                Ok(Segment {
                    preceding: &[],
                    tokens: &l.job.tokens[l.skip..l.commit],
                    position: l.job.position + l.skip,
                    score: false,
                    pages: l
                        .job
                        .pages
                        .prefix((l.job.position + l.commit).div_ceil(PAGE))
                        .context("missing Flash Next committed pages")?,
                    ..l.job.clone()
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let work = if training.is_empty() {
            None
        } else {
            let batch = self.pack(&training, Some(packed))?;
            self.draft_embed(&training, &batch)?;
            Some(batch)
        };
        let rank = self
            .ranks
            .last_mut()
            .context("missing Flash Next draft rank")?;
        let gpu = &rank.gpu;
        gpu.ctx.bind_to_thread()?;
        let d = rank
            .draft
            .as_mut()
            .context("missing Flash Next draft runtime")?;
        for l in &lessons {
            ensure!(
                l.job.position == 0 || d.ends[l.job.slot] == Some(l.job.position),
                "Flash Next draft lesson is not contiguous with its target carry"
            );
        }
        if let Some(batch) = work {
            for (l, rows) in lessons
                .iter()
                .filter(|l| l.commit > l.skip)
                .zip(&batch.rows)
            {
                d.shift(gpu, &rank.residual, l, rows.clone())?;
            }
            let table = rank.pages.stage(gpu, &training)?;
            let spans = spans(&training, &batch, &table);
            let (positions, coords) = coordinates(gpu, &batch)?;
            d.model.teach_with_positions(
                gpu,
                &mut d.work,
                &mut d.state,
                &d.hidden_input,
                &d.embedding,
                &mut d.stack,
                (&positions, coords.as_ref()),
                &spans,
            )?;
        }
        for l in &lessons {
            convert(
                gpu,
                &rank.residual,
                &mut d.carry[l.job.slot],
                (l.row + l.commit - 1) * d.width,
                0,
                d.width,
            )?;
            d.ends[l.job.slot] = Some(l.job.position + l.commit);
        }
        Ok(())
    }

    fn draft_embed(&mut self, jobs: &[Segment<'_>], batch: &Packed) -> Result<()> {
        let hidden = self.layout.text.hidden_size;
        let count = hidden * batch.ids.len();
        let (ranks, last) = self
            .ranks
            .split_last_mut()
            .map(|(last, others)| (others, last))
            .context("missing Flash Next ranks")?;
        let d = last
            .draft
            .as_mut()
            .context("missing Flash Next draft runtime")?;
        if let Some(input) = ranks.first_mut() {
            input.gpu.ctx.bind_to_thread()?;
            let staging = input
                .draft_embeddings
                .as_mut()
                .context("missing Flash Next embedding staging")?;
            input
                .embed
                .as_ref()
                .context("missing Flash Next token embedding")?
                .lookup(&input.gpu, &batch.ids, staging)?;
            overlay(
                input.vision.as_ref(),
                &input.gpu,
                staging,
                jobs,
                batch,
                hidden,
            )?;
            let handoff = match self.handoffs.as_mut_slice() {
                [handoff] => handoff,
                _ => &mut self.draft_handoff,
            };
            handoff.copy(&input.gpu, &last.gpu, staging, &mut d.embedding, count)?;
            self.links
                .get(0, ranks.len())
                .context("unplanned Flash Next draft embedding transfer")?
                .record(count * size_of::<u16>());
        } else {
            last.gpu.ctx.bind_to_thread()?;
            last.embed
                .as_ref()
                .context("missing Flash Next token embedding")?
                .lookup(&last.gpu, &batch.ids, &mut d.embedding)?;
            overlay(
                last.vision.as_ref(),
                &last.gpu,
                &mut d.embedding,
                jobs,
                batch,
                hidden,
            )?;
        }
        Ok(())
    }

    fn reject(&mut self, rejected: &[DraftRewind]) -> Result<()> {
        if rejected.is_empty() {
            return Ok(());
        }
        for rank in &mut self.ranks {
            rank.gpu.ctx.bind_to_thread()?;
            if let Some(work) = &mut rank.dense {
                for (i, layer, state) in &mut rank.layers {
                    if self.layout.text.layer_types[*i]
                        == ampweave_core::qwen_hybrid::LayerKind::LinearAttention
                    {
                        layer.rewind_verification(&rank.gpu, work, state, rejected)?;
                    }
                }
                rank.gpu.synchronize()?;
            }
        }
        Ok(())
    }
}

fn overlay(
    vision: Option<&super::VisionSite>,
    gpu: &Gpu,
    embed: &mut Half,
    jobs: &[Segment<'_>],
    batch: &Packed,
    hidden: usize,
) -> Result<()> {
    if let Some(vision) = vision {
        vision.overlays(jobs, batch, |values, from, dest| {
            let start = from * hidden;
            let end = start + dest.len() * hidden;
            ensure!(end <= values.len(), "short Flash Next draft vision output");
            gpu.stream.memcpy_dtod(
                &values.slice(start..end),
                &mut embed.slice_mut(dest.start * hidden..dest.end * hidden),
            )?;
            Ok(())
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod compact_panel_tests {
    use super::*;

    #[test]
    fn panels_keep_each_draft_and_its_peer_positions() {
        let sampled = [12, 13, 20, 21, 22, 30, 31, 32, 40];
        let mut remaining = CompactPanel {
            first: 0,
            sampled: &sampled,
            peers: &[0, 1, 8],
            ranges: &[(4, 2..5), (9, 5..8)],
        };
        let first = remaining.take(4).unwrap();
        assert_eq!(first.sampled, &sampled[..2]);
        assert_eq!(first.peers, [0, 1]);
        assert!(first.ranges.is_empty());
        let second = remaining.take(4).unwrap();
        assert_eq!(
            (second.first, second.sampled, second.ranges),
            (2, &sampled[2..5], &[(4, 2..5)][..])
        );
        let third = remaining.take(4).unwrap();
        assert_eq!(
            (third.first, third.sampled, third.ranges),
            (5, &sampled[5..], &[(9, 5..8)][..])
        );
        assert_eq!(third.peers, [8]);
        assert!(remaining.take(4).is_none());
    }
}
