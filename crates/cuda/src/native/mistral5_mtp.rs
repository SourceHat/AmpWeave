//! One-token greedy predictions from the embedded Mistral auxiliary block.
//! Its KV cursor is independent of the target's prompt and decode cursor.
use super::{DeviceInput, Matrix, RequestState, Runner};
use ampweave_core::scheduler::{
    Batch, DraftLane, GenerationRow, RequestId, SampledDraft, ScoreRow,
};
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;

impl Runner {
    pub fn enable_mtp(&mut self) -> Result<()> {
        let block = self
            .weights
            .mtp
            .as_ref()
            .context("model has no Mistral draft head")?;
        let c = &self.weights.config;
        ensure!(
            block.expert_hidden == c.expert_intermediate_size
                && block.matrix("eh_proj.weight")?.input() == 2 * c.hidden_size
                && block.matrix("eh_proj.weight")?.output() == c.hidden_size
                && block.matrix("attn_q.weight")?.output() == c.num_attention_heads * c.head_dim,
            "unsupported Mistral draft block geometry"
        );
        self.mtp_enabled = true;
        Ok(())
    }

    pub fn draft_depth(&self) -> usize {
        usize::from(self.mtp_enabled)
    }

    fn greedy_pick(&self, dev: &mut RequestState) -> Result<Option<u32>> {
        let picks = self.gpu.argmax(
            &dev.projection,
            &mut dev.pick_scores,
            &mut dev.pick_indices,
            &mut dev.pick_id,
            (1, self.weights.vocab_size),
        )?;
        Ok(picks[0])
    }

    fn draft_step(&self, dev: &mut RequestState, input: u32, predict: bool) -> Result<Option<u32>> {
        let w = &self.weights;
        let b = w.mtp.as_ref().context("missing Mistral draft head")?;
        let g = &self.gpu;
        let h = w.config.hidden_size;
        let eps = w.config.rms_norm_eps;
        ensure!(dev.draft_position < dev.capacity && dev.projection.len() >= h * 2);
        // output_head left the target's normalized hidden state in this buffer.
        g.mistral5_rms_f32(
            &mut dev.residual_before_mixer,
            &dev.normalized,
            self.device_vector(b, "hnorm.weight")?,
            h,
            eps,
        )?;
        let Matrix::Packed(embedding) = &w.embedding else {
            anyhow::bail!("expected packed Mistral embedding");
        };
        g.upload_view(&[input as i32], &mut dev.token_ids)?;
        embedding.gather_q8_exact(g, &dev.token_ids, &mut dev.normalized)?;
        g.mistral5_rms_f32(
            &mut dev.projection,
            &dev.normalized,
            self.device_vector(b, "enorm.weight")?,
            h,
            eps,
        )?;
        g.copy_view(
            &dev.residual_before_mixer.slice(..h),
            &mut dev.projection.slice_mut(h..2 * h),
        )?;
        self.device_project(
            dev,
            b.matrix("eh_proj.weight")?,
            DeviceInput::Projection,
            2 * h,
        )?;
        g.copy_view(&dev.projection.slice(..h), &mut dev.residual.slice_mut(..h))?;
        if predict {
            g.mistral5_rms_f32(
                &mut dev.residual_before_mixer,
                &dev.residual,
                self.device_vector(b, "moe_sc_norm.weight")?,
                h,
                eps,
            )?;
        }
        g.mistral5_rms_f32(
            &mut dev.normalized,
            &dev.residual,
            self.device_vector(b, "attn_norm.weight")?,
            h,
            eps,
        )?;
        self.attention_device(dev, b)?;
        dev.draft_position += 1;
        if !predict {
            return Ok(None);
        }
        g.copy_view(&dev.residual_before_mixer.slice(..h), &mut dev.normalized)?;
        self.device_moe(dev, b)?;
        g.mistral5_rms_f32(
            &mut dev.normalized,
            &dev.residual,
            self.device_vector(b, "shared_head_norm.weight")?,
            h,
            eps,
        )?;
        self.device_project(dev, &w.output, DeviceInput::Normalized, h)?;
        self.greedy_pick(dev)
    }

    pub fn score_with_draft(
        &mut self,
        batch: &Batch,
        greedy: bool,
        limits: &[usize],
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        self.generate(batch, greedy, limits, None)
    }

    pub fn score_sampled(
        &mut self,
        batch: &Batch,
        limits: &[usize],
        sampling: SampledDraft<'_>,
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        self.generate(batch, false, limits, Some(sampling))
    }

    fn generate(
        &mut self,
        batch: &Batch,
        greedy: bool,
        limits: &[usize],
        mut sampling: Option<SampledDraft<'_>>,
    ) -> Result<Vec<(RequestId, GenerationRow)>> {
        let mut proposals = BTreeMap::new();
        if self.mtp_enabled && (greedy || sampling.is_some()) {
            for (index, (item, &limit)) in batch.items.iter().zip(limits).enumerate() {
                if limit == 0 || item.prefill || !item.logits || item.tokens.len() != 1 {
                    continue;
                }
                let mut dev = self
                    .device_states
                    .remove(&item.id)
                    .context("missing Mistral draft state")?;
                ensure!(item.start_pos == dev.position);
                dev.reserve(&self.gpu, dev.position + 2, self.context)?;
                if let Some(next) = self.draft_step(&mut dev, item.tokens[0], true)? {
                    proposals.insert(item.id, (index, next));
                }
                self.device_states.insert(item.id, dev);
            }
        }
        let mut rows = Vec::new();
        for (id, row) in self.score(batch, greedy)? {
            let Some(&(index, proposed)) = proposals.get(&id) else {
                rows.push((id, GenerationRow::Single(row)));
                continue;
            };
            let mut pick = |row: ScoreRow| -> Result<Option<u32>> {
                match row {
                    ScoreRow::Greedy(token) => Ok(Some(token)),
                    ScoreRow::Invalid => Ok(None),
                    ScoreRow::Logits(scores) => {
                        let sampler = sampling
                            .as_mut()
                            .context("missing Mistral target sampler")?;
                        ensure!(sampler.lanes.get(index) == Some(&true));
                        let lane = DraftLane {
                            index,
                            proposals: &[],
                            scores: &[&scores],
                        };
                        match (sampler.verify)(&[lane])?.pop() {
                            Some((GenerationRow::Sampled(token), 1)) => Ok(Some(token)),
                            Some((GenerationRow::Single(ScoreRow::Invalid), 0)) => Ok(None),
                            _ => anyhow::bail!("invalid Mistral target sample"),
                        }
                    }
                }
            };
            let Some(verified) = pick(row)? else {
                rows.push((id, GenerationRow::Single(ScoreRow::Invalid)));
                continue;
            };
            // Commit after comparison. A miss never writes speculative GDP,
            // convolution or attention state, so there is nothing to rewind.
            let mut tokens = vec![verified];
            if proposed == verified {
                let mut dev = self
                    .device_states
                    .remove(&id)
                    .context("missing Mistral verification state")?;
                self.draft_step(&mut dev, proposed, false)?;
                self.device_token(&mut dev, proposed, true, None)?;
                let bonus = if greedy {
                    self.greedy_pick(&mut dev)?
                } else {
                    pick(ScoreRow::Logits(
                        self.gpu
                            .download_prefix(&dev.projection, self.weights.vocab_size)?,
                    ))?
                };
                self.device_states.insert(id, dev);
                let Some(bonus) = bonus else {
                    rows.push((id, GenerationRow::Single(ScoreRow::Invalid)));
                    continue;
                };
                tokens.push(bonus);
            }
            rows.push((
                id,
                GenerationRow::Verified {
                    tokens,
                    proposed: 1,
                },
            ));
        }
        Ok(rows)
    }
}
