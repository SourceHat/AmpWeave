use super::{
    Gpu,
    ampweave::{ExpertLayer, ExpertPath},
    gguf::PackedLinear,
    inkling_ops::{Conv, Ops, Tensor},
    inkling_q8::{AttentionScratch, Q8, decode_splits, ordered_stripe},
};
use ampweave_core::{
    ampweave::vision::{ImageInput, ImageRejection, MAX_IMAGE_TOKENS, Vision},
    ampweave::{Budget, Checkpoint, Inkling, PAGE, TextConfig},
    gguf::Archive,
    model::Dtype,
    scheduler::{Batch, InklingPrefixPolicy, PageIds, RequestId, ScoreRow, SnapshotKey, Work},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaGraph, CudaSlice, DriverError, sys};
use std::{collections::BTreeMap, ops::Range};

#[cfg(test)]
mod geometry_trace;
mod gguf_weights;
pub(super) mod loader;
mod lookup;
mod stock;
mod vision;

const TEXT: &str = "model.llm";

enum LayerExperts {
    Mixed(ExpertLayer),
    Stock(stock::StockExpertLayer),
    Gguf(gguf_weights::Layer),
}

impl LayerExperts {
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        gpu: &Gpu,
        input: &CudaSlice<u16>,
        ids: &CudaSlice<i32>,
        routes: &CudaSlice<f32>,
        output: &mut CudaSlice<u16>,
        workspace: &mut CudaSlice<u8>,
        rows: usize,
        gate_cap: f32,
        up_cap: f32,
        ordered: bool,
    ) -> Result<()> {
        match self {
            Self::Mixed(layer) => layer.forward(
                gpu,
                input,
                ids,
                routes,
                output,
                workspace,
                rows,
                gate_cap,
                up_cap,
                if ordered {
                    ExpertPath::Tensor
                } else if rows <= 2 {
                    ExpertPath::Direct
                } else {
                    ExpertPath::Integer
                },
            ),
            Self::Stock(layer) => layer.forward(
                gpu, input, ids, routes, output, workspace, rows, gate_cap, up_cap,
            ),
            Self::Gguf(layer) => layer.forward(
                gpu, input, ids, routes, output, workspace, rows, gate_cap, up_cap,
            ),
        }
    }
}

struct Vocabulary {
    embed: PackedLinear,
    head: PackedLinear,
    int8_decode: bool,
}

struct Weights {
    dense: BTreeMap<String, Tensor>,
    vocabulary: Option<Vocabulary>,
}

impl Weights {
    fn get(&self, name: &str) -> Result<&Tensor> {
        self.dense
            .get(name)
            .with_context(|| format!("missing Inkling tensor {name}"))
    }
}

struct Item<'a> {
    work: &'a Work,
    rows: Range<usize>,
    slot: usize,
}

type Evaluation = (Vec<(RequestId, i32)>, Option<Tensor>);

fn positions<'a>(items: &'a [Item<'a>]) -> impl Iterator<Item = (Range<usize>, usize, usize)> + 'a {
    items
        .iter()
        .map(|i| (i.rows.clone(), i.slot, i.work.start_pos))
}

struct Visit {
    kv: Q8,
    key: Conv,
    value: Conv,
    attn: Conv,
    mlp: Conv,
}

impl Visit {
    fn copy(&mut self, gpu: &Gpu, from: usize, to: usize, window: Option<usize>) -> Result<()> {
        if let Some(window) = window {
            self.kv.copy_ring(gpu, from * window, to * window, window)?;
        }
        for conv in [
            &mut self.key,
            &mut self.value,
            &mut self.attn,
            &mut self.mlp,
        ] {
            conv.copy_slot(gpu, from, to)?;
        }
        Ok(())
    }
}

struct Scratch {
    experts: CudaSlice<u8>,
    q8: AttentionScratch,
    page_tables: Vec<PageTable>,
}

struct PageTable {
    device: CudaSlice<u32>,
    staged: PageIds,
}

impl PageTable {
    fn new(gpu: &Gpu, context: usize) -> Result<Self> {
        let count = context.div_ceil(PAGE);
        Ok(Self {
            device: gpu.zeros(count)?,
            staged: PageIds::default(),
        })
    }

    fn stage(&mut self, gpu: &Gpu, work: &Work, context: usize, pool: usize) -> Result<()> {
        let ids = &work.pages;
        ensure!(
            work.start_pos
                .checked_add(work.tokens.len())
                .is_some_and(|end| end <= context && end.div_ceil(PAGE) == ids.len())
                && ids.len() <= self.device.len(),
            "invalid Inkling page table length"
        );
        if std::ptr::eq(self.staged.as_slice(), ids.as_slice()) {
            return Ok(());
        }
        // A slot may be reused by another request. Only its equal prefix is already on the GPU.
        let keep = self.staged.common_prefix_len(ids);
        let changed = &ids[keep..];
        ensure!(
            changed.iter().all(|&page| (page as usize) < pool / PAGE),
            "Inkling page table points outside the cache"
        );
        if !changed.is_empty() {
            gpu.stream
                .memcpy_htod(changed, &mut self.device.slice_mut(keep..ids.len()))?;
        }
        self.staged = ids.clone();
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct DecodeLane {
    slot: usize,
    global_splits: usize,
    local_splits: usize,
    global_partition: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DecodeKey {
    Single(DecodeLane),
    Pair([DecodeLane; 2]),
}

impl DecodeKey {
    fn lanes(&self) -> &[DecodeLane] {
        match self {
            Self::Single(lane) => std::slice::from_ref(lane),
            Self::Pair(lanes) => lanes,
        }
    }
}

struct DecodeInput {
    token: CudaSlice<i32>,
    position: CudaSlice<i32>,
    key: DecodeKey,
}

struct DecodeReplay {
    input: DecodeInput,
    result: CudaSlice<f32>,
    graph: Option<CudaGraph>,
}

struct Greedy {
    capped: CudaSlice<f32>,
    scores: CudaSlice<f32>,
    indices: CudaSlice<i32>,
    selected: CudaSlice<i32>,
}

pub struct InklingRunner {
    gpu: Gpu,
    t: TextConfig,
    weights: Weights,
    experts: Vec<LayerExperts>,
    visits: Vec<Visit>,
    scratch: Scratch,
    slots: usize,
    prefix_rings: usize,
    active: BTreeMap<RequestId, usize>,
    snapshots: BTreeMap<SnapshotKey, usize>,
    budget: Budget,
    max_rows: usize,
    vision: Option<Vision>,
    images: BTreeMap<RequestId, Vec<vision::Embeds>>,
    lookup: lookup::Lookup,
    replays: Vec<Option<DecodeReplay>>,
    graph_enabled: bool,
    pair_replay: Option<DecodeReplay>,
    pair_enabled: bool,
    ordered_experts: bool,
    greedy: Option<Greedy>,
    context: usize,
    pool: usize,
}

pub struct InklingMemoryPlan {
    pub budget: Budget,
    expert_workspace: usize,
}

impl InklingRunner {
    pub fn load(
        gpu: Gpu,
        ckpt: Checkpoint,
        context: usize,
        pool: usize,
        slots: usize,
        max_rows: usize,
        limit_bytes: Option<u64>,
    ) -> Result<Self> {
        Self::load_with_prefix_policy(
            gpu,
            ckpt,
            context,
            pool,
            slots,
            max_rows,
            limit_bytes,
            InklingPrefixPolicy::Exact,
        )
    }

    /// Estimate the same allocations as load without opening a CUDA context.
    pub fn memory_plan(
        ckpt: &Checkpoint,
        context: usize,
        pool: usize,
        slots: usize,
        max_rows: usize,
        prefix_policy: InklingPrefixPolicy,
    ) -> Result<InklingMemoryPlan> {
        let t = &ckpt.config.text_config;
        let e = t.experts();
        let expert_workspace = if ckpt.is_stock_exl3() {
            stock::StockExpertLayer::workspace_bytes(max_rows, e)?
        } else {
            ExpertLayer::workspace_bytes(max_rows, e)?
        };
        Self::plan(
            &ckpt.config,
            ckpt.manifest.weight_bytes - ckpt.host_visual_bytes(),
            context,
            pool,
            slots,
            max_rows,
            prefix_policy,
            expert_workspace,
            0,
            ckpt.host_visual_bytes() != 0,
        )
    }

    pub fn gguf_memory_plan(
        archive: &Archive,
        config: &Inkling,
        context: usize,
        pool: usize,
        slots: usize,
        max_rows: usize,
    ) -> Result<InklingMemoryPlan> {
        let t = &config.text_config;
        let layout = gguf_weights::Layout::read(archive, t)?;
        Self::plan(
            config,
            layout.resident_bytes,
            context,
            pool,
            slots,
            max_rows,
            InklingPrefixPolicy::Exact,
            gguf_weights::Layer::workspace_bytes(max_rows, t.experts())?,
            layout.upload_workspace,
            config.vision_config.is_some(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn plan(
        config: &Inkling,
        weights: u64,
        context: usize,
        pool: usize,
        slots: usize,
        max_rows: usize,
        prefix_policy: InklingPrefixPolicy,
        expert_workspace: usize,
        upload_workspace: u64,
        cpu_vision: bool,
    ) -> Result<InklingMemoryPlan> {
        let t = &config.text_config;
        let e = t.experts();
        let vision = config.vision_config.as_ref();
        let vision_workspace = if let Some(v) = vision {
            v.validate(t.hidden_size)?;
            let scratch = if cpu_vision {
                0
            } else {
                v.max_patch_rows() * (48 * v.hidden_size + 8 * v.projection_hidden_dim)
            };
            (scratch + slots * MAX_IMAGE_TOKENS * t.hidden_size * 2) as u64
        } else {
            0
        };
        let workspace = expert_workspace as u64
            + vision_workspace
            + ((e.hidden * 144
                + t.num_attention_heads * t.rel_extent * 4
                + t.num_attention_heads * 128 * 12
                + 8192)
                * max_rows) as u64
            + ((t.vocab_size + t.unpadded_vocab_size) * slots * 4) as u64
            + (context.div_ceil(PAGE) * slots * std::mem::size_of::<u32>()) as u64
            + upload_workspace
            + (256 << 20);
        let budget = Budget::new(
            t,
            weights,
            context,
            pool,
            slots,
            prefix_policy.rings(),
            workspace,
        )?;
        Ok(InklingMemoryPlan {
            budget,
            expert_workspace,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with_prefix_policy(
        gpu: Gpu,
        ckpt: Checkpoint,
        context: usize,
        pool: usize,
        slots: usize,
        max_rows: usize,
        limit_bytes: Option<u64>,
        prefix_policy: InklingPrefixPolicy,
    ) -> Result<Self> {
        let plan = Self::memory_plan(&ckpt, context, pool, slots, max_rows, prefix_policy)?;
        plan.budget.fit(gpu.memory()?.0 as u64, limit_bytes)?;
        let t = &ckpt.config.text_config;
        let e = t.experts();
        gpu.full_precision_reduction(true)?;
        let (experts, weights) = if ckpt.is_stock_exl3() {
            let (layers, dense) = loader::load_stock(&gpu, &ckpt)?;
            (layers.into_iter().map(LayerExperts::Stock).collect(), dense)
        } else if ckpt.is_streaming() {
            let (layers, dense) = loader::load(&gpu, &ckpt)?;
            (layers.into_iter().map(LayerExperts::Mixed).collect(), dense)
        } else {
            let mut experts = Vec::with_capacity(t.num_hidden_layers);
            for i in 0..t.num_hidden_layers {
                experts.push(LayerExperts::Mixed(ExpertLayer::load(
                    &gpu,
                    &ckpt.archive,
                    i,
                    e,
                )?));
            }
            let mut weights = BTreeMap::new();
            for (name, meta) in &ckpt.archive.tensors {
                if name.contains(".mlp.experts.") || ckpt.host_tensor(name) {
                    continue;
                }
                let bytes = ckpt.archive.read(name)?;
                let tensor = match meta.dtype {
                    Dtype::Bf16 => {
                        let words = bytes
                            .chunks_exact(2)
                            .map(|b| u16::from_le_bytes(b.try_into().unwrap()))
                            .collect::<Vec<_>>();
                        Tensor::from(gpu.upload(&words)?)
                    }
                    Dtype::F32 => {
                        let words = bytes
                            .chunks_exact(4)
                            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                            .collect::<Vec<_>>();
                        Tensor::from(gpu.upload(&words)?)
                    }
                    _ => anyhow::bail!("unexpected nonexpert dtype: {name}"),
                };
                weights.insert(name.clone(), tensor);
            }
            (experts, weights)
        };
        Self::initialize(
            gpu,
            ckpt.config,
            Weights {
                dense: weights,
                vocabulary: None,
            },
            experts,
            plan,
            context,
            pool,
            slots,
            max_rows,
            prefix_policy,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_gguf(
        gpu: Gpu,
        archive: Archive,
        config: Inkling,
        context: usize,
        pool: usize,
        slots: usize,
        max_rows: usize,
        limit_bytes: Option<u64>,
        int8_decode: bool,
    ) -> Result<Self> {
        let t = &config.text_config;
        let layout = gguf_weights::Layout::read(&archive, t)?;
        let prefix_policy = InklingPrefixPolicy::Exact;
        let plan = Self::plan(
            &config,
            layout.resident_bytes,
            context,
            pool,
            slots,
            max_rows,
            prefix_policy,
            gguf_weights::Layer::workspace_bytes(max_rows, t.experts())?,
            layout.upload_workspace,
            config.vision_config.is_some(),
        )?;
        plan.budget.fit(gpu.memory()?.0 as u64, limit_bytes)?;
        gpu.full_precision_reduction(true)?;
        let (experts, weights) = layout.upload(&archive, &gpu, t, int8_decode)?;
        Self::initialize(
            gpu,
            config,
            weights,
            experts,
            plan,
            context,
            pool,
            slots,
            max_rows,
            prefix_policy,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn initialize(
        gpu: Gpu,
        config: Inkling,
        weights: Weights,
        experts: Vec<LayerExperts>,
        plan: InklingMemoryPlan,
        context: usize,
        pool: usize,
        slots: usize,
        max_rows: usize,
        prefix_policy: InklingPrefixPolicy,
    ) -> Result<Self> {
        let InklingMemoryPlan {
            budget,
            expert_workspace,
        } = plan;
        let t = &config.text_config;
        let e = t.experts();
        let prefix_rings = prefix_policy.rings();
        let rings = slots + prefix_rings;
        let visits = t
            .visits()
            .map(|layer| {
                let (_, k, d) = t.heads(layer);
                let c = |width| Conv::new(&gpu, width, t.sconv_kernel_size, rings);
                Ok(Visit {
                    kv: Q8::new(
                        &gpu,
                        k,
                        if t.is_local(layer) {
                            rings * t.sliding_window_size
                        } else {
                            pool
                        },
                    )?,
                    key: c(k * d)?,
                    value: c(k * d)?,
                    attn: c(e.hidden)?,
                    mlp: c(e.hidden)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let scratch = Scratch {
            experts: gpu.zeros(expert_workspace)?,
            q8: AttentionScratch::new(
                &gpu,
                t.num_attention_heads,
                t.num_key_value_heads,
                max_rows,
            )?,
            page_tables: (0..slots)
                .map(|_| PageTable::new(&gpu, context))
                .collect::<Result<Vec<_>>>()?,
        };
        gpu.synchronize()?;
        Ok(Self {
            gpu,
            t: config.text_config,
            weights,
            experts,
            visits,
            scratch,
            slots,
            prefix_rings,
            active: BTreeMap::new(),
            snapshots: BTreeMap::new(),
            budget,
            max_rows,
            vision: config.vision_config,
            images: BTreeMap::new(),
            lookup: lookup::Lookup::default(),
            replays: (0..slots).map(|_| None).collect(),
            graph_enabled: true,
            pair_replay: None,
            pair_enabled: false,
            ordered_experts: false,
            greedy: None,
            context,
            pool,
        })
    }

    pub fn budget(&self) -> &Budget {
        &self.budget
    }

    pub fn warmup(&mut self, token: u32) -> Result<()> {
        ensure!(
            self.active.is_empty() && self.snapshots.is_empty(),
            "Inkling warmup requires an unused request cache"
        );
        ensure!(
            (token as usize) < self.t.unpadded_vocab_size,
            "Inkling warmup token is outside the vocabulary"
        );
        self.schedule(&[0], &[], &[])?;
        let checked = (|| {
            for pos in 0..self.context.min(2) {
                let batch = Batch {
                    epoch: 0,
                    items: vec![Work {
                        id: 0,
                        start_pos: pos,
                        tokens: vec![token],
                        pages: vec![0].into(),
                        logits: true,
                        prefill: pos == 0,
                        save_state: false,
                    }],
                };
                let rows = self
                    .score(&batch, pos != 0 && self.greedy.is_some())
                    .with_context(|| format!("Inkling warmup at position {pos}"))?;
                let valid = match rows.as_slice() {
                    [(0, ScoreRow::Logits(scores))] => {
                        scores.len() == self.t.unpadded_vocab_size
                            && scores.iter().all(|x| x.is_finite())
                    }
                    [(0, ScoreRow::Greedy(id))] => (*id as usize) < self.t.unpadded_vocab_size,
                    _ => false,
                };
                ensure!(valid, "invalid Inkling warmup output at position {pos}");
            }
            Ok(())
        })();
        self.active.remove(&0);
        checked
    }

    pub fn schedule(
        &mut self,
        live: &[RequestId],
        restore: &[(RequestId, SnapshotKey)],
        retained: &[SnapshotKey],
    ) -> Result<()> {
        self.active.retain(|id, _| live.contains(id));
        self.lookup.retain(live);
        self.images.retain(|id, _| live.contains(id));
        for &id in live {
            if self.active.contains_key(&id) {
                continue;
            }
            let slot = (0..self.slots)
                .find(|s| !self.active.values().any(|v| v == s))
                .context("no Inkling request state slot")?;
            self.active.insert(id, slot);
        }
        for &(id, source) in restore {
            let from = *self
                .snapshots
                .get(&source)
                .context("missing Inkling prefix state")?;
            let to = *self
                .active
                .get(&id)
                .context("request has no Inkling state slot")?;
            self.copy_state(from, to)?;
        }
        self.snapshots.retain(|id, _| retained.contains(id));
        Ok(())
    }

    pub fn prepare_images(&mut self, id: RequestId, images: Vec<ImageInput>) -> Result<()> {
        if images.is_empty() {
            return Ok(());
        }
        let cfg = self.vision.as_ref().ok_or(ImageRejection::Unsupported)?;
        let encoded = images
            .into_iter()
            .map(|img| vision::encode(&self.gpu, &self.weights, cfg, img))
            .collect::<Result<Vec<_>>>();
        let images = match encoded {
            Err(error)
                if error
                    .downcast_ref::<DriverError>()
                    .is_some_and(|e| e.0 == sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY) =>
            {
                // The temporary buffers have been dropped. Drain their stream before reusing it.
                self.gpu
                    .synchronize()
                    .context("drain rejected Inkling image")?;
                return Err(ImageRejection::DeviceMemory.into());
            }
            other => other?,
        };
        self.images.insert(id, images);
        Ok(())
    }

    fn copy_state(&mut self, from: usize, to: usize) -> Result<()> {
        for (cache, layer) in self.visits.iter_mut().zip(self.t.visits()) {
            let window = self.t.is_local(layer).then_some(self.t.sliding_window_size);
            cache.copy(&self.gpu, from, to, window)?;
        }
        Ok(())
    }

    pub fn snapshot(&mut self, key: SnapshotKey) -> Result<()> {
        let from = *self
            .active
            .get(&key.request)
            .context("snapshot request has no slot")?;
        ensure!(
            key.tokens != 0 && key.tokens <= self.context && key.tokens.is_multiple_of(PAGE),
            "snapshot is not on a complete page"
        );
        let to = (self.slots..self.slots + self.prefix_rings)
            .find(|s| !self.snapshots.values().any(|v| v == s))
            .context("no free Inkling prefix snapshot")?;
        self.copy_state(from, to)?;
        self.snapshots.insert(key, to);
        Ok(())
    }

    pub fn enable_gpu_greedy(&mut self) -> Result<()> {
        self.greedy = Some(Greedy {
            capped: self.gpu.zeros(self.slots * self.t.unpadded_vocab_size)?,
            scores: self.gpu.zeros(self.slots * 32)?,
            indices: self.gpu.zeros(self.slots * 32)?,
            selected: self.gpu.zeros(self.slots)?,
        });
        Ok(())
    }

    /// Select the experimental position-based partition order before serving.
    pub fn set_ordered_attention(&mut self, enabled: bool) {
        self.scratch.q8.set_ordered(enabled);
        self.replays.iter_mut().for_each(|entry| *entry = None);
        self.pair_replay = None;
    }

    /// Select the experimental math for mixed AmpWeave weights before warming up.
    pub fn set_ordered_math(&mut self, enabled: bool) {
        self.gpu.set_stable_bf16_matmul(enabled);
        self.ordered_experts = enabled;
        self.set_ordered_attention(enabled);
    }

    pub fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
        self.score(batch, false)?
            .into_iter()
            .map(|(id, row)| match row {
                ScoreRow::Logits(row) => Ok((id, row)),
                _ => anyhow::bail!("expected an Inkling logit row"),
            })
            .collect()
    }

    pub fn score(&mut self, batch: &Batch, greedy: bool) -> Result<Vec<(RequestId, ScoreRow)>> {
        if self.graph_enabled
            && let Some(key) = self.decode_key(batch)?
            && self.replay(batch, key)?
        {
            let entry = match key {
                DecodeKey::Single(lane) => &self.replays[lane.slot],
                DecodeKey::Pair(_) => &self.pair_replay,
            };
            let raw = &entry.as_ref().context("missing decode replay")?.result;
            if let Some(g) = self.greedy.as_mut().filter(|_| greedy) {
                let selected = Self::gpu_greedy(&self.gpu, &self.t, g, raw, batch.items.len())?;
                return Ok(batch
                    .items
                    .iter()
                    .zip(selected)
                    .map(|(work, token)| (work.id, ScoreRow::from_pick(token)))
                    .collect());
            }
            let scores = self.gpu.download(raw)?;
            return Ok(batch
                .items
                .iter()
                .zip(scores.chunks_exact(self.t.vocab_size))
                .map(|(work, row)| (work.id, ScoreRow::Logits(self.softcap(row))))
                .collect());
        }
        let (targets, scores) = self.evaluate(batch, None)?;
        if let Some(scores) = scores {
            let raw = scores.float()?;
            if let Some(g) = self.greedy.as_mut().filter(|_| greedy) {
                let selected = Self::gpu_greedy(&self.gpu, &self.t, g, raw, targets.len())?;
                return Ok(targets
                    .into_iter()
                    .zip(selected)
                    .map(|((id, _), token)| (id, ScoreRow::from_pick(token)))
                    .collect());
            }
            let logits = self.gpu.download(raw)?;
            Ok(targets
                .into_iter()
                .zip(logits.chunks_exact(self.t.vocab_size))
                .map(|((id, _), row)| (id, ScoreRow::Logits(self.softcap(row))))
                .collect())
        } else {
            self.gpu.synchronize()?;
            Ok(Vec::new())
        }
    }

    fn gpu_greedy(
        gpu: &Gpu,
        config: &TextConfig,
        state: &mut Greedy,
        logits: &CudaSlice<f32>,
        rows: usize,
    ) -> Result<Vec<Option<u32>>> {
        let vocab = config.unpadded_vocab_size;
        Ops(gpu).cap_logits(
            logits,
            &mut state.capped,
            (rows, config.vocab_size, vocab),
            config.final_logit_softcapping,
        )?;
        gpu.argmax(
            &state.capped,
            &mut state.scores,
            &mut state.indices,
            &mut state.selected,
            (rows, vocab),
        )
    }

    fn softcap(&self, row: &[f32]) -> Vec<f32> {
        let cap = self.t.final_logit_softcapping;
        row[..self.t.unpadded_vocab_size]
            .iter()
            .map(|&v| cap * (v / cap).tanh())
            .collect()
    }

    fn decode_key(&self, batch: &Batch) -> Result<Option<DecodeKey>> {
        let is_decode = |w: &Work| !w.prefill && w.logits && w.tokens.len() == 1;
        let lane = |w: &Work| -> Result<DecodeLane> {
            ensure!(
                w.start_pos < self.context && (w.tokens[0] as usize) < self.t.vocab_size,
                "invalid Inkling decode coordinates"
            );
            let length = w.start_pos + 1;
            let window = self.t.sliding_window_size;
            let (global_splits, local_splits, global_partition) = if self.scratch.q8.ordered() {
                let global = ordered_stripe(w.start_pos, 1, 0, usize::MAX)?;
                let local = ordered_stripe(w.start_pos, 1, window, usize::MAX)?;
                (global.splits, local.splits, global.keys)
            } else {
                (
                    decode_splits(&self.gpu, self.t.num_key_value_heads, length),
                    decode_splits(
                        &self.gpu,
                        self.t.swa_num_key_value_heads,
                        length.min(window),
                    ),
                    0,
                )
            };
            Ok(DecodeLane {
                slot: *self.active.get(&w.id).context("missing decode slot")?,
                global_splits,
                local_splits,
                global_partition,
            })
        };
        Ok(match batch.items.as_slice() {
            [work] if is_decode(work) => Some(DecodeKey::Single(lane(work)?)),
            [a, b] if self.pair_enabled && is_decode(a) && is_decode(b) => {
                let lanes = [lane(a)?, lane(b)?];
                ensure!(lanes[0].slot != lanes[1].slot, "duplicate decode slot");
                Some(DecodeKey::Pair(lanes))
            }
            _ => None,
        })
    }

    fn replay_entry(&mut self, key: DecodeKey) -> &mut Option<DecodeReplay> {
        match key {
            DecodeKey::Single(lane) => &mut self.replays[lane.slot],
            DecodeKey::Pair(_) => &mut self.pair_replay,
        }
    }

    fn replay(&mut self, batch: &Batch, key: DecodeKey) -> Result<bool> {
        let mut tokens = [0; 2];
        let mut positions = [0; 2];
        let rows = key.lanes().len();
        for (i, (lane, work)) in key.lanes().iter().zip(&batch.items).enumerate() {
            self.scratch.page_tables[lane.slot].stage(&self.gpu, work, self.context, self.pool)?;
            tokens[i] = work.tokens[0].try_into()?;
            positions[i] = work.start_pos.try_into()?;
        }
        let mut entry = match self.replay_entry(key).take() {
            Some(entry) => entry,
            None => DecodeReplay {
                input: DecodeInput {
                    token: self.gpu.zeros(rows)?,
                    position: self.gpu.zeros(rows)?,
                    key,
                },
                result: self.gpu.zeros(rows * self.t.vocab_size)?,
                graph: None,
            },
        };
        if entry.input.key != key {
            entry.graph = None;
            entry.input.key = key;
        }
        let gpu = &self.gpu;
        gpu.stream
            .memcpy_htod(&tokens[..rows], &mut entry.input.token)?;
        gpu.stream
            .memcpy_htod(&positions[..rows], &mut entry.input.position)?;
        if entry.graph.is_none() {
            let stream = gpu.stream.clone();
            let captured = (|| -> Result<CudaGraph> {
                stream
                    .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                let output = (|| -> Result<()> {
                    let (_, scores) = self.evaluate(batch, Some(&entry.input))?;
                    let scores = scores.context("decode graph produced no logits")?;
                    stream.memcpy_dtod(scores.float()?, &mut entry.result)?;
                    Ok(())
                })();
                let graph = stream.end_capture(sys::CUgraphInstantiate_flags(0));
                output?;
                graph?.context("empty Inkling decode graph")
            })();
            match captured {
                Ok(graph) => entry.graph = Some(graph),
                Err(error) => {
                    match key {
                        DecodeKey::Single(_) => {
                            self.graph_enabled = false;
                            self.replays.iter_mut().for_each(|entry| *entry = None);
                            self.pair_replay = None;
                        }
                        DecodeKey::Pair(_) => self.pair_enabled = false,
                    }
                    eprintln!("Inkling {rows}-row decode graph unavailable: {error}");
                    return Ok(false);
                }
            }
        }
        entry.graph.as_ref().unwrap().launch()?;
        *self.replay_entry(key) = Some(entry);
        Ok(true)
    }

    pub fn has_decode_replay(&self) -> bool {
        self.replays.iter().flatten().any(|r| r.graph.is_some())
    }

    /// Select replay or the eager control before a diagnostic run.
    pub fn set_decode_replay(&mut self, enabled: bool) {
        self.graph_enabled = enabled;
        self.replays.iter_mut().for_each(|entry| *entry = None);
        self.pair_replay = None;
    }

    pub fn set_pair_decode_replay(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            !enabled || self.slots >= 2,
            "pair replay requires two request slots"
        );
        self.pair_enabled = enabled;
        if !enabled {
            self.pair_replay = None;
        }
        Ok(())
    }

    pub fn has_pair_decode_replay(&self) -> bool {
        self.pair_replay.as_ref().is_some_and(|r| r.graph.is_some())
    }

    fn evaluate(&mut self, batch: &Batch, replay: Option<&DecodeInput>) -> Result<Evaluation> {
        self.evaluate_rows(batch, replay, None)
    }

    fn evaluate_rows(
        &mut self,
        batch: &Batch,
        replay: Option<&DecodeInput>,
        verify: Option<RequestId>,
    ) -> Result<Evaluation> {
        let mut cursor = 0;
        let items = batch
            .items
            .iter()
            .map(|work| {
                let start = cursor;
                cursor += work.tokens.len();
                ensure!(!work.tokens.is_empty(), "empty Inkling work");
                Ok(Item {
                    work,
                    rows: start..cursor,
                    slot: *self.active.get(&work.id).context("missing request state")?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            cursor > 0 && cursor <= self.max_rows,
            "Inkling batch exceeds its workspace"
        );
        if replay.is_none() {
            for item in &items {
                self.scratch.page_tables[item.slot].stage(
                    &self.gpu,
                    item.work,
                    self.context,
                    self.pool,
                )?;
            }
        }
        let rows = cursor;
        let ids = batch
            .items
            .iter()
            .flat_map(|w| w.tokens.iter().map(|&x| x as i32))
            .collect::<Vec<_>>();
        let pos = items
            .iter()
            .flat_map(|i| (0..i.rows.len()).map(|j| (i.work.start_pos + j) as i32))
            .collect::<Vec<_>>();
        let h = self.t.hidden_size;
        let mut input = self.gpu.zeros::<u16>(rows * h)?;
        let (standalone_ids, standalone_positions);
        let (device_ids, positions) = if let Some(input_ids) = replay {
            (&input_ids.token, &input_ids.position)
        } else {
            ensure!(
                ids.iter().all(|&id| (id as usize) < self.t.vocab_size),
                "invalid Inkling embedding index"
            );
            standalone_ids = self.gpu.upload(&ids)?;
            standalone_positions = self.gpu.upload(&pos)?;
            (&standalone_ids, &standalone_positions)
        };
        if let Some(vocab) = &self.weights.vocabulary {
            vocab.embed.gather(&self.gpu, device_ids, &mut input)?;
        } else {
            self.gpu.gather_device(
                device_ids,
                self.weights.get("model.llm.embed.weight")?.bf()?,
                &mut input,
                h,
            )?;
        }
        let mut run = Pass {
            ops: Ops(&self.gpu),
            t: &self.t,
            w: &self.weights,
            experts: &self.experts,
            cache: &mut self.visits,
            scratch: &mut self.scratch,
            items: &items,
            pos: positions,
            replay,
            rows,
            visit: 0,
            ordered_experts: self.ordered_experts,
        };
        let x = run.norm(&input.into(), "model.llm.embed_norm.weight")?;
        let mut x = x.into_bf()?;
        for item in items.iter().filter(|i| i.work.prefill) {
            let begin = item.work.start_pos;
            let end = begin + item.rows.len();
            for image in self.images.get(&item.work.id).into_iter().flatten() {
                let low = begin.max(image.first);
                let high = end.min(image.first + image.tokens);
                if high <= low {
                    continue;
                }
                let from = (low - image.first) * h;
                let to = (item.rows.start + low - begin) * h;
                let words = (high - low) * h;
                self.gpu.stream.memcpy_dtod(
                    &image.values.slice(from..from + words),
                    &mut x.slice_mut(to..to + words),
                )?;
            }
        }
        let x = x.into();
        #[cfg(test)]
        run.mark("embedding", &x)?;
        let mut saved = Vec::new();
        let (x, saved_start) = run.layers(x, &mut saved, 0..self.t.loop_config.core_start, None)?;
        let prefix = x;
        let core = self.t.loop_config.core_start..self.t.loop_config.core_end;
        let mut x = prefix.clone();
        for pass in 0..self.t.loop_config.num_passes {
            let prev = (pass > 0).then(|| (saved[saved_start + 1..].to_vec(), x.clone()));
            if prev.is_some() {
                x = prefix.clone();
                saved.truncate(saved_start);
            }
            (x, _) = run.layers(x, &mut saved, core.clone(), prev.as_ref())?;
        }
        (x, _) = run.layers(x, &mut saved, core.end..self.t.num_hidden_layers, None)?;
        let final_x = run.blend(&saved, &x, "model.llm.attn_res.output_query", 0)?;
        let final_x = run.norm(&final_x, "model.llm.norm.weight")?;
        #[cfg(test)]
        run.mark("final_norm", &final_x)?;
        let targets = items
            .iter()
            .filter(|i| i.work.logits)
            .flat_map(|i| {
                let start = if Some(i.work.id) == verify {
                    i.rows.start
                } else {
                    i.rows.end - 1
                };
                (start..i.rows.end).map(|row| (i.work.id, row as i32))
            })
            .collect::<Vec<_>>();
        if targets.is_empty() {
            return Ok((targets, None));
        }
        let gathered = if rows == 1 || (replay.is_some() && targets.len() == rows) {
            final_x
        } else {
            let mut selected = self.gpu.zeros::<u16>(targets.len() * h)?;
            self.gpu.gather(
                &targets.iter().map(|&(_, row)| row).collect::<Vec<_>>(),
                final_x.bf()?,
                &mut selected,
                h,
            )?;
            selected.into()
        };
        let scores = if let Some(vocab) = &self.weights.vocabulary {
            vocab
                .head
                .score(&self.gpu, gathered.bf()?, targets.len(), vocab.int8_decode)?
                .into()
        } else {
            run.ops.project(
                &gathered,
                self.weights.get("model.llm.unembed.weight")?,
                (targets.len(), h, self.t.vocab_size),
                true,
                true,
            )?
        };
        Ok((targets, Some(scores)))
    }
}

struct Pass<'a> {
    ops: Ops<'a>,
    t: &'a TextConfig,
    w: &'a Weights,
    experts: &'a [LayerExperts],
    cache: &'a mut [Visit],
    scratch: &'a mut Scratch,
    items: &'a [Item<'a>],
    pos: &'a CudaSlice<i32>,
    replay: Option<&'a DecodeInput>,
    rows: usize,
    visit: usize,
    ordered_experts: bool,
}

impl Pass<'_> {
    #[cfg(test)]
    fn mark(&self, name: &str, value: &Tensor) -> Result<()> {
        geometry_trace::record(self.ops.0, self.visit, self.rows, name, value)
    }

    fn norm(&self, x: &Tensor, weight: &str) -> Result<Tensor> {
        let output = self.ops.norm(
            x,
            Some(self.w.get(weight)?),
            self.t.hidden_size,
            self.t.rms_norm_eps,
        )?;
        #[cfg(test)]
        self.mark(weight, &output)?;
        Ok(output)
    }

    fn blend(&self, saved: &[Tensor], x: &Tensor, query: &str, i: usize) -> Result<Tensor> {
        self.ops
            .state_attention(saved, x, self.w.get(query)?, i, self.t.hidden_size)
    }

    fn linear(
        &self,
        x: &Tensor,
        name: &str,
        input: usize,
        output: usize,
        fp32: bool,
    ) -> Result<Tensor> {
        let projected =
            self.ops
                .project(x, self.w.get(name)?, (self.rows, input, output), true, fp32)?;
        #[cfg(test)]
        self.mark(name, &projected)?;
        Ok(projected)
    }

    fn mix(&self, p: &str, name: &str, x: &Tensor, msg: &Tensor) -> Result<Tensor> {
        let h = self.t.hidden_size;
        let r = self.t.loop_config.gate_rank;
        let n = |t| self.ops.norm(t, None, h, self.t.rms_norm_eps);
        let x2 = self.ops.join(&n(x)?, &n(msg)?, h)?;
        let pre = format!("{p}.controllers.{name}");
        let base = self.linear(&x2, &format!("{pre}.down_weight"), h * 2, r, false)?;
        let forget = self.linear(&base, &format!("{pre}.forget_weight"), r, h, true)?;
        let gain = self.linear(&base, &format!("{pre}.gain_weight"), r, h, true)?;
        self.ops.combine(x, msg, 2, Some((&forget, &gain)), true)
    }

    fn layers(
        &mut self,
        mut x: Tensor,
        saved: &mut Vec<Tensor>,
        layers: Range<usize>,
        previous: Option<&(Vec<Tensor>, Tensor)>,
    ) -> Result<(Tensor, usize)> {
        for i in layers {
            let p = format!("{TEXT}.layers.{i}");
            let before = x.clone();
            #[cfg(test)]
            self.mark("layer_input", &before)?;
            let local = self.t.is_local(i);
            let boundary = i.is_multiple_of(self.t.n_layers_per_attn_res_block);
            // The source table starts at physical layer 1; layer 0 has no input query.
            let name = format!("{TEXT}.attn_res.attn_queries.{}", i.saturating_sub(1));
            let hidden = if i == 0 {
                x.clone()
            } else {
                self.blend(saved, &x, &name, 0)?
            };
            let mut qkv = if i != 0 && !local {
                [
                    hidden,
                    self.blend(saved, &x, &name, 1)?,
                    self.blend(saved, &x, &name, 2)?,
                ]
            } else {
                [hidden.clone(), hidden.clone(), hidden]
            };
            let mut mlp_message = None;
            if let Some((layers, prev)) = previous {
                let l = i - self.t.loop_config.core_start;
                let queries = format!("{TEXT}.middle_cycle_cross_pass_queries");
                let kv = format!("{TEXT}.middle_cycle_cross_pass_kv_queries");
                for (n, (part, index, query)) in [
                    ("attn", 2 * l, &queries),
                    ("k", 2 * l, &kv),
                    ("v", 2 * l + 1, &kv),
                ]
                .into_iter()
                .enumerate()
                {
                    let msg = self.blend(layers, prev, query, index)?;
                    qkv[n] = self.mix(&p, part, &qkv[n], &msg)?;
                }
                mlp_message = Some(self.blend(layers, prev, &queries, 2 * l + 1)?);
            }
            for (n, part) in ["q", "k", "v"].into_iter().enumerate() {
                let suffix = if local {
                    "attn_norm.weight".to_owned()
                } else {
                    format!("{part}_input_norm.weight")
                };
                qkv[n] = self.norm(&qkv[n], &format!("{p}.{suffix}"))?;
            }
            let attn = self
                .attention(i, &p, &qkv)
                .with_context(|| format!("Inkling attention at layer {i}"))?;
            #[cfg(test)]
            self.mark("attention_output", &attn)?;
            let attn = self.ops.convolve(
                &attn,
                self.w.get(&format!("{p}.attn_sconv.weight"))?,
                None,
                &mut self.cache[self.visit].attn,
                positions(self.items),
                self.replay.map(|input| &input.position),
            )?;
            #[cfg(test)]
            self.mark("attention_convolution", &attn)?;
            let residual = if boundary {
                saved.push(before);
                attn
            } else {
                self.ops.combine(&before, &attn, 0, None, true)?
            };
            let mut input = self.blend(
                saved,
                &residual,
                &format!("{TEXT}.attn_res.mlp_queries.{i}"),
                0,
            )?;
            if let Some(message) = mlp_message {
                input = self.mix(&p, "mlp", &input, &message)?;
            }
            input = self.norm(&input, &format!("{p}.mlp_norm.weight"))?;
            let e = self.t.experts();
            let logits = self.linear(
                &input,
                &format!("{p}.mlp.gate.weight"),
                e.hidden,
                e.count,
                true,
            )?;
            let (idx, score) = self.ops.route(
                &logits,
                self.w.get(&format!("{p}.mlp.gate.bias"))?,
                e,
                self.t.route_scale,
            )?;
            let mut result = self.ops.0.zeros::<u16>(self.rows * e.hidden)?;
            self.experts[i].forward(
                self.ops.0,
                input.bf()?,
                &idx,
                &score,
                &mut result,
                &mut self.scratch.experts,
                self.rows,
                self.t.mlp_gate_softcap,
                self.t.mlp_up_softcap,
                self.ordered_experts,
            )?;
            let old_result = result.into();
            #[cfg(test)]
            self.mark("expert_output", &old_result)?;
            let result = self.ops.convolve(
                &old_result,
                self.w.get(&format!("{p}.mlp_sconv.weight"))?,
                None,
                &mut self.cache[self.visit].mlp,
                positions(self.items),
                self.replay.map(|input| &input.position),
            )?;
            x = self.ops.combine(&residual, &result, 0, None, false)?;
            #[cfg(test)]
            self.mark("layer_output", &x)?;
            self.visit += 1;
        }
        Ok((x, saved.len()))
    }

    fn attention(&mut self, layer: usize, p: &str, state: &[Tensor; 3]) -> Result<Tensor> {
        let t = self.t;
        let h = t.hidden_size;
        let (q, k, d) = t.heads(layer);
        let local = t.is_local(layer);
        let alpha = if local { 0. } else { t.log_scaling_alpha };
        let a = format!("{p}.attn");
        let proj = |x, part, out| self.linear(x, &format!("{a}.{part}"), h, out, false);
        let clip = |x, weight, dims, limit, alpha| {
            self.ops.l2_clip(
                x,
                weight,
                dims,
                limit,
                self.pos,
                alpha,
                t.log_scaling_n_floor,
            )
        };
        let query = proj(&state[0], "wq_du.weight", q * d)?;
        let query = clip(
            &query,
            Some(self.w.get(&format!("{a}.q_l2_clip.scale"))?),
            (d, q),
            t.qk_l2_clip_threshold,
            alpha,
        )?;
        #[cfg(test)]
        self.mark("query_after_clip", &query)?;
        let rel = proj(&state[0], "wr_du.weight", q * t.d_rel)?;
        let rel = clip(
            &rel,
            Some(self.w.get(&format!("{a}.rel_l2_clip.scale"))?),
            (t.d_rel, q),
            t.rel_l2_clip_threshold,
            alpha,
        )?;
        let rel = self.ops.project(
            &rel,
            self.w.get(&format!("{a}.rel_logits_proj.proj"))?,
            (self.rows * q, t.d_rel, t.rel_extent),
            false,
            false,
        )?;
        #[cfg(test)]
        self.mark("relative_logits", &rel)?;
        let sinks = proj(&state[0], "attn_sink_proj.weight", q)?;
        let gate = proj(&state[0], "gate_attn.weight", q * d)?;
        let mut key = proj(&state[1], "wk_dv.weight", k * d)?;
        let mut value = proj(&state[2], "wv_dv.weight", k * d)?;
        let (key_w, val_w, dyn_k, dyn_v) = if local {
            (
                format!("{a}.k_sconv.weight"),
                format!("{a}.v_sconv.weight"),
                None,
                None,
            )
        } else {
            let cols = k * t.sconv_kernel_size;
            (
                format!("{a}.k_sconv.static_w"),
                format!("{a}.v_sconv.static_w"),
                Some(proj(&state[1], "k_sconv.weight_proj", cols)?),
                Some(proj(&state[2], "v_sconv.weight_proj", cols)?),
            )
        };
        let cache = &mut self.cache[self.visit];
        key = self.ops.convolve(
            &key,
            self.w.get(&key_w)?,
            dyn_k.as_ref().map(|v| (v, k)),
            &mut cache.key,
            positions(self.items),
            self.replay.map(|input| &input.position),
        )?;
        value = self.ops.convolve(
            &value,
            self.w.get(&val_w)?,
            dyn_v.as_ref().map(|v| (v, k)),
            &mut cache.value,
            positions(self.items),
            self.replay.map(|input| &input.position),
        )?;
        key = clip(&key, None, (d, k), t.qk_l2_clip_threshold, 0.)?;
        value = self.ops.norm(&value, None, d, t.rms_norm_eps)?;
        #[cfg(test)]
        {
            self.mark("key_before_q8", &key)?;
            self.mark("value_before_q8", &value)?;
        }
        let mut output = self.ops.0.zeros::<u16>(self.rows * q * d)?;
        for item in self.items {
            let window =
                local.then_some((t.sliding_window_size, item.slot * t.sliding_window_size));
            self.scratch.q8.forward_with_workspace(
                self.ops.0,
                &mut self.cache[self.visit].kv,
                query.bf()?,
                key.bf()?,
                value.bf()?,
                rel.bf()?,
                sinks.bf()?,
                &mut output,
                item.rows.clone(),
                item.work.start_pos,
                q,
                t.rel_extent,
                window,
                &self.scratch.page_tables[item.slot].device,
                self.replay.map(|input| {
                    let lane = input.key.lanes()[item.rows.start];
                    let splits = if local {
                        lane.local_splits
                    } else {
                        lane.global_splits
                    };
                    (&input.position, splits)
                }),
                Some(&mut self.scratch.experts),
            )?;
        }
        let attended = output.into();
        #[cfg(test)]
        self.mark("q8_attention", &attended)?;
        let gated = self.ops.combine(&attended, &gate, 1, None, false)?;
        self.ops.project(
            &gated,
            self.w.get(&format!("{a}.wo_ud.weight"))?,
            (self.rows, q * d, h),
            true,
            false,
        )
    }
}
