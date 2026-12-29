//! Top-k routing and grouped EXL3 expert banks.
use super::{
    super::{
        Const, Gpu, Ptr,
        flash_next::select_softmax,
        inkling::loader::{BLOCK, HalfWords, Stager},
        status,
    },
    layer::{FeedForward, FfnScratch},
    linear::{floats, half_words},
};
use ampweave_core::{
    deepseek::ExpertLayout as DeepSeekExperts,
    exl3::{Codebook, LinearSpec},
    flash_next::ExpertLayout,
    glm5::{Checkpoint, TEXT, TextConfig},
    model::{Dtype, WeightArchive},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaEvent, CudaSlice, CudaStream, CudaViewMut};
use std::{collections::BTreeMap, ptr, sync::Arc};

#[cfg(test)]
mod paired_projection_test;
mod qwen4_int8;
#[cfg(test)]
mod weight_runs_test;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DraftExpertPrecision {
    #[default]
    Original,
    Int8,
    /// Load both representations for numerical comparison.
    Compare,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Shape {
    rows: i32,
    experts: i32,
    hidden: i32,
    intermediate: i32,
    top: i32,
    limit: f32,
}

#[repr(C)]
struct RawBank {
    packed: Const,
    input_scale: Const,
    output_scale: Const,
    tile_words: i32,
    codebook: i32,
}

unsafe extern "C" {
    fn ampweave_qwen4_route_with_shared_gate(
        stream: Ptr,
        input: Const,
        router: Const,
        gate: Const,
        logits: Ptr,
        gate_logit: Ptr,
        rows: i32,
    ) -> i32;
    fn ampweave_qwen4_prefill_route_with_shared_gate(
        stream: Ptr,
        input: Const,
        router: Const,
        gate: Const,
        logits: Ptr,
        gate_logit: Ptr,
        rows: i32,
    ) -> i32;
    pub(in crate::native) fn ampweave_sigmoid_expert_route(
        stream: Ptr,
        logits: Const,
        bias: Const,
        ids: Ptr,
        scores: Ptr,
        rows: i32,
        experts: i32,
        top: i32,
        factor: f32,
    ) -> i32;
    fn ampweave_sqrt_softplus_expert_route(
        stream: Ptr,
        logits: Const,
        bias: Const,
        bias_vl: Const,
        vision: Const,
        ids: Ptr,
        scores: Ptr,
        rows: i32,
        experts: i32,
        top: i32,
        factor: f32,
    ) -> i32;
    fn ampweave_exl3_moe_workspace(shape: *const Shape) -> usize;
    #[cfg(test)]
    fn ampweave_exl3_moe_variant(
        stream: Ptr,
        banks: *const RawBank,
        shape: *const Shape,
        x: Const,
        ids: Const,
        weights: Const,
        shared_gate: Const,
        out: Ptr,
        workspace: Ptr,
        bytes: usize,
        pair_inputs: i32,
    ) -> i32;
    fn ampweave_qwen4_expert_overlap(
        stream: Ptr,
        side: Ptr,
        input_ready: Ptr,
        shared_ready: Ptr,
        banks: *const RawBank,
        shape: *const Shape,
        call: *const SharedOverlapCall,
        pair_inputs: i32,
        pair_mode: i32,
    ) -> i32;
    fn ampweave_exl3_moe_pair_mode(
        stream: Ptr,
        banks: *const RawBank,
        shape: *const Shape,
        x: Const,
        ids: Const,
        weights: Const,
        shared_gate: Const,
        out: Ptr,
        workspace: Ptr,
        bytes: usize,
        pair_inputs: i32,
        pair_short: i32,
    ) -> i32;
    fn ampweave_dense_moe(
        stream: Ptr,
        gate_up: Const,
        down: Const,
        shape: *const Shape,
        x: Const,
        ids: Const,
        weights: Const,
        shared_gate: Const,
        out: Ptr,
        workspace: Ptr,
        bytes: usize,
    ) -> i32;
}

impl Shape {
    fn with_rows(self, rows: usize) -> Result<Self> {
        let shape = Self {
            rows: rows.try_into()?,
            ..self
        };
        ensure!(
            shape.workspace_bytes() > 0,
            "unsupported grouped EXL3 expert geometry"
        );
        Ok(shape)
    }

    fn workspace_bytes(self) -> usize {
        unsafe { ampweave_exl3_moe_workspace(&self) }
    }
}

struct Bank {
    spec: LinearSpec,
    packed: CudaSlice<u16>,
    input_scale: CudaSlice<u16>,
    output_scale: CudaSlice<u16>,
}

const GLM_KEYS: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];
const DEEPSEEK_KEYS: [&str; 3] = ["w1", "w3", "w2"];

#[derive(Clone, Copy)]
enum Field {
    Packed,
    InputScale,
    OutputScale,
}

impl Bank {
    fn reserve(
        gpu: &Gpu,
        archive: &WeightArchive,
        prefix: &str,
        name: &str,
        shape: (usize, usize, usize),
    ) -> Result<Self> {
        let (count, input, output) = shape;
        let key = |i| format!("{prefix}.experts.{i}.{name}");
        let spec = LinearSpec::inspect(archive, &key(0), input, output)?;
        ensure!(
            spec.tile_words == 64
                || (matches!(spec.tile_words, 32 | 48 | 80 | 96 | 112 | 128)
                    && spec.codebook == Codebook::Mul1),
            "unsupported grouped EXL3 codebook or bitrate: {prefix}.{name}"
        );
        for i in 0..count {
            let name = key(i);
            let other = LinearSpec::inspect(archive, &name, input, output)?;
            ensure!(
                other.tile_words == spec.tile_words
                    && other.codebook == spec.codebook
                    && !archive.tensors.contains_key(&format!("{name}.bias")),
                "mixed layout or biased projection in EXL3 expert bank: {name}"
            );
        }
        let words = spec.words().context("EXL3 expert size overflow")?;
        Ok(Self {
            spec,
            // The whole span is filled by the loader before access.
            packed: unsafe { gpu.stream.alloc(count * words)? },
            input_scale: unsafe { gpu.stream.alloc(count * input)? },
            output_scale: unsafe { gpu.stream.alloc(count * output)? },
        })
    }

    fn destination(&mut self, expert: usize, field: Field) -> Result<CudaViewMut<'_, u16>> {
        let (data, len) = match field {
            Field::Packed => (
                &mut self.packed,
                self.spec.words().context("EXL3 expert size overflow")?,
            ),
            Field::InputScale => (&mut self.input_scale, self.spec.input),
            Field::OutputScale => (&mut self.output_scale, self.spec.output),
        };
        Ok(data.slice_mut(expert * len..(expert + 1) * len))
    }

    fn view(&self, gpu: &Gpu) -> RawBank {
        RawBank {
            packed: gpu.read(&self.packed),
            input_scale: gpu.read(&self.input_scale),
            output_scale: gpu.read(&self.output_scale),
            tile_words: self.spec.tile_words as i32,
            codebook: self.spec.codebook as i32,
        }
    }

    fn bytes(&self) -> usize {
        2 * (self.packed.len() + self.input_scale.len() + self.output_scale.len())
    }
}

pub struct RoutedMlp {
    shape: Shape,
    router: CudaSlice<u16>,
    routing: Routing,
    experts: ExpertBank,
    shared: Option<Shared>,
}

enum ExpertBank {
    Fitq(super::super::fitq::Experts),
    Packed(Box<[Bank; 3]>),
    Dense {
        gate_up: CudaSlice<u16>,
        down: CudaSlice<u16>,
    },
    Int8 {
        quantized: qwen4_int8::Bank,
        original: Option<[CudaSlice<u16>; 2]>,
        enabled: bool,
    },
}

impl ExpertBank {
    fn load_qwen4(
        gpu: &Gpu,
        archive: &WeightArchive,
        prefix: &str,
        (e, h, i): (usize, usize, usize),
        precision: DraftExpertPrecision,
    ) -> Result<Self> {
        let gate_up = format!("{prefix}.experts.gate_up_proj");
        let down = format!("{prefix}.experts.down_proj");
        let quantized = (precision != DraftExpertPrecision::Original)
            .then(|| qwen4_int8::Bank::load(gpu, archive, prefix, (e, h, i)))
            .transpose()?;
        if precision == DraftExpertPrecision::Int8 {
            return Ok(Self::Int8 {
                quantized: quantized.context("missing INT8 draft experts")?,
                original: None,
                enabled: true,
            });
        }
        if !archive.tensors.contains_key(&gate_up) && !archive.tensors.contains_key(&down) {
            return Ok(Self::Packed(Box::new(RoutedMlp::banks(
                gpu,
                archive,
                prefix,
                GLM_KEYS,
                (e, h, i),
            )?)));
        }
        let mut stager = Stager::new(gpu)?;
        let mut load = |name: &str, shape: [usize; 3]| -> Result<CudaSlice<u16>> {
            archive.require(name, Dtype::Bf16, &shape)?;
            let mut file = archive.open_tensor(name)?;
            let mut half = HalfWords::new(&mut file, Dtype::Bf16, false);
            // Each span is filled in full before inference.
            let mut out = unsafe { gpu.stream.alloc(shape.iter().product::<usize>())? };
            stager.fill(&mut out.slice_mut(..), &mut half, |_| Ok(()))?;
            Ok(out)
        };
        let gate_up = load(&gate_up, [e, 2 * i, h])?;
        let down = load(&down, [e, h, i])?;
        Ok(match quantized {
            Some(quantized) => Self::Int8 {
                quantized,
                original: Some([gate_up, down]),
                enabled: true,
            },
            None => Self::Dense { gate_up, down },
        })
    }
}

enum Routing {
    Sigmoid {
        correction: CudaSlice<f32>,
        scale: f32,
    },
    SqrtSoftplus {
        correction: CudaSlice<f32>,
        vision_correction: Option<CudaSlice<f32>>,
        scale: f32,
    },
    Softmax,
}

struct Shared {
    ffn: FeedForward,
    gate: Option<CudaSlice<u16>>,
}

struct SharedWorkspace {
    ffn: FfnScratch,
    logits: Option<CudaSlice<f32>>,
}

pub(crate) struct SigmoidExperts {
    pub hidden: usize,
    pub intermediate: usize,
    pub experts: usize,
    pub top: usize,
    pub scale: f32,
    pub limit: f32,
    pub shared_experts: usize,
}

#[repr(C)]
struct SharedOverlapCall {
    input: Const,
    router: Const,
    shared_router: Const,
    matrices: [Const; 3],
    intermediate: [Ptr; 2],
    logits: Ptr,
    shared_gate: Ptr,
    ids: Ptr,
    gains: Ptr,
    output: Ptr,
    scratch: Ptr,
    bytes: usize,
}

struct SharedOverlap {
    stream: Arc<CudaStream>,
    inputs: CudaEvent,
    shared: CudaEvent,
}

impl SharedOverlap {
    fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            stream: gpu.ctx.new_stream()?,
            inputs: gpu.ctx.new_event(None)?,
            shared: gpu.ctx.new_event(None)?,
        })
    }
}

pub struct Workspace {
    rows: usize,
    top: usize,
    last_rows: usize,
    logits: CudaSlice<f32>,
    selected: CudaSlice<i32>,
    weights: CudaSlice<f32>,
    experts: CudaSlice<u8>,
    shared: Option<SharedWorkspace>,
    overlap: Option<SharedOverlap>,
}

impl Workspace {
    pub(in crate::native) fn staging(&mut self) -> &mut CudaSlice<u8> {
        &mut self.experts
    }
}

impl RoutedMlp {
    pub(in crate::native) fn retain_shared(&mut self, gpu: &Gpu, room: &mut usize) -> Result<()> {
        if let Some(shared) = &mut self.shared {
            shared.ffn.retain_bases(gpu, room)?;
        }
        Ok(())
    }

    pub fn load(gpu: &Gpu, pack: &Checkpoint, layer: usize) -> Result<Self> {
        ensure!(
            layer < pack.text.num_hidden_layers && !pack.text.is_dense(layer),
            "expected a routed GLM5 trunk layer"
        );
        Self::load_weights(gpu, &pack.text, &pack.weights, layer)
    }

    pub(super) fn load_weights(
        gpu: &Gpu,
        cfg: &TextConfig,
        a: &WeightArchive,
        layer: usize,
    ) -> Result<Self> {
        ensure!(
            cfg.topk_method == "noaux_tc"
                && cfg.scoring_func == "sigmoid"
                && cfg.norm_topk_prob
                && cfg.n_group.unwrap_or(1) == 1
                && cfg.topk_group.unwrap_or(1) == 1
                && cfg.routed_scaling_factor.is_finite()
                && cfg.routed_scaling_factor > 0.
                && (1..=8).contains(&cfg.n_shared_experts),
            "unsupported GLM5 routed layer configuration"
        );
        Self::load_sigmoid(
            gpu,
            a,
            &format!("{TEXT}{layer}.mlp"),
            SigmoidExperts {
                hidden: cfg.hidden_size,
                intermediate: cfg.moe_intermediate_size,
                experts: cfg.n_routed_experts,
                top: cfg.num_experts_per_tok,
                scale: cfg.routed_scaling_factor,
                limit: cfg.swiglu_limit,
                shared_experts: cfg.n_shared_experts,
            },
        )
    }

    pub(crate) fn load_sigmoid(
        gpu: &Gpu,
        a: &WeightArchive,
        prefix: &str,
        spec: SigmoidExperts,
    ) -> Result<Self> {
        let (e, h, i) = (spec.experts, spec.hidden, spec.intermediate);
        ensure!(
            spec.scale.is_finite() && spec.scale > 0. && spec.shared_experts <= 8,
            "unsupported sigmoid expert scaling"
        );
        let shape = Shape {
            rows: 1,
            experts: e.try_into()?,
            hidden: h.try_into()?,
            intermediate: i.try_into()?,
            top: spec.top.try_into()?,
            limit: spec.limit,
        }
        .with_rows(1)?;
        ensure!(
            !a.tensors.contains_key(&format!("{prefix}.gate.bias")),
            "unexpected expert router projection bias"
        );
        let router = half_words(a, &format!("{prefix}.gate.weight"), &[e, h])?;
        let correction = floats(a, &format!("{prefix}.gate.e_score_correction_bias"), &[e])?;
        ensure!(
            correction.iter().all(|x| x.is_finite()),
            "non-finite expert correction bias"
        );
        let [gate, up, down] = Self::banks(gpu, a, prefix, GLM_KEYS, (e, h, i))?;
        let shared = (spec.shared_experts != 0)
            .then(|| {
                FeedForward::load_weights(
                    gpu,
                    a,
                    &format!("{prefix}.shared_experts"),
                    h,
                    i * spec.shared_experts,
                    spec.limit,
                )
                .map(|ffn| Shared { ffn, gate: None })
            })
            .transpose()?;
        Ok(Self {
            shape,
            router: gpu.upload(&router)?,
            routing: Routing::Sigmoid {
                correction: gpu.upload(&correction)?,
                scale: spec.scale,
            },
            experts: ExpertBank::Packed(Box::new([gate, up, down])),
            shared,
        })
    }

    pub fn load_deepseek(
        gpu: &Gpu,
        a: &WeightArchive,
        layer: usize,
        spec: DeepSeekExperts,
    ) -> Result<Self> {
        ensure!(layer < spec.layers, "DeepSeek expert layer outside trunk");
        Self::load_deepseek_named(gpu, a, &format!("layers.{layer}.ffn"), spec)
    }

    pub(crate) fn load_deepseek_named(
        gpu: &Gpu,
        a: &WeightArchive,
        prefix: &str,
        spec: DeepSeekExperts,
    ) -> Result<Self> {
        let (e, h, i) = (spec.experts, spec.hidden, spec.intermediate);
        let shape = Shape {
            rows: 1,
            experts: e.try_into()?,
            hidden: h.try_into()?,
            intermediate: i.try_into()?,
            top: spec.top.try_into()?,
            limit: spec.limit,
        }
        .with_rows(1)?;
        ensure!(
            spec.scaling.is_finite()
                && spec.scaling > 0.
                && (1..=8).contains(&spec.shared)
                && !a.tensors.contains_key(&format!("{prefix}.gate.tid2eid")),
            "unsupported DeepSeek expert routing"
        );
        let router = half_words(a, &format!("{prefix}.gate.weight"), &[e, h])?;
        let bias = |key: &str| -> Result<CudaSlice<f32>> {
            let values = floats(a, key, &[e])?;
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "non-finite expert correction: {key}"
            );
            gpu.upload(&values)
        };
        let vision_key = format!("{prefix}.gate.bias_vl");
        let routing = Routing::SqrtSoftplus {
            correction: bias(&format!("{prefix}.gate.bias"))?,
            vision_correction: a
                .tensors
                .contains_key(&vision_key)
                .then(|| bias(&vision_key))
                .transpose()?,
            scale: spec.scaling,
        };
        let experts = if a.fitq().is_none() {
            ExpertBank::Packed(Box::new(Self::banks(
                gpu,
                a,
                prefix,
                DEEPSEEK_KEYS,
                (e, h, i),
            )?))
        } else if prefix.starts_with("mtp.") {
            // The FITQ 1214 draft uses individual, exact BF16 w1/w3/w2 matrices.
            // Stream directly into the existing dense expert layout.
            let mut stage = Stager::new(gpu)?;
            let mut gate_up = unsafe { gpu.overwritten::<u16>(e * 2 * h * i)? };
            let mut down = unsafe { gpu.overwritten::<u16>(e * h * i)? };
            for id in 0..e {
                for (part, key) in DEEPSEEK_KEYS.iter().enumerate() {
                    let name = format!("{prefix}.experts.{id}.{key}.weight");
                    let shape = if part == 2 { [h, i] } else { [i, h] };
                    a.require(&name, Dtype::Bf16, &shape)?;
                    let (target, start) = if part == 2 {
                        (&mut down, id * h * i)
                    } else {
                        (&mut gate_up, (2 * id + part) * h * i)
                    };
                    let mut reader = a.open_tensor(&name)?;
                    let mut half = HalfWords::new(&mut reader, Dtype::Bf16, false);
                    stage.fill(
                        &mut target.slice_mut(start..start + h * i),
                        &mut half,
                        |_| Ok(()),
                    )?;
                }
            }
            ExpertBank::Dense { gate_up, down }
        } else {
            ExpertBank::Fitq(super::super::fitq::Experts::load(gpu, a, prefix, e, h, i)?)
        };
        let shared = FeedForward::load_named(
            gpu,
            a,
            &format!("{prefix}.shared_experts"),
            DEEPSEEK_KEYS,
            (h, i * spec.shared),
            spec.limit,
        )?;
        Ok(Self {
            shape,
            router: gpu.upload(&router)?,
            routing,
            experts,
            shared: Some(Shared {
                ffn: shared,
                gate: None,
            }),
        })
    }

    pub fn load_flash_next(
        gpu: &Gpu,
        a: &WeightArchive,
        prefix: &str,
        spec: ExpertLayout,
    ) -> Result<Self> {
        Self::load_flash_next_precision(gpu, a, prefix, spec, DraftExpertPrecision::Original)
    }

    pub(in crate::native) fn load_flash_next_precision(
        gpu: &Gpu,
        a: &WeightArchive,
        prefix: &str,
        spec: ExpertLayout,
        precision: DraftExpertPrecision,
    ) -> Result<Self> {
        let (e, h, i) = (spec.experts, spec.hidden, spec.width);
        let shape = Shape {
            rows: 1,
            experts: e.try_into()?,
            hidden: h.try_into()?,
            intermediate: i.try_into()?,
            top: spec.top.try_into()?,
            limit: 0.,
        }
        .with_rows(1)?;
        let read_gate = |name: &str, rows| -> Result<CudaSlice<u16>> {
            let name = format!("{prefix}.{name}");
            ensure!(
                !a.tensors.contains_key(&format!("{name}.bias")),
                "unexpected Flash Next routing bias"
            );
            let name = format!("{name}.weight");
            gpu.upload(&half_words(a, &name, &[rows, h])?)
        };
        let router = read_gate("gate", e)?;
        let shared_gate = read_gate("shared_expert_gate", 1)?;
        let experts = ExpertBank::load_qwen4(gpu, a, prefix, (e, h, i), precision)?;
        let shared = FeedForward::load_weights(
            gpu,
            a,
            &format!("{prefix}.shared_expert"),
            h,
            spec.shared_width,
            0.,
        )?;
        Ok(Self {
            shape,
            router,
            routing: Routing::Softmax,
            experts,
            shared: Some(Shared {
                ffn: shared,
                gate: Some(shared_gate),
            }),
        })
    }

    fn banks(
        gpu: &Gpu,
        a: &WeightArchive,
        prefix: &str,
        keys: [&str; 3],
        (e, h, i): (usize, usize, usize),
    ) -> Result<[Bank; 3]> {
        let mut stager = Stager::new(gpu)?;
        let mut banks = [
            Bank::reserve(gpu, a, prefix, keys[0], (e, h, i))?,
            Bank::reserve(gpu, a, prefix, keys[1], (e, h, i))?,
            Bank::reserve(gpu, a, prefix, keys[2], (e, i, h))?,
        ];
        let mut spans = BTreeMap::new();
        for expert in 0..e {
            for (bank, name) in keys.into_iter().enumerate() {
                for (suffix, field) in [
                    ("trellis", Field::Packed),
                    ("suh", Field::InputScale),
                    ("svh", Field::OutputScale),
                ] {
                    spans.insert(
                        format!("{prefix}.experts.{expert}.{name}.{suffix}"),
                        (bank, expert, field),
                    );
                }
            }
        }
        let names = spans.keys().map(String::as_str);
        a.visit_tensor_runs(names, BLOCK, 64, |run, bytes, source| {
            if bytes > BLOCK {
                let (bank, expert, field) = spans[run[0].name];
                return stager.fill(&mut banks[bank].destination(expert, field)?, source, |_| {
                    Ok(())
                });
            }
            stager.read_block(source, bytes, |block| {
                for span in run {
                    let (bank, expert, field) = spans[span.name];
                    let mut dest = banks[bank].destination(expert, field)?;
                    ensure!(
                        size_of::<u16>() * dest.len() == span.bytes,
                        "invalid expert upload span"
                    );
                    block.copy(span.offset, &mut dest)?;
                }
                Ok(())
            })
        })?;
        drop(stager);
        Ok(banks)
    }

    pub fn workspace(&self, gpu: &Gpu, rows: usize) -> Result<Workspace> {
        let p = self.shape.with_rows(rows)?;
        let top = p.top as usize;
        Ok(Workspace {
            rows,
            top,
            last_rows: 0,
            logits: gpu.zeros(rows * self.shape.experts as usize)?,
            selected: gpu.zeros(rows * top)?,
            weights: gpu.zeros(rows * top)?,
            experts: gpu.zeros(if matches!(&self.experts, ExpertBank::Int8 { .. }) {
                p.workspace_bytes().max(qwen4_int8::Bank::workspace(p))
            } else if let ExpertBank::Fitq(bank) = &self.experts {
                p.workspace_bytes().max(bank.workspace(rows, top))
            } else {
                p.workspace_bytes()
            })?,
            overlap: None,
            shared: self
                .shared
                .as_ref()
                .map(|s| -> Result<_> {
                    Ok(SharedWorkspace {
                        ffn: s.ffn.workspace(gpu, rows, false)?,
                        logits: s.gate.as_ref().map(|_| gpu.zeros(rows)).transpose()?,
                    })
                })
                .transpose()?,
        })
    }

    pub fn expert_bytes(&self) -> usize {
        match &self.experts {
            ExpertBank::Fitq(bank) => bank.bytes(),
            ExpertBank::Packed(banks) => banks.iter().map(Bank::bytes).sum(),
            ExpertBank::Dense { gate_up, down } => 2 * (gate_up.len() + down.len()),
            ExpertBank::Int8 {
                quantized,
                original,
                ..
            } => {
                quantized.bytes()
                    + original
                        .as_ref()
                        .map_or(0, |b| 2 * (b[0].len() + b[1].len()))
            }
        }
    }

    pub(in crate::native) fn select_draft_int8(&mut self, on: bool) -> Result<()> {
        let ExpertBank::Int8 {
            enabled, original, ..
        } = &mut self.experts
        else {
            ensure!(!on, "INT8 draft experts were not reserved");
            return Ok(());
        };
        ensure!(
            on || original.is_some(),
            "original draft experts were not retained"
        );
        *enabled = on;
        Ok(())
    }

    pub(super) fn projection_need(&self, rows: usize) -> (usize, usize) {
        self.shared
            .as_ref()
            .map_or((1, 1), |s| s.ffn.projection_need(rows, false))
    }

    pub fn forward(
        &self,
        gpu: &Gpu,
        w: &mut Workspace,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        rows: usize,
    ) -> Result<()> {
        self.forward_with_vision(gpu, w, x, out, rows, None)
    }

    fn try_shared_overlap(
        &self,
        gpu: &Gpu,
        w: &mut Workspace,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        p: Shape,
    ) -> Result<bool> {
        if !(p.rows >= 512
            && gpu.use_sm80_qwen4_prefetch
            && gpu.stable_fp16_matmul
            && gpu.use_fp16_wide_prefill
            && gpu.use_fp16_tall_prefill
            && !gpu.use_fp16_partitions
            && matches!(self.routing, Routing::Softmax)
            && (p.hidden, p.intermediate, p.experts, p.top) == (2048, 512, 256, 8)
            && !(49..65).contains(&p.rows))
        {
            return Ok(false);
        }
        let (ExpertBank::Packed(banks), Some(shared), Some(ws)) =
            (&self.experts, &self.shared, w.shared.as_mut())
        else {
            return Ok(false);
        };
        let (Some(shared_router), Some(shared_gate)) = (shared.gate.as_ref(), ws.logits.as_mut())
        else {
            return Ok(false);
        };
        let Some((matrices, intermediate)) = shared.ffn.shared_parts(gpu, &mut ws.ffn) else {
            return Ok(false);
        };
        if w.overlap.is_none() {
            w.overlap = SharedOverlap::new(gpu).ok();
        }
        let Some(side) = w.overlap.as_ref() else {
            return Ok(false);
        };
        let banks = banks.each_ref().map(|b| b.view(gpu));
        let call = SharedOverlapCall {
            input: gpu.read(x),
            router: gpu.read(&self.router),
            shared_router: gpu.read(shared_router),
            matrices,
            intermediate,
            logits: gpu.write(&mut w.logits),
            shared_gate: gpu.write(shared_gate),
            ids: gpu.write(&mut w.selected),
            gains: gpu.write(&mut w.weights),
            output: gpu.write(out),
            bytes: w.experts.len(),
            scratch: gpu.write(&mut w.experts),
        };
        let code = unsafe {
            ampweave_qwen4_expert_overlap(
                gpu.raw(),
                side.stream.cu_stream().cast(),
                side.inputs.cu_event().cast(),
                side.shared.cu_event().cast(),
                banks.as_ptr(),
                &p,
                &call,
                gpu.pair_flash_next_experts.into(),
                gpu.pair_qwen4_expert_mode,
            )
        };
        if code == -1 {
            return Ok(false);
        }
        let result = status(code, "overlap Qwen4 shared and routed experts");
        if result.is_err() {
            // A failed launch may return before the main stream joins the shared expert.
            let _ = side.stream.synchronize();
        }
        result.map(|_| true)
    }

    pub fn forward_with_vision(
        &self,
        gpu: &Gpu,
        w: &mut Workspace,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        vision: Option<&CudaSlice<u8>>,
    ) -> Result<()> {
        let p = self.shape.with_rows(rows)?;
        let (h, e) = (p.hidden as usize, p.experts as usize);
        ensure!(
            rows <= w.rows
                && rows <= x.len().min(out.len()) / h
                && w.top == p.top as usize
                && rows <= w.logits.len() / e
                && w.experts.len() >= p.workspace_bytes(),
            "EXL3 MoE batch exceeds workspace"
        );
        ensure!(
            vision.is_none_or(|v| rows <= v.len())
                && (vision.is_none()
                    || matches!(
                        &self.routing,
                        Routing::SqrtSoftplus {
                            vision_correction: Some(_),
                            ..
                        }
                    )),
            "invalid expert vision mask"
        );
        w.last_rows = 0;
        if vision.is_none() && self.try_shared_overlap(gpu, w, x, out, p)? {
            w.last_rows = rows;
            return Ok(());
        }
        let short_gate = gpu.use_fp16_thin && rows <= 48;
        let prefill_gate = gpu.use_fp16_tall_prefill && rows >= 65;
        let shared_gate_ready = if gpu.use_sm80_qwen4_prefetch
            && gpu.stable_fp16_matmul
            && (short_gate || prefill_gate)
            && (h, e) == (2048, 256)
            && let Some(gate) = self.shared.as_ref().and_then(|s| s.gate.as_ref())
            && let Some(scores) = w.shared.as_mut().and_then(|s| s.logits.as_mut())
        {
            let project = if short_gate {
                ampweave_qwen4_route_with_shared_gate
            } else {
                ampweave_qwen4_prefill_route_with_shared_gate
            };
            status(
                unsafe {
                    project(
                        gpu.raw(),
                        gpu.read(x),
                        gpu.read(&self.router),
                        gpu.read(gate),
                        gpu.write(&mut w.logits),
                        gpu.write(scores),
                        p.rows,
                    )
                },
                "Qwen4 router and shared expert gate",
            )?;
            true
        } else {
            gpu.gemm(x, &self.router, &mut w.logits, (rows, h, e), true, true)?;
            false
        };
        match &self.routing {
            Routing::Sigmoid { correction, scale } => status(
                unsafe {
                    ampweave_sigmoid_expert_route(
                        gpu.raw(),
                        gpu.read(&w.logits),
                        gpu.read(correction),
                        gpu.write(&mut w.selected),
                        gpu.write(&mut w.weights),
                        p.rows,
                        p.experts,
                        p.top,
                        *scale,
                    )
                },
                "sigmoid expert routing",
            )?,
            Routing::SqrtSoftplus {
                correction,
                vision_correction,
                scale,
            } => status(
                unsafe {
                    ampweave_sqrt_softplus_expert_route(
                        gpu.raw(),
                        gpu.read(&w.logits),
                        gpu.read(correction),
                        vision_correction
                            .as_ref()
                            .map_or(ptr::null(), |v| gpu.read(v)),
                        vision.map_or(ptr::null(), |v| gpu.read(v)),
                        gpu.write(&mut w.selected),
                        gpu.write(&mut w.weights),
                        p.rows,
                        p.experts,
                        p.top,
                        *scale,
                    )
                },
                "DeepSeek expert routing",
            )?,
            Routing::Softmax => select_softmax(
                gpu,
                &w.logits,
                &mut w.selected,
                &mut w.weights,
                (p.rows, p.experts, p.top),
            )?,
        }
        let shared_gate = if let Some(shared) = &self.shared {
            let work = w.shared.as_mut().context("missing shared expert scratch")?;
            shared.ffn.forward(gpu, &mut work.ffn, x, out, rows)?;
            if let Some(gate) = &shared.gate {
                let logits = work
                    .logits
                    .as_mut()
                    .context("missing shared gate scratch")?;
                if !shared_gate_ready {
                    gpu.gemm(x, gate, logits, (rows, h, 1), true, true)?;
                }
                gpu.read(logits)
            } else {
                ptr::null()
            }
        } else {
            gpu.stream.memset_zeros(&mut out.slice_mut(..rows * h))?;
            ptr::null()
        };
        if let ExpertBank::Fitq(bank) = &self.experts {
            ensure!(
                shared_gate.is_null(),
                "FITQ shared routing gate not supported"
            );
            bank.forward(
                gpu,
                x,
                &w.selected,
                &w.weights,
                out,
                rows,
                w.top,
                p.limit,
                &mut w.experts,
            )?;
            w.last_rows = rows;
            return Ok(());
        }
        let bytes = w.experts.len();
        status(
            unsafe {
                let (input, ids, weights) =
                    (gpu.read(x), gpu.read(&w.selected), gpu.read(&w.weights));
                let (out, scratch) = (gpu.write(out), gpu.write(&mut w.experts));
                match &self.experts {
                    ExpertBank::Fitq(_) => unreachable!(),
                    ExpertBank::Packed(banks) => {
                        let banks = banks.each_ref().map(|b| b.view(gpu));
                        ampweave_exl3_moe_pair_mode(
                            gpu.raw(),
                            banks.as_ptr(),
                            &p,
                            input,
                            ids,
                            weights,
                            shared_gate,
                            out,
                            scratch,
                            bytes,
                            gpu.pair_flash_next_experts.into(),
                            gpu.pair_qwen4_expert_mode,
                        )
                    }
                    ExpertBank::Dense { gate_up, down } => ampweave_dense_moe(
                        gpu.raw(),
                        gpu.read(gate_up),
                        gpu.read(down),
                        &p,
                        input,
                        ids,
                        weights,
                        shared_gate,
                        out,
                        scratch,
                        bytes,
                    ),
                    ExpertBank::Int8 {
                        quantized,
                        original,
                        enabled,
                    } => {
                        if *enabled {
                            quantized.forward(
                                gpu,
                                &p,
                                input,
                                ids,
                                weights,
                                shared_gate,
                                out,
                                scratch,
                                bytes,
                            )
                        } else {
                            let [gate_up, down] = original
                                .as_ref()
                                .context("missing original draft experts")?;
                            ampweave_dense_moe(
                                gpu.raw(),
                                gpu.read(gate_up),
                                gpu.read(down),
                                &p,
                                input,
                                ids,
                                weights,
                                shared_gate,
                                out,
                                scratch,
                                bytes,
                            )
                        }
                    }
                }
            },
            "grouped expert projections",
        )?;
        w.last_rows = rows;
        Ok(())
    }
}

impl Workspace {
    /// Read back only for the operator parity harness. Serving keeps these on the GPU.
    pub fn inspect_routes(&self, gpu: &Gpu) -> Result<(Vec<i32>, Vec<f32>)> {
        ensure!(self.last_rows > 0, "no completed expert routing");
        let len = self.last_rows * self.top;
        Ok((
            gpu.download_prefix(&self.selected, len)?,
            gpu.download_prefix(&self.weights, len)?,
        ))
    }

    pub(in crate::native) fn inspect_row(&self, gpu: &Gpu, row: usize) -> Result<Vec<i32>> {
        ensure!(row < self.last_rows, "invalid expert observation row");
        let start = row * self.top;
        Ok(gpu
            .stream
            .clone_dtoh(&self.selected.slice(start..start + self.top))?)
    }
}
