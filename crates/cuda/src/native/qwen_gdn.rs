use super::{Const, Gpu, Ptr, status};
use ampweave_core::{flash_next::prefix::MAX_STATE_SLOTS, qwen_hybrid::TextConfig};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DeviceRepr};
use std::{ops::Range, ptr};

mod slots;
use slots::Slots;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Call {
    input: *const u16,
    gate: Const,
    a: *const f32,
    b: *const f32,
    conv_weight: Const,
    a_log: *const f32,
    dt_bias: *const f32,
    norm_weight: *const f32,
    conv_state: *mut u16,
    delta_state: *mut f32,
    convolved: *mut u16,
    normalized_qk: *mut f32,
    reduced: *mut u16,
    output: *mut u16,
    conv_checkpoints: *mut u16,
    delta_checkpoints: *mut f32,
    checkpoint_rows: i32,
    rows: i32,
    key_heads: i32,
    value_heads: i32,
    key_dim: i32,
    value_dim: i32,
    conv_taps: i32,
    norm_eps: f32,
    tiled_heads: i32,
    channelwise: i32,
    sigmoid_output: i32,
    beta_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SavedRows {
    input: *mut u16,
    a: *mut f32,
    b: *mut f32,
}

unsafe extern "C" {
    fn ampweave_qwen_gdn(stream: Ptr, call: *const Call) -> i32;
    fn ampweave_qwen_gdn_prefill(stream: Ptr, call: *const Call) -> i32;
    fn ampweave_qwen_gdn_prefill_gates(
        stream: Ptr,
        call: *const Call,
        gates: *mut f32,
        words: usize,
    ) -> i32;
    fn ampweave_qwen_gdn_prefill_gates_sm80(
        stream: Ptr,
        call: *const Call,
        gates: *mut f32,
        words: usize,
    ) -> i32;
    fn ampweave_qwen_gdn_batch(stream: Ptr, calls: *const Call, count: i32) -> i32;
    fn ampweave_qwen_gdn_capture(
        stream: Ptr,
        calls: *const Call,
        count: i32,
        saved: *const SavedRows,
    ) -> i32;
    fn ampweave_kda_prepare_decay(
        stream: Ptr,
        forget: *mut f32,
        log_rate: *const f32,
        bias: *const f32,
        rows: i32,
        heads: i32,
        dim: i32,
        lower_bound: f32,
    ) -> i32;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv_taps: usize,
}

impl From<&TextConfig> for Shape {
    fn from(cfg: &TextConfig) -> Self {
        Self {
            key_heads: cfg.linear_num_key_heads,
            value_heads: cfg.linear_num_value_heads,
            key_dim: cfg.linear_key_head_dim,
            value_dim: cfg.linear_value_head_dim,
            conv_taps: cfg.linear_conv_kernel_dim,
        }
    }
}

impl Shape {
    pub(super) fn workspace_elements(self, rows: usize) -> (usize, usize) {
        (rows * (self.conv() + self.v()), rows * self.qk())
    }

    fn checked(self) -> Result<Self> {
        ensure!(
            self.key_heads > 0
                && (1..=128).contains(&self.value_heads)
                && self.value_heads.is_multiple_of(self.key_heads)
                && matches!(self.key_dim, 64 | 128)
                && matches!(self.value_dim, 64 | 128)
                && (2..=8).contains(&self.conv_taps),
            "invalid gated delta geometry"
        );
        Ok(self)
    }

    fn qk(self) -> usize {
        2 * self.key_heads * self.key_dim
    }

    fn v(self) -> usize {
        self.value_heads * self.value_dim
    }

    fn conv(self) -> usize {
        self.qk() + self.v()
    }

    fn conv_state(self) -> usize {
        self.conv() * (self.conv_taps - 1)
    }

    fn delta_state(self) -> usize {
        self.v() * self.key_dim
    }
}

enum Conv {
    Bf16(CudaSlice<u16>),
    F32(CudaSlice<f32>),
}

#[derive(Clone, Copy)]
pub(super) struct Kda {
    pub lower_bound: Option<f32>,
    pub beta_scale: f32,
}

pub struct Weights {
    shape: Shape,
    conv: Conv,
    a_log: CudaSlice<f32>,
    dt_bias: CudaSlice<f32>,
    norm: CudaSlice<f32>,
    eps: f32,
    tiled_heads: bool,
    sigmoid_output: bool,
    kda: Option<Kda>,
}

impl Weights {
    pub fn upload(
        gpu: &Gpu,
        shape: Shape,
        conv_bf16: &[u16],
        a_log: &[f32],
        dt_bias: &[f32],
        norm: &[f32],
        eps: f32,
    ) -> Result<Self> {
        let shape = shape.checked()?;
        ensure!(
            conv_bf16.len() == shape.conv() * shape.conv_taps
                && a_log.len() == shape.value_heads
                && dt_bias.len() == shape.value_heads
                && norm.len() == shape.value_dim
                && eps.is_finite()
                && eps > 0.0,
            "invalid gated delta coefficients"
        );
        Ok(Self {
            shape,
            conv: Conv::Bf16(gpu.upload(conv_bf16)?),
            a_log: gpu.upload(a_log)?,
            dt_bias: gpu.upload(dt_bias)?,
            norm: gpu.upload(norm)?,
            eps,
            tiled_heads: false,
            sigmoid_output: false,
            kda: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn upload_kda(
        gpu: &Gpu,
        shape: Shape,
        conv: &[f32],
        a_log: &[f32],
        dt_bias: &[f32],
        norm: &[f32],
        eps: f32,
        kda: Kda,
    ) -> Result<Self> {
        let shape = shape.checked()?;
        ensure!(
            shape.key_heads == shape.value_heads
                && shape.key_dim == shape.value_dim
                && conv.len() == shape.conv() * shape.conv_taps
                && a_log.len() == shape.value_heads
                && dt_bias.len() == shape.value_heads * shape.key_dim
                && norm.len() == shape.value_dim
                && eps.is_finite()
                && eps > 0.
                && kda.beta_scale.is_finite()
                && kda.beta_scale > 0.
                && kda.lower_bound.is_none_or(|v| v.is_finite() && v < 0.)
                && conv
                    .iter()
                    .chain(a_log)
                    .chain(dt_bias)
                    .chain(norm)
                    .all(|v| v.is_finite())
                && a_log.iter().all(|v| v.exp().is_finite()),
            "invalid KDA coefficients"
        );
        Ok(Self {
            shape,
            conv: Conv::F32(gpu.upload(conv)?),
            a_log: gpu.upload(a_log)?,
            dt_bias: gpu.upload(dt_bias)?,
            norm: gpu.upload(norm)?,
            eps,
            tiled_heads: false,
            sigmoid_output: true,
            kda: Some(kda),
        })
    }

    pub(super) fn with_tiled_heads(mut self) -> Self {
        self.tiled_heads = true;
        self
    }

    /// Flash Next gates the recurrent output with sigmoid rather than SiLU.
    pub fn with_sigmoid_output(mut self) -> Self {
        self.sigmoid_output = true;
        self
    }
}

pub struct State {
    slots: Slots,
    shape: Shape,
    conv: CudaSlice<u16>,
    delta: CudaSlice<f32>,
}

impl State {
    pub(super) fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub fn new(gpu: &Gpu, shape: Shape, slots: usize) -> Result<Self> {
        let shape = shape.checked()?;
        ensure!((1..=128).contains(&slots), "invalid gated delta slot count");
        Ok(Self {
            slots: Slots::new(slots),
            shape,
            conv: gpu.zeros(shape.conv_state() * slots)?,
            delta: gpu.zeros(shape.delta_state() * slots)?,
        })
    }

    pub fn reset(&mut self, gpu: &Gpu, slot: usize) -> Result<()> {
        let slot = self
            .slots
            .get(slot)
            .context("gated delta slot outside state pool")?;
        let a = self.shape.conv_state();
        let b = self.shape.delta_state();
        gpu.stream
            .memset_zeros(&mut self.conv.slice_mut(slot * a..(slot + 1) * a))?;
        gpu.stream
            .memset_zeros(&mut self.delta.slice_mut(slot * b..(slot + 1) * b))?;
        Ok(())
    }

    pub fn copy_slot(&mut self, gpu: &Gpu, from: usize, to: usize) -> Result<()> {
        let from = self
            .slots
            .get(from)
            .context("gated delta source outside state pool")?;
        let to = self
            .slots
            .get(to)
            .context("gated delta destination outside state pool")?;
        if from != to {
            copy_slot(gpu, &mut self.conv, self.shape.conv_state(), from, to)?;
            copy_slot(gpu, &mut self.delta, self.shape.delta_state(), from, to)?;
        }
        Ok(())
    }

    pub(super) fn swap_slots(&mut self, a: usize, b: usize) -> Result<()> {
        ensure!(self.slots.swap(a, b), "gated delta slot outside state pool");
        Ok(())
    }
}

fn copy_slot<T: DeviceRepr>(
    gpu: &Gpu,
    state: &mut CudaSlice<T>,
    words: usize,
    from: usize,
    to: usize,
) -> Result<()> {
    let (a, b) = (from * words, to * words);
    let (mut left, mut right) = state.split_at_mut(a.max(b));
    if from < to {
        gpu.stream
            .memcpy_dtod(&left.slice(a..a + words), &mut right.slice_mut(..words))?;
    } else {
        gpu.stream
            .memcpy_dtod(&right.slice(..words), &mut left.slice_mut(b..b + words))?;
    }
    Ok(())
}

pub struct Scratch {
    shape: Shape,
    rows: usize,
    convolved: CudaSlice<u16>,
    normalized: CudaSlice<f32>,
    reduced: CudaSlice<u16>,
    prompt_gates: Option<CudaSlice<f32>>,
    paired_prompt_values: bool,
}

#[derive(Clone, Copy)]
pub struct Inputs<'a> {
    pub qkv: &'a CudaSlice<u16>,
    pub z: &'a CudaSlice<u16>,
    pub a: &'a CudaSlice<f32>,
    pub b: &'a CudaSlice<f32>,
}

pub(super) const SHORT_LANES: usize = 8;
pub(super) const SHORT_ROWS: usize = 5;

pub(super) fn short_groups<T>(mut lanes: &[T]) -> impl Iterator<Item = &[T]> {
    std::iter::from_fn(move || {
        if lanes.is_empty() {
            return None;
        }
        // A lone tail cannot use the grouped launch.
        let count = if lanes.len() == SHORT_LANES + 1 {
            SHORT_LANES - 1
        } else {
            lanes.len().min(SHORT_LANES)
        };
        let (group, rest) = lanes.split_at(count);
        lanes = rest;
        Some(group)
    })
}

#[derive(Clone, Copy, Default)]
pub(super) struct ShortLane {
    pub slot: usize,
    pub first: usize,
    pub count: usize,
    pub checkpoint: Option<usize>,
}

#[cfg(test)]
mod rewind_test;

pub struct RewindRows {
    shape: Shape,
    steps: usize,
    valid: Vec<usize>,
    qkv: CudaSlice<u16>,
    a: CudaSlice<f32>,
    b: CudaSlice<f32>,
}

impl RewindRows {
    pub(super) fn bytes(shape: Shape, slots: usize, steps: usize) -> usize {
        (2 * shape.conv() + 8 * shape.value_heads) * slots * steps
    }

    pub fn new(gpu: &Gpu, shape: Shape, slots: usize, steps: usize) -> Result<Self> {
        let shape = shape.checked()?;
        ensure!(
            (1..=MAX_STATE_SLOTS).contains(&slots) && (1..=31).contains(&steps),
            "invalid GDN rewind geometry"
        );
        let rows = slots * steps;
        Ok(Self {
            shape,
            steps,
            valid: vec![0; slots],
            qkv: gpu.zeros(shape.conv() * rows)?,
            a: gpu.zeros(shape.value_heads * rows)?,
            b: gpu.zeros(shape.value_heads * rows)?,
        })
    }

    fn destination(&mut self, gpu: &Gpu, slot: usize, rows: usize) -> SavedRows {
        if rows == 0 {
            return SavedRows::default();
        }
        debug_assert!(slot < self.valid.len() && rows <= self.steps);
        let first = slot * self.steps;
        let s = self.shape;
        SavedRows {
            input: gpu
                .write(&mut self.qkv)
                .cast::<u16>()
                .wrapping_add(first * s.conv()),
            a: gpu
                .write(&mut self.a)
                .cast::<f32>()
                .wrapping_add(first * s.value_heads),
            b: gpu
                .write(&mut self.b)
                .cast::<f32>()
                .wrapping_add(first * s.value_heads),
        }
    }

    pub(super) fn advance_batch(
        &self,
        gpu: &Gpu,
        scratch: &mut Scratch,
        weight: &Weights,
        state: &mut State,
        lanes: &[(usize, usize)],
    ) -> Result<()> {
        ensure!(
            (2..=SHORT_LANES).contains(&lanes.len()) && self.shape == scratch.shape,
            "invalid batched GDN rewind"
        );
        let mut occupied = 0u64;
        let mut scratch_start = 0;
        let mut calls = [Call::default(); SHORT_LANES];
        for (call, &(slot, accepted)) in calls.iter_mut().zip(lanes) {
            ensure!(
                slot < self.valid.len()
                    && (1..=self.valid[slot]).contains(&accepted)
                    && occupied & (1 << slot) == 0,
                "invalid batched GDN rewind lane"
            );
            occupied |= 1 << slot;
            let first = slot * self.steps;
            *call = scratch.build_call(
                gpu,
                weight,
                state,
                slot,
                first..first + accepted,
                &self.qkv,
                Gate::Scalar(None, &self.a),
                &self.b,
                None,
                None,
                scratch_start,
            )?;
            scratch_start += accepted;
        }
        status(
            unsafe { ampweave_qwen_gdn_batch(gpu.raw(), calls.as_ptr(), lanes.len() as i32) },
            "batched Qwen gated delta rewind",
        )
    }

    pub fn advance(
        &self,
        gpu: &Gpu,
        scratch: &mut Scratch,
        weight: &Weights,
        state: &mut State,
        slot: usize,
        accepted: usize,
    ) -> Result<()> {
        ensure!(
            self.shape == scratch.shape
                && slot < self.valid.len()
                && (1..=self.valid[slot]).contains(&accepted),
            "invalid GDN rewind step"
        );
        let base = slot * self.steps;
        scratch.run(
            gpu,
            weight,
            state,
            slot,
            base..base + accepted,
            &self.qkv,
            Gate::Scalar(None, &self.a),
            &self.b,
            None,
            None,
        )
    }
}

pub(super) struct KdaInputs<'a> {
    pub qkv: &'a CudaSlice<u16>,
    pub output_gate: &'a CudaSlice<f32>,
    pub forget: &'a mut CudaSlice<f32>,
    pub beta: &'a CudaSlice<f32>,
}

enum Gate<'a> {
    Scalar(Option<&'a CudaSlice<u16>>, &'a CudaSlice<f32>),
    Kda(&'a CudaSlice<f32>, &'a mut CudaSlice<f32>),
}

impl Scratch {
    pub fn new(gpu: &Gpu, shape: Shape, rows: usize) -> Result<Self> {
        Self::with_prompt_gates(gpu, shape, rows, false)
    }

    pub(super) fn prompt_gate_words(rows: usize, value_heads: usize) -> usize {
        if rows >= 64 {
            2 * rows * value_heads
        } else {
            0
        }
    }

    pub(super) fn with_prompt_gates(
        gpu: &Gpu,
        shape: Shape,
        rows: usize,
        prepare: bool,
    ) -> Result<Self> {
        let shape = shape.checked()?;
        ensure!(
            (1..=65535).contains(&rows),
            "invalid gated delta workspace rows"
        );
        let words = Self::prompt_gate_words(rows, shape.value_heads);
        Ok(Self {
            shape,
            rows,
            convolved: gpu.zeros(shape.conv() * rows)?,
            normalized: gpu.zeros(shape.qk() * rows)?,
            reduced: gpu.zeros(shape.v() * rows)?,
            prompt_gates: (prepare && words != 0)
                .then(|| gpu.zeros(words))
                .transpose()?,
            paired_prompt_values: prepare
                && rows >= 128
                && gpu.compute_capability().is_ok_and(|cc| cc == (8, 0)),
        })
    }

    /// If requested, save the state after each row except the last, which stays in `slot`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        gpu: &Gpu,
        weight: &Weights,
        state: &mut State,
        slot: usize,
        rows: Range<usize>,
        inputs: Inputs<'_>,
        output: &mut CudaSlice<u16>,
        checkpoint_start: Option<usize>,
    ) -> Result<()> {
        let checkpoints = checkpoint_start.map(|start| (start, rows.len().saturating_sub(1)));
        self.run(
            gpu,
            weight,
            state,
            slot,
            rows,
            inputs.qkv,
            Gate::Scalar(Some(inputs.z), inputs.a),
            inputs.b,
            Some(output),
            checkpoints,
        )
    }

    /// Save just the state after the known input. Keep the later verified
    /// rows' inputs for recurrent-only replay if the accepted prefix is longer.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_rewind(
        &mut self,
        gpu: &Gpu,
        weight: &Weights,
        state: &mut State,
        slot: usize,
        rows: Range<usize>,
        inputs: Inputs<'_>,
        output: &mut CudaSlice<u16>,
        checkpoint: usize,
        mut replay: Option<&mut RewindRows>,
    ) -> Result<()> {
        self.validate_rewind(replay.as_deref(), slot, rows.len())?;
        let later = rows.len().saturating_sub(2);
        let call = self.build_call(
            gpu,
            weight,
            state,
            slot,
            rows,
            inputs.qkv,
            Gate::Scalar(Some(inputs.z), inputs.a),
            inputs.b,
            Some(output),
            Some((checkpoint, 1)),
            0,
        )?;
        let saved = replay
            .as_deref_mut()
            .map_or_else(SavedRows::default, |r| r.destination(gpu, slot, later));
        status(
            unsafe {
                if saved.input.is_null() {
                    ampweave_qwen_gdn(gpu.raw(), &call)
                } else {
                    ampweave_qwen_gdn_capture(gpu.raw(), &call, 1, &saved)
                }
            },
            "Qwen gated delta verification",
        )?;
        if let Some(replay) = replay {
            replay.valid[slot] = later;
        }
        Ok(())
    }

    fn validate_rewind(
        &self,
        replay: Option<&RewindRows>,
        slot: usize,
        count: usize,
    ) -> Result<()> {
        ensure!(
            replay.map_or(count <= 2, |r| {
                r.shape == self.shape && slot < r.valid.len() && count.saturating_sub(2) <= r.steps
            }),
            "invalid GDN rewind buffer"
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_short_batch(
        &mut self,
        gpu: &Gpu,
        weight: &Weights,
        state: &mut State,
        inputs: Inputs<'_>,
        output: &mut CudaSlice<u16>,
        lanes: &[ShortLane],
        mut replay: Option<&mut RewindRows>,
    ) -> Result<()> {
        ensure!(
            (2..=SHORT_LANES).contains(&lanes.len()) && weight.kda.is_none(),
            "invalid grouped gated delta batch"
        );
        let capacity = state.capacity();
        let mut occupied = 0u128;
        let mut own = |slot: usize| -> Result<()> {
            ensure!(
                slot < capacity,
                "grouped gated delta slot outside state pool"
            );
            let bit = 1u128 << slot;
            ensure!(occupied & bit == 0, "grouped gated delta slots overlap");
            occupied |= bit;
            Ok(())
        };
        let mut calls = [Call::default(); SHORT_LANES];
        let mut saved = [SavedRows::default(); SHORT_LANES];
        let mut previous_end = 0;
        for ((call, dst), lane) in calls.iter_mut().zip(&mut saved).zip(lanes) {
            ensure!(
                lane.first >= previous_end && (1..=SHORT_ROWS).contains(&lane.count),
                "invalid grouped gated delta rows"
            );
            own(lane.slot)?;
            if let Some(slot) = lane.checkpoint {
                own(slot)?;
                self.validate_rewind(replay.as_deref(), lane.slot, lane.count)?;
                if let Some(replay) = replay.as_deref_mut() {
                    *dst = replay.destination(gpu, lane.slot, lane.count.saturating_sub(2));
                }
            }
            let end = lane
                .first
                .checked_add(lane.count)
                .context("grouped rows overflow")?;
            *call = self.build_call(
                gpu,
                weight,
                state,
                lane.slot,
                lane.first..end,
                inputs.qkv,
                Gate::Scalar(Some(inputs.z), inputs.a),
                inputs.b,
                Some(&mut *output),
                lane.checkpoint.map(|slot| (slot, 1)),
                lane.first,
            )?;
            previous_end = end;
        }
        let count = lanes.len().try_into()?;
        status(
            unsafe {
                if saved.iter().all(|d| d.input.is_null()) {
                    ampweave_qwen_gdn_batch(gpu.raw(), calls.as_ptr(), count)
                } else {
                    ampweave_qwen_gdn_capture(gpu.raw(), calls.as_ptr(), count, saved.as_ptr())
                }
            },
            "grouped Qwen gated delta scan",
        )?;
        if let Some(replay) = replay {
            for lane in lanes.iter().filter(|lane| lane.checkpoint.is_some()) {
                replay.valid[lane.slot] = lane.count.saturating_sub(2);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_prefill(
        &mut self,
        gpu: &Gpu,
        weight: &Weights,
        state: &mut State,
        slot: usize,
        rows: Range<usize>,
        inputs: Inputs<'_>,
        output: &mut CudaSlice<u16>,
    ) -> Result<()> {
        let call = self.build_call(
            gpu,
            weight,
            state,
            slot,
            rows,
            inputs.qkv,
            Gate::Scalar(Some(inputs.z), inputs.a),
            inputs.b,
            Some(output),
            None,
            0,
        )?;
        let result = if let Some(gates) = &mut self.prompt_gates {
            let words = gates.len();
            let scratch = gpu.write(gates).cast::<f32>();
            let scan = if self.paired_prompt_values {
                ampweave_qwen_gdn_prefill_gates_sm80
            } else {
                ampweave_qwen_gdn_prefill_gates
            };
            unsafe { scan(gpu.raw(), &call, scratch, words) }
        } else {
            unsafe { ampweave_qwen_gdn_prefill(gpu.raw(), &call) }
        };
        status(result, "Qwen gated delta prompt scan")
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_kda(
        &mut self,
        gpu: &Gpu,
        weight: &Weights,
        state: &mut State,
        slot: usize,
        rows: Range<usize>,
        inputs: KdaInputs<'_>,
        output: &mut CudaSlice<u16>,
        checkpoint_start: Option<usize>,
    ) -> Result<()> {
        let checkpoints = checkpoint_start.map(|start| (start, rows.len().saturating_sub(1)));
        self.run(
            gpu,
            weight,
            state,
            slot,
            rows,
            inputs.qkv,
            Gate::Kda(inputs.output_gate, inputs.forget),
            inputs.beta,
            Some(output),
            checkpoints,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        gpu: &Gpu,
        weight: &Weights,
        state: &mut State,
        slot: usize,
        rows: Range<usize>,
        qkv: &CudaSlice<u16>,
        gate: Gate<'_>,
        beta: &CudaSlice<f32>,
        output: Option<&mut CudaSlice<u16>>,
        checkpoints: Option<(usize, usize)>,
    ) -> Result<()> {
        let call = self.build_call(
            gpu,
            weight,
            state,
            slot,
            rows,
            qkv,
            gate,
            beta,
            output,
            checkpoints,
            0,
        )?;
        status(
            unsafe { ampweave_qwen_gdn(gpu.raw(), &call) },
            "Qwen gated delta scan",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_call(
        &mut self,
        gpu: &Gpu,
        weight: &Weights,
        state: &mut State,
        slot: usize,
        rows: Range<usize>,
        qkv: &CudaSlice<u16>,
        gate: Gate<'_>,
        beta: &CudaSlice<f32>,
        output: Option<&mut CudaSlice<u16>>,
        checkpoints: Option<(usize, usize)>,
        scratch_start: usize,
    ) -> Result<Call> {
        let s = self.shape;
        let physical = state
            .slots
            .get(slot)
            .context("gated delta slot outside state pool")?;
        ensure!(
            weight.shape == s
                && state.shape == s
                && !rows.is_empty()
                && scratch_start
                    .checked_add(rows.len())
                    .is_some_and(|end| end <= self.rows)
                && rows.end <= qkv.len() / s.conv()
                && output
                    .as_ref()
                    .is_none_or(|out| rows.end <= out.len() / s.v())
                && rows.end <= beta.len() / s.value_heads,
            "invalid gated delta call spans"
        );
        let checkpoints = if let Some((start, count)) = checkpoints {
            ensure!(
                (1..rows.len()).contains(&count)
                    && start
                        .checked_add(count)
                        .is_some_and(|end| !(start..end).contains(&slot)),
                "invalid gated delta checkpoint span"
            );
            let first = state
                .slots
                .contiguous(start, count)
                .context("gated delta checkpoints are not contiguous")?;
            Some((first, count))
        } else {
            None
        };
        let word = |ptr: Ptr, offset| ptr.cast::<u16>().wrapping_add(offset);
        let gate_offset = rows.start * s.value_heads;
        let (gate, decay, scale) = match (gate, weight.kda) {
            (Gate::Scalar(z, a), None) => {
                ensure!(
                    z.is_some() == output.is_some()
                        && z.is_none_or(|z| rows.end <= z.len() / s.v())
                        && rows.end <= a.len() / s.value_heads,
                    "invalid scalar gate spans"
                );
                (
                    z.map_or(ptr::null(), |z| {
                        gpu.read(z)
                            .cast::<u16>()
                            .wrapping_add(rows.start * s.v())
                            .cast()
                    }),
                    gpu.read(a).cast::<f32>().wrapping_add(gate_offset),
                    1.,
                )
            }
            (Gate::Kda(z, f), Some(kda)) => {
                ensure!(
                    rows.end <= z.len().min(f.len()) / s.v(),
                    "invalid KDA gate spans"
                );
                let offset = rows.start * s.v();
                status(
                    unsafe {
                        ampweave_kda_prepare_decay(
                            gpu.raw(),
                            gpu.write(f).cast::<f32>().wrapping_add(offset),
                            gpu.read(&weight.a_log).cast(),
                            gpu.read(&weight.dt_bias).cast(),
                            rows.len().try_into()?,
                            s.value_heads.try_into()?,
                            s.key_dim.try_into()?,
                            kda.lower_bound.unwrap_or(0.),
                        )
                    },
                    "KDA per-channel decay",
                )?;
                (
                    gpu.read(z).cast::<f32>().wrapping_add(offset).cast(),
                    gpu.read(f).cast::<f32>().wrapping_add(offset),
                    kda.beta_scale,
                )
            }
            _ => anyhow::bail!("gated delta input and weight modes differ"),
        };
        let conv = gpu.write(&mut state.conv).cast::<u16>();
        let delta = gpu.write(&mut state.delta).cast::<f32>();
        Ok(Call {
            input: gpu
                .read(qkv)
                .cast::<u16>()
                .wrapping_add(rows.start * s.conv()),
            gate,
            a: decay,
            b: gpu.read(beta).cast::<f32>().wrapping_add(gate_offset),
            conv_weight: match &weight.conv {
                Conv::Bf16(w) => gpu.read(w),
                Conv::F32(w) => gpu.read(w),
            },
            a_log: gpu.read(&weight.a_log).cast(),
            dt_bias: gpu.read(&weight.dt_bias).cast(),
            norm_weight: gpu.read(&weight.norm).cast(),
            conv_state: conv.wrapping_add(physical * s.conv_state()),
            delta_state: delta.wrapping_add(physical * s.delta_state()),
            convolved: word(gpu.write(&mut self.convolved), scratch_start * s.conv()),
            normalized_qk: gpu
                .write(&mut self.normalized)
                .cast::<f32>()
                .wrapping_add(scratch_start * s.qk()),
            reduced: word(gpu.write(&mut self.reduced), scratch_start * s.v()),
            output: output.map_or(ptr::null_mut(), |out| {
                word(gpu.write(out), rows.start * s.v())
            }),
            conv_checkpoints: checkpoints.map_or(ptr::null_mut(), |(i, _)| {
                conv.wrapping_add(i * s.conv_state())
            }),
            delta_checkpoints: checkpoints.map_or(ptr::null_mut(), |(i, _)| {
                delta.wrapping_add(i * s.delta_state())
            }),
            checkpoint_rows: checkpoints.map_or(0, |(_, count)| count as i32),
            rows: rows.len().try_into()?,
            key_heads: s.key_heads.try_into()?,
            value_heads: s.value_heads.try_into()?,
            key_dim: s.key_dim.try_into()?,
            value_dim: s.value_dim.try_into()?,
            conv_taps: s.conv_taps.try_into()?,
            norm_eps: weight.eps,
            tiled_heads: i32::from(weight.tiled_heads),
            channelwise: i32::from(weight.kda.is_some()),
            sigmoid_output: i32::from(weight.sigmoid_output),
            beta_scale: scale,
        })
    }
}
