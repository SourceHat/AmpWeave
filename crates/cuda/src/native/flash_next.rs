use super::{Gpu, Ptr, status};
use ampweave_core::flash_next::{NgramLayout, PackedRows};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::ops::Range;

pub mod draft;
pub mod layer;
pub mod pipeline;
pub mod ple;
use super::prompt_lookup;
pub mod qsa;
pub mod residual;
pub mod serving;
mod tail_graph;

unsafe extern "C" {
    fn ampweave_flash_next_expand(
        stream: Ptr,
        rows: *const u16,
        inverse: *const u32,
        bias: *const u16,
        out: *mut u16,
        count: i32,
        width: i32,
        heads: i32,
        bits: i32,
    ) -> i32;
    fn ampweave_softmax_expert_route(
        stream: Ptr,
        logits: *const f32,
        ids: *mut i32,
        scores: *mut f32,
        rows: i32,
        experts: i32,
        top: i32,
    ) -> i32;
    fn ampweave_softmax_expert_route_256x8(
        stream: Ptr,
        logits: *const f32,
        ids: *mut i32,
        scores: *mut f32,
        rows: i32,
    ) -> i32;
}

pub struct ExpertRoutes {
    pub ids: CudaSlice<i32>,
    pub weights: CudaSlice<f32>,
    experts: usize,
    top: usize,
}

impl ExpertRoutes {
    pub fn new(gpu: &Gpu, max_rows: usize, experts: usize, top: usize) -> Result<Self> {
        ensure!(
            (1..=4096).contains(&max_rows)
                && (1..=512).contains(&experts)
                && (1..=16.min(experts)).contains(&top),
            "invalid expert route geometry"
        );
        Ok(Self {
            ids: gpu.zeros(max_rows * top)?,
            weights: gpu.zeros(max_rows * top)?,
            experts,
            top,
        })
    }

    pub fn select(&mut self, gpu: &Gpu, logits: &CudaSlice<f32>, rows: usize) -> Result<()> {
        ensure!(
            rows > 0 && rows <= self.ids.len() / self.top && rows <= logits.len() / self.experts,
            "invalid expert logit span"
        );
        select_softmax(
            gpu,
            logits,
            &mut self.ids,
            &mut self.weights,
            (rows as i32, self.experts as i32, self.top as i32),
        )
    }
}

pub(super) fn select_softmax(
    gpu: &Gpu,
    logits: &CudaSlice<f32>,
    ids: &mut CudaSlice<i32>,
    weights: &mut CudaSlice<f32>,
    (rows, experts, top): (i32, i32, i32),
) -> Result<()> {
    status(
        unsafe {
            let logits = gpu.read(logits).cast();
            let ids = gpu.write(ids).cast();
            let weights = gpu.write(weights).cast();
            if (experts, top) == (256, 8) {
                ampweave_softmax_expert_route_256x8(gpu.raw(), logits, ids, weights, rows)
            } else {
                ampweave_softmax_expert_route(gpu.raw(), logits, ids, weights, rows, experts, top)
            }
        },
        "softmax expert routing",
    )
}

pub struct NgramExpand {
    width: usize,
    heads: usize,
    bits: usize,
    bias: Option<CudaSlice<u16>>,
}

pub(super) struct UploadedRows {
    rows: CudaSlice<u16>,
    inverse: CudaSlice<u32>,
}

impl NgramExpand {
    pub fn new(gpu: &Gpu, layout: &NgramLayout, bias: &[u16]) -> Result<Self> {
        let NgramLayout {
            channels_per_head: width,
            heads,
            bits_per_channel: bits,
            ..
        } = *layout;
        ensure!(
            (16..=4096).contains(&width)
                && (1..=1024).contains(&heads)
                && ((bits == 16 && bias.is_empty())
                    || ((2..=8).contains(&bits) && bias.len() == heads * width)),
            "invalid Flash Next n-gram expansion layout"
        );
        Ok(Self {
            width,
            heads,
            bits,
            bias: (bits != 16).then(|| gpu.upload(bias)).transpose()?,
        })
    }

    /// Expand host-staged rows into FP16, in original token and head order.
    pub fn expand(&self, gpu: &Gpu, packed: &PackedRows) -> Result<CudaSlice<u16>> {
        let staged = self.upload(gpu, packed)?;
        self.expand_tokens(gpu, &staged, 0..packed.inverse.len() / self.heads)
    }

    pub(super) fn upload(&self, gpu: &Gpu, packed: &PackedRows) -> Result<UploadedRows> {
        let stride = if self.bits == 16 {
            self.width
        } else {
            1 + (self.width * self.bits).div_ceil(16)
        };
        let count = packed.inverse.len();
        ensure!(
            count > 0
                && count.is_multiple_of(self.heads)
                && packed.words.len().is_multiple_of(stride)
                && packed
                    .inverse
                    .iter()
                    .all(|&i| (i as usize) < packed.words.len() / stride),
            "invalid Flash Next packed rows"
        );
        Ok(UploadedRows {
            rows: gpu.upload(&packed.words)?,
            inverse: gpu.upload(&packed.inverse)?,
        })
    }

    pub(super) fn expand_tokens(
        &self,
        gpu: &Gpu,
        packed: &UploadedRows,
        tokens: Range<usize>,
    ) -> Result<CudaSlice<u16>> {
        ensure!(
            !tokens.is_empty() && tokens.end <= packed.inverse.len() / self.heads,
            "Flash Next PLE token span outside the packed batch"
        );
        let count = tokens.len() * self.heads;
        let count_i32 = count.try_into()?;
        let len = count
            .checked_mul(self.width)
            .context("Flash Next n-gram output overflow")?;
        let inverse = packed
            .inverse
            .slice(tokens.start * self.heads..tokens.end * self.heads);
        let mut expanded = gpu.zeros(len)?;
        status(
            unsafe {
                ampweave_flash_next_expand(
                    gpu.raw(),
                    gpu.read(&packed.rows).cast(),
                    gpu.read_view(&inverse).cast(),
                    self.bias
                        .as_ref()
                        .map_or(std::ptr::null(), |b| gpu.read(b).cast()),
                    gpu.write(&mut expanded).cast(),
                    count_i32,
                    self.width as i32,
                    self.heads as i32,
                    self.bits as i32,
                )
            },
            "Qwen4 n-gram row expansion",
        )?;
        Ok(expanded)
    }
}
