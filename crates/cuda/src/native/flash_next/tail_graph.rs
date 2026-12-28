use crate::native::Gpu;
use anyhow::{Context, Result};
use cudarc::driver::{CudaGraph, CudaSlice, sys};
use std::collections::HashMap;

pub(super) const MAX_ROWS: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Scope {
    residual: usize,
    stream: usize,
    features: [bool; 10],
    expert_mode: i32,
}

impl Scope {
    pub(super) fn new(gpu: &Gpu, residual: &CudaSlice<f32>) -> Self {
        Self {
            residual: gpu.read(residual) as usize,
            stream: gpu.raw() as usize,
            features: [
                gpu.use_fp16_prefetch,
                gpu.use_fp16_wide_prefetch,
                gpu.use_fp16_wide_prefill,
                gpu.use_fp16_tall_prefill,
                gpu.use_fp16_thin,
                gpu.use_fp16_partitions,
                gpu.use_packed_fp16,
                gpu.fuse_flash_next_residual,
                gpu.pair_flash_next_experts,
                gpu.stable_bf16_matmul,
            ],
            expert_mode: gpu.pair_qwen4_expert_mode,
        }
    }
}

/// Targets share scratch across layers, but each graph binds its layer's weights.
pub(super) struct Cache {
    scope: Option<Scope>,
    graphs: HashMap<(usize, usize), CudaGraph>,
    min_free: u64,
    no_more_captures: bool,
}

impl Cache {
    pub(super) fn new(min_free: u64) -> Self {
        Self {
            scope: None,
            graphs: HashMap::new(),
            min_free,
            no_more_captures: false,
        }
    }

    pub(super) fn replay(
        &mut self,
        gpu: &Gpu,
        scope: Scope,
        key: (usize, usize),
        record: impl FnOnce() -> Result<()>,
    ) -> Result<bool> {
        if self.scope != Some(scope) {
            self.graphs.clear();
            self.scope = Some(scope);
            self.no_more_captures = false;
        }
        if let Some(graph) = self.graphs.get(&key) {
            graph.launch().context("replay Flash Next expert graph")?;
            return Ok(true);
        }
        if self.no_more_captures {
            return Ok(false);
        }

        // The driver reserves graph storage in chunks during instantiation and upload.
        const CAPTURE_HEADROOM: u64 = 2 << 20;
        if gpu.memory().map_or(true, |(free, _)| {
            (free as u64).saturating_sub(self.min_free) < CAPTURE_HEADROOM
        }) {
            self.no_more_captures = true;
            return Ok(false);
        }
        let stream = &gpu.stream;
        if stream.capture_status()? != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
            return Ok(false);
        }
        if stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .is_err()
        {
            self.no_more_captures = true;
            return Ok(false);
        }
        let emitted = record();
        let captured = stream.end_capture(sys::CUgraphInstantiate_flags(0));
        let (Ok(()), Ok(Some(graph))) = (emitted, captured) else {
            self.no_more_captures = true;
            return Ok(false);
        };
        if graph.upload().is_err()
            || gpu
                .memory()
                .map_or(true, |(free, _)| (free as u64) < self.min_free)
        {
            self.no_more_captures = true;
            return Ok(false);
        }
        graph.launch().context("launch Flash Next expert graph")?;
        self.graphs.insert(key, graph);
        Ok(true)
    }
}
