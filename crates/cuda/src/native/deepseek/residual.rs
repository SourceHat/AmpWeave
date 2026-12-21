use super::{
    Const, Gpu, Ptr, floats,
    projection::{Cast, cast},
    status,
};
use ampweave_core::{deepseek::ResidualLayout, model::WeightArchive};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;
use std::{mem, ptr};

unsafe extern "C" {
    fn ampweave_deepseek_mhc(
        stream: Ptr,
        residual: Const,
        dots: Const,
        base: Const,
        scale: Const,
        post: Ptr,
        combination: Ptr,
        next: Ptr,
        rows: i32,
        streams: i32,
        width: i32,
        iterations: i32,
        gate_eps: f32,
        rms_eps: f32,
    ) -> i32;
    fn ampweave_deepseek_mhc_collapse(
        stream: Ptr,
        residual: Const,
        previous: Const,
        weight: Const,
        out: Ptr,
        rows: i32,
        streams: i32,
        width: i32,
        eps: f32,
    ) -> i32;
    fn ampweave_deepseek_mhc_apply(
        stream: Ptr,
        residual: Ptr,
        branch: Const,
        post: Const,
        combination: Const,
        rows: i32,
        streams: i32,
        width: i32,
    ) -> i32;
}

#[derive(Clone, Copy)]
pub enum ResidualSite {
    Attention(usize),
    FeedForward(usize),
}

pub struct ResidualBatch {
    layout: ResidualLayout,
    rows: usize,
    streams: CudaSlice<u16>,
    previous: Option<CudaSlice<f32>>,
}

impl ResidualBatch {
    pub fn new(
        layout: ResidualLayout,
        rows: usize,
        streams: CudaSlice<u16>,
        previous: Option<CudaSlice<f32>>,
    ) -> Result<Self> {
        ensure!(
            (1..=4096).contains(&rows)
                && streams.len() >= rows * layout.stream_width()
                && previous
                    .as_ref()
                    .is_none_or(|p| p.len() >= rows * layout.streams()),
            "invalid DeepSeek residual batch"
        );
        Ok(Self {
            layout,
            rows,
            streams,
            previous,
        })
    }

    pub fn parts(&self) -> (&CudaSlice<u16>, Option<&CudaSlice<f32>>) {
        (&self.streams, self.previous.as_ref())
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub(super) fn layout(&self) -> ResidualLayout {
        self.layout
    }

    /// Copy the streams and the pending FP32 mixer coefficients together.
    pub fn transfer(&self, source: &Gpu, dest: &Gpu) -> Result<Self> {
        let words =
            source.download_prefix(&self.streams, self.rows * self.layout.stream_width())?;
        let previous = self
            .previous
            .as_ref()
            .map(|p| {
                let words = source.download_prefix(p, self.rows * self.layout.streams())?;
                dest.upload(&words)
            })
            .transpose()?;
        Self::new(self.layout, self.rows, dest.upload(&words)?, previous)
    }

    pub fn transfer_device(&self, dst: &Gpu) -> Result<Self> {
        let words =
            super::mirror::copy_device(dst, &self.streams, self.rows * self.layout.stream_width())?;
        let previous = self
            .previous
            .as_ref()
            .map(|p| super::mirror::copy_device(dst, p, self.rows * self.layout.streams()))
            .transpose()?;
        Self::new(self.layout, self.rows, words, previous)
    }

    pub(super) fn transfer_routed(
        &self,
        source: &Gpu,
        dest: &Gpu,
        link: &ampweave_core::transport::Link,
        host: Option<&mut super::host_relay::HostRelay>,
    ) -> Result<Self> {
        let copied = if link.route().is_peer() {
            self.transfer_device(dest)?
        } else if let Some(relay) = host {
            relay.transfer(dest, self)?
        } else {
            self.transfer(source, dest)?
        };
        self.record_transfer(link);
        Ok(copied)
    }

    pub(super) fn record_transfer(&self, link: &ampweave_core::transport::Link) {
        let bytes = self.rows
            * (self.layout.stream_width() * size_of::<u16>()
                + self
                    .previous
                    .as_ref()
                    .map_or(0, |_| self.layout.streams() * size_of::<f32>()));
        link.record(bytes);
    }

    pub fn stream_values_mut(&mut self) -> &mut CudaSlice<u16> {
        &mut self.streams
    }
}

pub struct ResidualNorm {
    layout: ResidualLayout,
    weight: CudaSlice<f32>,
}

impl ResidualNorm {
    pub fn load(gpu: &Gpu, a: &WeightArchive, layout: ResidualLayout) -> Result<Self> {
        Self::load_named(gpu, a, layout, "norm.weight")
    }

    pub(super) fn load_named(
        gpu: &Gpu,
        a: &WeightArchive,
        layout: ResidualLayout,
        key: &str,
    ) -> Result<Self> {
        Ok(Self {
            layout,
            weight: upload(gpu, a, key, &[layout.hidden()])?,
        })
    }

    pub fn forward(
        &self,
        gpu: &Gpu,
        batch: &ResidualBatch,
        out: &mut CudaSlice<u16>,
    ) -> Result<()> {
        let l = self.layout;
        ensure!(
            batch.layout == l && out.len() >= batch.rows * l.hidden(),
            "invalid DeepSeek collapse spans"
        );
        status(
            unsafe {
                ampweave_deepseek_mhc_collapse(
                    gpu.raw(),
                    gpu.read(&batch.streams),
                    batch.previous.as_ref().map_or(ptr::null(), |p| gpu.read(p)),
                    gpu.read(&self.weight),
                    gpu.write(out),
                    batch.rows.try_into()?,
                    l.streams().try_into()?,
                    l.hidden().try_into()?,
                    l.norm_epsilon(),
                )
            },
            "DeepSeek carried pre-mix and RMSNorm",
        )
    }
}

pub struct ResidualMixer {
    norm: ResidualNorm,
    functions: CudaSlice<f32>,
    base: CudaSlice<f32>,
    scale: CudaSlice<f32>,
}

pub struct ResidualWorkspace {
    layout: ResidualLayout,
    rows: usize,
    input: CudaSlice<f32>,
    dots: CudaSlice<f32>,
    normalized: CudaSlice<u16>,
    post: CudaSlice<f32>,
    combination: CudaSlice<f32>,
    next: CudaSlice<f32>,
    branch: CudaSlice<u16>,
}

pub struct ResidualMix<'a> {
    work: &'a mut ResidualWorkspace,
    batch: &'a mut ResidualBatch,
}

fn upload(gpu: &Gpu, a: &WeightArchive, key: &str, shape: &[usize]) -> Result<CudaSlice<f32>> {
    let weight = floats(a, key, shape)?;
    ensure!(
        weight.iter().all(|v| v.is_finite()),
        "non-finite residual weight: {key}"
    );
    gpu.upload(&weight)
}

impl ResidualWorkspace {
    pub fn new(gpu: &Gpu, layout: ResidualLayout, rows: usize) -> Result<Self> {
        ensure!(
            (1..=4096).contains(&rows),
            "invalid DeepSeek residual workspace size"
        );
        let (s, h) = (layout.streams(), layout.hidden());
        // Each kernel fills the active row span before it is read.
        unsafe {
            Ok(Self {
                layout,
                rows,
                input: gpu.overwritten(rows * layout.stream_width())?,
                dots: gpu.overwritten(rows * layout.gates())?,
                normalized: gpu.overwritten(rows * h)?,
                post: gpu.overwritten(rows * s)?,
                combination: gpu.overwritten(rows * s * s)?,
                next: gpu.overwritten(rows * s)?,
                branch: gpu.overwritten(rows * h)?,
            })
        }
    }
}

impl ResidualMixer {
    pub fn load(
        gpu: &Gpu,
        a: &WeightArchive,
        l: ResidualLayout,
        site: ResidualSite,
    ) -> Result<Self> {
        let (layer, tag) = match site {
            ResidualSite::Attention(i) => (i, "attn"),
            ResidualSite::FeedForward(i) => (i, "ffn"),
        };
        ensure!(layer < l.layers(), "DeepSeek residual layer outside trunk");
        Self::load_named(gpu, a, l, &format!("layers.{layer}"), tag)
    }

    pub(super) fn load_named(
        gpu: &Gpu,
        a: &WeightArchive,
        l: ResidualLayout,
        root: &str,
        tag: &str,
    ) -> Result<Self> {
        let prefix = format!("{root}.hc_{tag}");
        let load = |suffix, dims: &[usize]| upload(gpu, a, &format!("{prefix}_{suffix}"), dims);
        Ok(Self {
            norm: ResidualNorm::load_named(gpu, a, l, &format!("{root}.{tag}_norm.weight"))?,
            functions: load("fn", &[l.gates(), l.stream_width()])?,
            base: load("base", &[l.gates()])?,
            scale: load("scale", &[3])?,
        })
    }

    pub fn prepare<'a>(
        &self,
        gpu: &Gpu,
        work: &'a mut ResidualWorkspace,
        batch: &'a mut ResidualBatch,
    ) -> Result<ResidualMix<'a>> {
        let l = self.norm.layout;
        let rows = batch.rows;
        ensure!(
            work.layout == l && batch.layout == l && rows <= work.rows,
            "incompatible DeepSeek residual workspace"
        );
        cast(
            gpu,
            &batch.streams,
            &mut work.input,
            rows * l.stream_width(),
            Cast::Bf16ToFloat,
        )?;
        // cuBLAS uses a different FP32 reduction for one row. Every proposal
        // must see exactly the mixer coefficients of a target-only decode.
        let (width, gates) = (l.stream_width(), l.gates());
        if (2..=8).contains(&rows) {
            for row in 0..rows {
                gpu.gemm_f32_view(
                    &work.input.slice(row * width..(row + 1) * width),
                    &self.functions,
                    &mut work.dots.slice_mut(row * gates..(row + 1) * gates),
                    (1, width, gates),
                    true,
                )?;
            }
        } else {
            gpu.gemm_f32(
                &work.input,
                &self.functions,
                &mut work.dots,
                (rows, width, gates),
                true,
            )?;
        }
        status(
            unsafe {
                ampweave_deepseek_mhc(
                    gpu.raw(),
                    gpu.read(&work.input),
                    gpu.read(&work.dots),
                    gpu.read(&self.base),
                    gpu.read(&self.scale),
                    gpu.write(&mut work.post),
                    gpu.write(&mut work.combination),
                    gpu.write(&mut work.next),
                    rows.try_into()?,
                    l.streams().try_into()?,
                    l.hidden().try_into()?,
                    l.iterations().try_into()?,
                    l.gate_epsilon(),
                    l.norm_epsilon(),
                )
            },
            "DeepSeek next residual coefficients",
        )?;
        self.norm.forward(gpu, batch, &mut work.normalized)?;
        Ok(ResidualMix { work, batch })
    }
}

impl ResidualMix<'_> {
    pub fn input(&self) -> &CudaSlice<u16> {
        &self.work.normalized
    }

    pub fn commit(self, gpu: &Gpu, branch: &CudaSlice<u16>) -> Result<()> {
        ensure!(
            branch.len() >= self.batch.rows * self.batch.layout.hidden(),
            "invalid DeepSeek branch span"
        );
        self.update(gpu, gpu.read(branch))
    }

    pub fn commit_float(self, gpu: &Gpu, branch: &CudaSlice<f32>) -> Result<()> {
        cast(
            gpu,
            branch,
            &mut self.work.branch,
            self.batch.rows * self.batch.layout.hidden(),
            Cast::FloatToBf16,
        )?;
        let branch = gpu.read(&self.work.branch);
        self.update(gpu, branch)
    }

    fn update(self, gpu: &Gpu, branch: Const) -> Result<()> {
        let (l, rows) = (self.batch.layout, self.batch.rows);
        // Use maximum workspace capacity: the same allocation is swapped back
        // on the next sublayer and can outlive this batch.
        let replacement = self
            .batch
            .previous
            .as_ref()
            .is_none_or(|p| p.len() < self.work.next.len())
            .then(|| unsafe { gpu.overwritten(self.work.next.len()) })
            .transpose()?;
        status(
            unsafe {
                ampweave_deepseek_mhc_apply(
                    gpu.raw(),
                    gpu.write(&mut self.batch.streams),
                    branch,
                    gpu.read(&self.work.post),
                    gpu.read(&self.work.combination),
                    rows.try_into()?,
                    l.streams().try_into()?,
                    l.hidden().try_into()?,
                )
            },
            "DeepSeek BF16 residual update",
        )?;
        if let Some(buffer) = replacement {
            self.batch.previous = Some(buffer);
        }
        mem::swap(self.batch.previous.as_mut().unwrap(), &mut self.work.next);
        Ok(())
    }
}
