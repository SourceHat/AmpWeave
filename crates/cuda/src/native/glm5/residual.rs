//! FP32 manifold-constrained residual streams.
use super::{
    super::{Const, Gpu, Ptr, status},
    linear::floats,
};
use ampweave_core::glm5::{Checkpoint, TEXT};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;

unsafe extern "C" {
    fn ampweave_glm5_mix(
        stream: Ptr,
        x: Const,
        dots: Const,
        base: Const,
        scale: Const,
        post: Ptr,
        comb: Ptr,
        out: Ptr,
        rows: i32,
        streams: i32,
        width: i32,
        iterations: i32,
        eps: f32,
        rms: f32,
    ) -> i32;
    fn ampweave_glm5_residual(
        stream: Ptr,
        x: Ptr,
        y: Const,
        post: Const,
        comb: Const,
        rows: i32,
        streams: i32,
        width: i32,
    ) -> i32;
    fn ampweave_glm5_mean(
        stream: Ptr,
        x: Const,
        out: Ptr,
        rows: i32,
        streams: i32,
        width: i32,
    ) -> i32;
}

pub(super) struct Mixer {
    hidden: usize,
    streams: usize,
    iterations: usize,
    eps: f32,
    rms: f32,
    functions: CudaSlice<f32>,
    base: CudaSlice<f32>,
    scale: CudaSlice<f32>,
}

pub(super) struct Scratch {
    dots: CudaSlice<f32>,
    post: CudaSlice<f32>,
    comb: CudaSlice<f32>,
    used: usize,
}

impl Mixer {
    pub fn load(gpu: &Gpu, pack: &Checkpoint, layer: usize, attention: bool) -> Result<Self> {
        let cfg = &pack.text;
        let streams = cfg.hc_mult;
        ensure!(
            cfg.mhc
                && (1..=8).contains(&streams)
                && (1..=64).contains(&cfg.hc_sinkhorn_iters)
                && cfg.hc_eps.is_finite()
                && cfg.hc_eps > 0.,
            "unsupported GLM5 hyper-connection geometry"
        );
        let tag = if attention { "attn" } else { "ffn" };
        let prefix = format!("{TEXT}{layer}.hc_{tag}");
        let load = |suffix, shape: &[usize]| {
            gpu.upload(&floats(
                &pack.weights,
                &format!("{prefix}_{suffix}"),
                shape,
            )?)
        };
        let outputs = streams * (streams + 2);
        Ok(Self {
            hidden: cfg.hidden_size,
            streams,
            iterations: cfg.hc_sinkhorn_iters,
            eps: cfg.hc_eps,
            rms: cfg.rms_norm_eps,
            functions: load("fn", &[outputs, streams * cfg.hidden_size])?,
            base: load("base", &[outputs])?,
            scale: load("scale", &[3])?,
        })
    }

    pub fn workspace(&self, gpu: &Gpu, rows: usize) -> Result<Scratch> {
        ensure!(
            (1..=4096).contains(&rows),
            "invalid hyper-connection workspace size"
        );
        let h = self.streams;
        Ok(Scratch {
            dots: gpu.zeros(rows * h * (h + 2))?,
            post: gpu.zeros(rows * h)?,
            comb: gpu.zeros(rows * h * h)?,
            used: 0,
        })
    }

    pub fn mix(
        &self,
        gpu: &Gpu,
        scratch: &mut Scratch,
        streams: &CudaSlice<f32>,
        out: &mut CudaSlice<u16>,
        rows: usize,
    ) -> Result<()> {
        let h = self.streams;
        let n = self.hidden;
        ensure!(
            rows > 0
                && rows <= streams.len() / (n * h)
                && rows <= out.len() / n
                && rows <= scratch.comb.len() / (h * h),
            "invalid hyper-connection input"
        );
        scratch.used = 0;
        gpu.gemm_f32(
            streams,
            &self.functions,
            &mut scratch.dots,
            (rows, h * n, h * (h + 2)),
            true,
        )?;
        status(
            unsafe {
                ampweave_glm5_mix(
                    gpu.raw(),
                    gpu.read(streams),
                    gpu.read(&scratch.dots),
                    gpu.read(&self.base),
                    gpu.read(&self.scale),
                    gpu.write(&mut scratch.post),
                    gpu.write(&mut scratch.comb),
                    gpu.write(out),
                    rows as i32,
                    h as i32,
                    n as i32,
                    self.iterations as i32,
                    self.eps,
                    self.rms,
                )
            },
            "GLM5 hyper-connection mix",
        )?;
        scratch.used = rows;
        Ok(())
    }

    pub fn apply(
        &self,
        gpu: &Gpu,
        scratch: &mut Scratch,
        streams: &mut CudaSlice<f32>,
        out: &CudaSlice<f32>,
        rows: usize,
    ) -> Result<()> {
        let h = self.streams;
        let n = self.hidden;
        ensure!(
            rows > 0
                && rows == scratch.used
                && rows <= streams.len() / (n * h)
                && rows <= out.len() / n,
            "invalid hyper-connection residual update"
        );
        scratch.used = 0;
        status(
            unsafe {
                ampweave_glm5_residual(
                    gpu.raw(),
                    gpu.write(streams),
                    gpu.read(out),
                    gpu.read(&scratch.post),
                    gpu.read(&scratch.comb),
                    rows as i32,
                    h as i32,
                    n as i32,
                )
            },
            "GLM5 hyper-connection residual",
        )
    }

    pub fn collapse(
        &self,
        gpu: &Gpu,
        streams: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
    ) -> Result<()> {
        let h = self.streams;
        let n = self.hidden;
        ensure!(
            (1..=4096).contains(&rows) && rows <= streams.len() / (n * h) && rows <= out.len() / n,
            "invalid hyper-connection head input"
        );
        status(
            unsafe {
                ampweave_glm5_mean(
                    gpu.raw(),
                    gpu.read(streams),
                    gpu.write(out),
                    rows as i32,
                    h as i32,
                    n as i32,
                )
            },
            "GLM5 hyper-connection mean",
        )
    }
}
