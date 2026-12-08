//! Low-rank gates over FP32 residual streams.
use crate::native::{Const, Gpu, Ptr, glm5::linear::half_words, status};
use ampweave_core::model::WeightArchive;
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::ptr;

#[cfg(test)]
mod thin_test;

unsafe extern "C" {
    fn ampweave_flash_next_residual_norm(
        stream: Ptr,
        x: Const,
        weights: Const,
        out: Ptr,
        rows: i32,
        streams: i32,
        width: i32,
        eps: f32,
    ) -> i32;
    fn ampweave_flash_next_residual_latent(
        stream: Ptr,
        dots: Const,
        latent: Ptr,
        inject: Ptr,
        rows: i32,
        rank: i32,
        streams: i32,
    ) -> i32;
    fn ampweave_flash_next_mixer_down(
        stream: Ptr,
        input: Const,
        weights: Const,
        latent: Ptr,
        inject: Ptr,
        rows: i32,
    ) -> i32;
    fn ampweave_flash_next_residual_mix(
        stream: Ptr,
        normalized: Const,
        logits: Const,
        out: Ptr,
        rows: i32,
        streams: i32,
        width: i32,
    ) -> i32;
    fn ampweave_flash_next_residual_mix_fixed(
        stream: Ptr,
        latent: Const,
        weights: Const,
        normalized: Const,
        out: Ptr,
        rows: i32,
        rank: i32,
        width: i32,
    ) -> i32;
    fn ampweave_flash_next_residual_add(
        stream: Ptr,
        x: Ptr,
        update: Const,
        inject: Const,
        rows: i32,
        streams: i32,
        width: i32,
    ) -> i32;
    fn ampweave_flash_next_residual_add_norm(
        stream: Ptr,
        x: Ptr,
        update: Const,
        inject: Const,
        weights: Const,
        out: Ptr,
        rows: i32,
        streams: i32,
        width: i32,
        eps: f32,
    ) -> i32;
}

#[derive(PartialEq, Eq, Clone, Copy)]
struct Shape {
    hidden: usize,
    streams: usize,
    rank: usize,
    inject: bool,
}

impl Shape {
    fn width(self) -> usize {
        self.hidden * self.streams
    }

    fn down_rows(self) -> usize {
        self.rank + if self.inject { self.streams } else { 0 }
    }
}

pub struct Mixer {
    shape: Shape,
    eps: f32,
    norm: CudaSlice<u16>,
    down_and_inject: CudaSlice<u16>,
    up: CudaSlice<u16>,
}

pub struct Workspace {
    shape: Shape,
    rows: usize,
    normalized: CudaSlice<u16>,
    dots: CudaSlice<f32>,
    latent: CudaSlice<u16>,
    logits: CudaSlice<f32>,
    inject: Option<CudaSlice<f32>>,
}

/// A gate borrows the workspace until it is consumed by its sublayer.
#[derive(Clone, Copy)]
pub struct Injection<'a> {
    shape: Shape,
    rows: usize,
    gate: &'a CudaSlice<f32>,
}

impl Mixer {
    pub fn load(
        gpu: &Gpu,
        archive: &WeightArchive,
        prefix: &str,
        (hidden, streams, eps): (usize, usize, f32),
        inject: bool,
    ) -> Result<Self> {
        ensure!(
            (1..=16384).contains(&hidden)
                && (1..=8).contains(&streams)
                && eps > 0.
                && eps.is_finite(),
            "invalid Flash Next residual geometry"
        );
        let name = |part| format!("{prefix}.{part}.weight");
        let down = name("input_mix_weight_down");
        let t = archive.tensor(&down)?;
        let rank = t
            .shape
            .first()
            .copied()
            .context("missing Flash Next mixer rank")?;
        ensure!(
            (1..=1024).contains(&rank),
            "unsupported Flash Next mixer rank"
        );
        let shape = Shape {
            hidden,
            streams,
            rank,
            inject,
        };
        let width = shape.width();
        let read = |name: &str, dims: &[usize]| half_words(archive, name, dims);
        let mut down_and_inject = read(&down, &[rank, width])?;
        if inject {
            down_and_inject.extend(read(&name("block_inject_weight"), &[streams, width])?);
        }
        Ok(Self {
            shape,
            eps,
            norm: gpu.upload(&read(&name("hc_norm"), &[width])?)?,
            down_and_inject: gpu.upload(&down_and_inject)?,
            up: gpu.upload(&read(&name("input_mix_weight_up"), &[width, rank])?)?,
        })
    }

    pub fn workspace(&self, gpu: &Gpu, rows: usize) -> Result<Workspace> {
        ensure!(
            (1..=4096).contains(&rows),
            "invalid Flash Next residual workspace rows"
        );
        let s = self.shape;
        Ok(Workspace {
            shape: s,
            rows,
            normalized: gpu.zeros(rows * s.width())?,
            dots: gpu.zeros(rows * s.down_rows())?,
            latent: gpu.zeros(rows * s.rank)?,
            logits: gpu.zeros(rows * s.width())?,
            inject: s.inject.then(|| gpu.zeros(rows * s.streams)).transpose()?,
        })
    }

    pub fn mix<'a>(
        &self,
        gpu: &Gpu,
        work: &'a mut Workspace,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<u16>,
        rows: usize,
    ) -> Result<Option<Injection<'a>>> {
        self.check_mix(work, x, out, rows)?;
        let s = self.shape;
        status(
            unsafe {
                ampweave_flash_next_residual_norm(
                    gpu.raw(),
                    gpu.read(x),
                    gpu.read(&self.norm),
                    gpu.write(&mut work.normalized),
                    rows as i32,
                    s.streams as i32,
                    s.hidden as i32,
                    self.eps,
                )
            },
            "Flash Next stream normalization",
        )?;
        self.project(gpu, work, out, rows)
    }

    pub(super) fn mix_after_add<'a>(
        &self,
        gpu: &Gpu,
        work: &'a mut Workspace,
        x: &mut CudaSlice<f32>,
        out: &mut CudaSlice<u16>,
        (prior, update): (Injection<'_>, &CudaSlice<f32>),
        observe: impl FnOnce(&CudaSlice<f32>) -> Result<()>,
    ) -> Result<Option<Injection<'a>>> {
        let s = self.shape;
        let rows = prior.rows;
        if (s.hidden, s.streams) != (2048, 4)
            || prior.shape.hidden != s.hidden
            || prior.shape.streams != s.streams
        {
            prior.add(gpu, x, update)?;
            observe(x)?;
            return self.mix(gpu, work, x, out, rows);
        }
        self.check_mix(work, x, out, rows)?;
        ensure!(
            rows <= update.len() / s.hidden,
            "invalid Flash Next residual update spans"
        );
        status(
            unsafe {
                ampweave_flash_next_residual_add_norm(
                    gpu.raw(),
                    gpu.write(x),
                    gpu.read(update),
                    gpu.read(prior.gate),
                    gpu.read(&self.norm),
                    gpu.write(&mut work.normalized),
                    rows as i32,
                    s.streams as i32,
                    s.hidden as i32,
                    self.eps,
                )
            },
            "Flash Next residual injection and normalization",
        )?;
        observe(x)?;
        self.project(gpu, work, out, rows)
    }

    fn check_mix(
        &self,
        work: &Workspace,
        x: &CudaSlice<f32>,
        out: &CudaSlice<u16>,
        rows: usize,
    ) -> Result<()> {
        let s = self.shape;
        ensure!(
            work.shape == s
                && rows > 0
                && rows <= work.rows
                && rows <= x.len() / s.width()
                && rows <= out.len() / s.hidden,
            "invalid Flash Next mixer activation spans"
        );
        Ok(())
    }

    fn project<'a>(
        &self,
        gpu: &Gpu,
        work: &'a mut Workspace,
        out: &mut CudaSlice<u16>,
        rows: usize,
    ) -> Result<Option<Injection<'a>>> {
        let s = self.shape;
        let width = s.width();
        let inject = work
            .inject
            .as_mut()
            .map_or(ptr::null_mut(), |p| gpu.write(p));
        // Use the fused epilogue only where the projection would select
        // the same four-column FP16 kernel on SM80.
        if rows <= 16
            && (s.hidden, s.streams, s.rank) == (2048, 4, 256)
            && !inject.is_null()
            && gpu.stable_fp16_matmul
            && gpu.use_fp16_thin
            && gpu.use_sm80_qwen4_prefetch
            && !(gpu.use_fp16_partitions && gpu.partitioned_fp16.is_some())
        {
            status(
                unsafe {
                    ampweave_flash_next_mixer_down(
                        gpu.raw(),
                        gpu.read(&work.normalized),
                        gpu.read(&self.down_and_inject),
                        gpu.write(&mut work.latent),
                        inject,
                        rows as i32,
                    )
                },
                "Flash Next fused residual gate projection",
            )?;
        } else {
            gpu.gemm(
                &work.normalized,
                &self.down_and_inject,
                &mut work.dots,
                (rows, width, s.down_rows()),
                true,
                true,
            )?;
            status(
                unsafe {
                    ampweave_flash_next_residual_latent(
                        gpu.raw(),
                        gpu.read(&work.dots),
                        gpu.write(&mut work.latent),
                        inject,
                        rows as i32,
                        s.rank as i32,
                        s.streams as i32,
                    )
                },
                "Flash Next residual gate projection",
            )?;
        }
        if gpu.fuse_flash_next_residual
            && gpu.stable_fp16_matmul
            && s.streams == 4
            && s.hidden.is_multiple_of(16)
            && s.rank.is_multiple_of(16)
        {
            status(
                unsafe {
                    ampweave_flash_next_residual_mix_fixed(
                        gpu.raw(),
                        gpu.read(&work.latent),
                        gpu.read(&self.up),
                        gpu.read(&work.normalized),
                        gpu.write(out),
                        rows as i32,
                        s.rank as i32,
                        s.hidden as i32,
                    )
                },
                "Flash Next fixed fused residual projection",
            )?;
        } else {
            gpu.gemm(
                &work.latent,
                &self.up,
                &mut work.logits,
                (rows, s.rank, width),
                true,
                true,
            )?;
            status(
                unsafe {
                    ampweave_flash_next_residual_mix(
                        gpu.raw(),
                        gpu.read(&work.normalized),
                        gpu.read(&work.logits),
                        gpu.write(out),
                        rows as i32,
                        s.streams as i32,
                        s.hidden as i32,
                    )
                },
                "Flash Next residual stream collapse",
            )?;
        }
        Ok(self.injection(work, rows))
    }

    pub(super) fn injection<'a>(&self, work: &'a Workspace, rows: usize) -> Option<Injection<'a>> {
        work.inject.as_ref().map(|gate| Injection {
            shape: self.shape,
            rows,
            gate,
        })
    }
}

impl Injection<'_> {
    pub fn add(self, gpu: &Gpu, x: &mut CudaSlice<f32>, update: &CudaSlice<f32>) -> Result<()> {
        let s = self.shape;
        ensure!(
            self.rows <= x.len() / s.width() && self.rows <= update.len() / s.hidden,
            "invalid Flash Next residual update spans"
        );
        status(
            unsafe {
                ampweave_flash_next_residual_add(
                    gpu.raw(),
                    gpu.write(x),
                    gpu.read(update),
                    gpu.read(self.gate),
                    self.rows as i32,
                    s.streams as i32,
                    s.hidden as i32,
                )
            },
            "Flash Next residual injection",
        )
    }
}
