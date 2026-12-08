use super::{Gpu, Plane, TextPack, read_floats};
use crate::native::{Const, Ptr, status};
use ampweave_core::qwen_hybrid::{Mhc, TEXT};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;

unsafe extern "C" {
    fn ampweave_sense_gather(
        stream: Ptr,
        ids: Const,
        weight: Const,
        scales: Const,
        out: Ptr,
        rows: i32,
        hidden: i32,
        vocab: i32,
    ) -> i32;
    fn ampweave_sense_cast(stream: Ptr, from: Const, to: Ptr, count: usize, to_bf: i32) -> i32;
    fn ampweave_mhc_transition(
        stream: Ptr,
        hidden: Ptr,
        residual: Ptr,
        rows: i32,
        width: i32,
        streams: i32,
        enter: i32,
    ) -> i32;
    fn ampweave_mhc_normalize(
        stream: Ptr,
        residual: Const,
        out: Ptr,
        rows: i32,
        width: i32,
        streams: i32,
    ) -> i32;
    fn ampweave_mhc_branch(
        stream: Ptr,
        residual: Const,
        logits: Const,
        bias: Const,
        coeff: Ptr,
        out: Ptr,
        rows: i32,
        width: i32,
        streams: i32,
        iterations: i32,
        identity: i32,
        scale: f32,
    ) -> i32;
    fn ampweave_mhc_merge(
        stream: Ptr,
        residual: Ptr,
        coeff: Const,
        update: Const,
        rows: i32,
        width: i32,
        streams: i32,
    ) -> i32;
}

pub(super) struct Q8Embedding {
    weights: CudaSlice<u8>,
    scales: Plane,
    vocab: usize,
    hidden: usize,
}

impl Q8Embedding {
    pub fn load(gpu: &Gpu, pack: &TextPack) -> Result<Self> {
        let name = format!("{TEXT}.embed_tokens");
        Ok(Self {
            weights: gpu.upload(&pack.weights.read(&format!("{name}.q8_weight"))?)?,
            scales: gpu.upload(&pack.weights.read_u16(&format!("{name}.q8_scale"))?)?,
            vocab: pack.config.vocab_size,
            hidden: pack.config.hidden_size,
        })
    }

    pub fn gather(&self, gpu: &Gpu, ids: &[i32], out: &mut Plane) -> Result<()> {
        ensure!(
            !ids.is_empty()
                && out.len() >= ids.len() * self.hidden
                && ids.iter().all(|&i| i >= 0 && (i as usize) < self.vocab),
            "invalid SenseNova embedding rows"
        );
        let device = gpu.upload(ids)?;
        status(
            unsafe {
                ampweave_sense_gather(
                    gpu.raw(),
                    gpu.read(&device),
                    gpu.read(&self.weights),
                    gpu.read(&self.scales),
                    gpu.write(out),
                    ids.len().try_into()?,
                    self.hidden.try_into()?,
                    self.vocab.try_into()?,
                )
            },
            "SenseNova Q8 embedding gather",
        )
    }
}

pub(super) struct Bf16Head {
    input: Plane,
    logits: Plane,
    hidden: usize,
    vocab: usize,
}

impl Bf16Head {
    pub fn new(gpu: &Gpu, rows: usize, hidden: usize, vocab: usize) -> Result<Self> {
        Ok(Self {
            input: gpu.zeros(rows * hidden)?,
            logits: gpu.zeros(rows * vocab)?,
            hidden,
            vocab,
        })
    }

    pub fn bytes(rows: usize, hidden: usize, vocab: usize) -> usize {
        2 * rows * (hidden + vocab)
    }

    pub fn score(
        &mut self,
        gpu: &Gpu,
        rows: usize,
        hidden: &Plane,
        head: &Plane,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let h = rows * self.hidden;
        let v = rows * self.vocab;
        ensure!(
            h <= hidden.len().min(self.input.len()) && v <= out.len().min(self.logits.len()),
            "invalid SenseNova logit span"
        );
        status(
            unsafe {
                ampweave_sense_cast(
                    gpu.raw(),
                    gpu.read(hidden),
                    gpu.write(&mut self.input),
                    h,
                    1,
                )
            },
            "SenseNova head BF16 input",
        )?;
        gpu.gemm(
            &self.input,
            head,
            &mut self.logits,
            (rows, self.hidden, self.vocab),
            false,
            true,
        )?;
        status(
            unsafe { ampweave_sense_cast(gpu.raw(), gpu.read(&self.logits), gpu.write(out), v, 0) },
            "SenseNova BF16 logits",
        )
    }
}

struct Router {
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
}

impl Router {
    fn load(gpu: &Gpu, pack: &TextPack, prefix: &str) -> Result<Self> {
        let w = |suffix| gpu.upload(&read_floats(&pack.weights, &format!("{prefix}.{suffix}"))?);
        Ok(Self {
            weight: w("weight")?,
            bias: w("bias")?,
        })
    }
}

pub(super) struct LayerRouting {
    attention: Router,
    mlp: Router,
    enter: bool,
    exit: bool,
}

impl LayerRouting {
    pub fn load(gpu: &Gpu, pack: &TextPack, physical: usize) -> Result<Option<Self>> {
        let Some(settings) = pack.execution.mhc().filter(|r| r.contains(physical)) else {
            return Ok(None);
        };
        let prefix = format!("{TEXT}.layers.{physical}");
        Ok(Some(Self {
            attention: Router::load(gpu, pack, &format!("{prefix}.mhc_attn"))?,
            mlp: Router::load(gpu, pack, &format!("{prefix}.mhc_ffn"))?,
            enter: physical == settings.start,
            exit: physical + 1 == settings.end,
        }))
    }

    pub fn attention(
        &self,
        gpu: &Gpu,
        buffer: &mut MhcScratch,
        x: &mut Plane,
        rows: usize,
    ) -> Result<()> {
        if self.enter {
            buffer.transition(gpu, x, rows, true)?;
        }
        buffer.branch(gpu, &self.attention, x, rows)
    }

    pub fn mlp(
        &self,
        gpu: &Gpu,
        buffer: &mut MhcScratch,
        x: &mut Plane,
        update: &Plane,
        rows: usize,
    ) -> Result<()> {
        buffer.merge(gpu, update, rows)?;
        buffer.branch(gpu, &self.mlp, x, rows)
    }

    pub fn finish(
        &self,
        gpu: &Gpu,
        buffer: &mut MhcScratch,
        x: &mut Plane,
        update: &Plane,
        rows: usize,
    ) -> Result<()> {
        buffer.merge(gpu, update, rows)?;
        if self.exit {
            buffer.transition(gpu, x, rows, false)?;
        }
        Ok(())
    }
}

pub(super) struct MhcScratch {
    settings: Mhc,
    hidden: usize,
    max_rows: usize,
    residual: Plane,
    normalized: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    coeff: Plane,
}

impl MhcScratch {
    pub fn new(gpu: &Gpu, settings: Mhc, rows: usize, hidden: usize) -> Result<Self> {
        let residual = rows * hidden * settings.streams;
        let coeff = rows * (2 * settings.streams + settings.streams.pow(2));
        Ok(Self {
            settings,
            hidden,
            max_rows: rows,
            residual: gpu.zeros(residual)?,
            normalized: gpu.zeros(residual)?,
            logits: gpu.zeros(rows * settings.coefficients())?,
            coeff: gpu.zeros(coeff)?,
        })
    }

    pub fn bytes(settings: &Mhc, rows: usize, hidden: usize) -> usize {
        let streams = settings.streams;
        rows * (6 * hidden * streams
            + 4 * settings.coefficients()
            + 2 * (2 * streams + streams.pow(2)))
    }

    fn transition(
        &mut self,
        gpu: &Gpu,
        hidden: &mut Plane,
        rows: usize,
        enter: bool,
    ) -> Result<()> {
        ensure!(
            rows <= self.max_rows && hidden.len() >= rows * self.hidden,
            "invalid mHC input span"
        );
        status(
            unsafe {
                ampweave_mhc_transition(
                    gpu.raw(),
                    gpu.write(hidden),
                    gpu.write(&mut self.residual),
                    rows.try_into()?,
                    self.hidden.try_into()?,
                    self.settings.streams.try_into()?,
                    enter as i32,
                )
            },
            "SenseNova residual streams",
        )
    }

    fn branch(&mut self, gpu: &Gpu, router: &Router, out: &mut Plane, rows: usize) -> Result<()> {
        ensure!(
            rows <= self.max_rows && out.len() >= rows * self.hidden,
            "invalid mHC branch span"
        );
        let (r, h, s) = (
            rows.try_into()?,
            self.hidden.try_into()?,
            self.settings.streams.try_into()?,
        );
        status(
            unsafe {
                ampweave_mhc_normalize(
                    gpu.raw(),
                    gpu.read(&self.residual),
                    gpu.write(&mut self.normalized),
                    r,
                    h,
                    s,
                )
            },
            "SenseNova router normalization",
        )?;
        gpu.gemm_f32(
            &self.normalized,
            &router.weight,
            &mut self.logits,
            (
                rows,
                self.hidden * self.settings.streams,
                self.settings.coefficients(),
            ),
            true,
        )?;
        status(
            unsafe {
                ampweave_mhc_branch(
                    gpu.raw(),
                    gpu.read(&self.residual),
                    gpu.read(&self.logits),
                    gpu.read(&router.bias),
                    gpu.write(&mut self.coeff),
                    gpu.write(out),
                    r,
                    h,
                    s,
                    self.settings.iterations.try_into()?,
                    self.settings.fixed_identity as i32,
                    self.settings.pre_scale,
                )
            },
            "SenseNova residual routing",
        )
    }

    fn merge(&mut self, gpu: &Gpu, update: &Plane, rows: usize) -> Result<()> {
        ensure!(
            rows <= self.max_rows && update.len() >= rows * self.hidden,
            "invalid mHC update span"
        );
        status(
            unsafe {
                ampweave_mhc_merge(
                    gpu.raw(),
                    gpu.write(&mut self.residual),
                    gpu.read(&self.coeff),
                    gpu.read(update),
                    rows.try_into()?,
                    self.hidden.try_into()?,
                    self.settings.streams.try_into()?,
                )
            },
            "SenseNova residual update",
        )
    }
}
