use super::{Gpu, Ptr, inkling::loader::Stager, status};
use ampweave_core::{
    exl3::{Codebook, LinearSpec},
    model::WeightArchive,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtrMut, DeviceRepr};
use std::ops::Range;

type Mul1Rows<T> = unsafe extern "C" fn(
    Ptr,
    *const u16,
    *const u16,
    *const u16,
    *const u16,
    *mut T,
    *mut f32,
    i32,
    i32,
    i32,
    i32,
) -> i32;

unsafe extern "C" {
    fn ampweave_exl3_prepare_fixed() -> i32;
    fn ampweave_exl3_fixed_project_span(
        stream: Ptr,
        input: *const u16,
        packed: *const u16,
        su: *const u16,
        sv: *const u16,
        out: Ptr,
        rows: i32,
        k: i32,
        n: i32,
        first: i32,
        width: i32,
        words: i32,
        fp32: i32,
    ) -> i32;
    fn ampweave_exl3_reconstruct_span(
        stream: Ptr,
        packed: *const u16,
        su: *const u16,
        sv: *const u16,
        out: *mut u16,
        k: i32,
        n: i32,
        first: i32,
        width: i32,
        words: i32,
        codebook: i32,
    ) -> i32;
    fn ampweave_exl3_mul1_decode(
        stream: Ptr,
        input: *const u16,
        packed: *const u16,
        su: *const u16,
        sv: *const u16,
        out: *mut u16,
        partial: *mut f32,
        k: i32,
        n: i32,
        words: i32,
    ) -> i32;
    fn ampweave_exl3_mul1_logits(
        stream: Ptr,
        input: *const u16,
        packed: *const u16,
        su: *const u16,
        sv: *const u16,
        out: *mut f32,
        partial: *mut f32,
        rows: i32,
        k: i32,
        n: i32,
        words: i32,
    ) -> i32;
    fn ampweave_exl3_mul1_rows(
        stream: Ptr,
        input: *const u16,
        packed: *const u16,
        su: *const u16,
        sv: *const u16,
        out: *mut u16,
        partial: *mut f32,
        rows: i32,
        k: i32,
        n: i32,
        words: i32,
    ) -> i32;
}

impl Gpu {
    pub(super) fn set_packed_fp16(&mut self, enabled: bool) -> Result<()> {
        self.use_packed_fp16 = false;
        if enabled && self.shared_mem_per_block >= 48 << 10 {
            self.ctx.bind_to_thread()?;
            status(
                unsafe { ampweave_exl3_prepare_fixed() },
                "configure packed EXL3 projection",
            )?;
            self.use_packed_fp16 = true;
        }
        Ok(())
    }
}

pub struct PackedLinear {
    spec: LinearSpec,
    packed: CudaSlice<u16>,
    input_scale: CudaSlice<u16>,
    output_scale: CudaSlice<u16>,
}

impl PackedLinear {
    pub(super) fn storage_bytes(&self) -> usize {
        (self.packed.len() + self.input_scale.len() + self.output_scale.len()) * size_of::<u16>()
    }

    pub(super) fn mul1_parts(
        &self,
        gpu: &Gpu,
        input: usize,
        output: usize,
    ) -> Option<(usize, [*const u16; 3])> {
        (self.spec.codebook == Codebook::Mul1
            && self.spec.input == input
            && self.spec.output == output)
            .then(|| {
                (
                    self.spec.tile_words,
                    [
                        gpu.read(&self.packed).cast(),
                        gpu.read(&self.input_scale).cast(),
                        gpu.read(&self.output_scale).cast(),
                    ],
                )
            })
    }

    pub fn supports_mul1(spec: LinearSpec) -> bool {
        spec.codebook == Codebook::Mul1 && matches!(spec.tile_words, 80 | 96 | 112 | 128)
    }

    pub(super) fn supports_direct(&self) -> bool {
        Self::supports_mul1(self.spec)
    }

    /// Preserve fixed FP16 accumulation while projecting directly from packed weights.
    pub(super) fn try_fixed<T: DeviceRepr>(
        &self,
        gpu: &Gpu,
        input: &CudaSlice<u16>,
        output: &mut CudaSlice<T>,
        rows: usize,
    ) -> Result<bool> {
        self.try_fixed_span(gpu, input, output, rows, 0..self.spec.output)
    }

    pub(super) fn try_fixed_span<T: DeviceRepr>(
        &self,
        gpu: &Gpu,
        input: &CudaSlice<u16>,
        output: &mut CudaSlice<T>,
        rows: usize,
        columns: Range<usize>,
    ) -> Result<bool> {
        let spec = self.spec;
        if !gpu.use_packed_fp16
            || !gpu.stable_fp16_matmul
            || rows > 32
            || spec.codebook != Codebook::Mul1
            || !matches!(spec.tile_words, 64 | 80 | 96 | 112 | 128)
        {
            return Ok(false);
        }
        ensure!(
            rows > 0
                && rows <= input.len() / spec.input
                && columns.len() > 0
                && columns.end <= spec.output
                && columns.start.is_multiple_of(128)
                && columns.end.is_multiple_of(128)
                && rows <= output.len() / columns.len()
                && matches!(size_of::<T>(), 2 | 4),
            "invalid fixed packed projection buffers"
        );
        status(
            unsafe {
                ampweave_exl3_fixed_project_span(
                    gpu.raw(),
                    gpu.read(input).cast(),
                    gpu.read(&self.packed).cast(),
                    gpu.read(&self.input_scale).cast(),
                    gpu.read(&self.output_scale).cast(),
                    gpu.write(output),
                    rows.try_into()?,
                    spec.input.try_into()?,
                    spec.output.try_into()?,
                    columns.start.try_into()?,
                    columns.len().try_into()?,
                    spec.tile_words.try_into()?,
                    i32::from(size_of::<T>() == 4),
                )
            },
            "fixed packed EXL3 projection",
        )?;
        Ok(true)
    }

    pub fn logit_workspace(spec: LinearSpec, rows: usize) -> usize {
        rows.min(4) * (spec.input / 128) * spec.output
    }

    pub fn score_workspace(&self, rows: usize) -> usize {
        Self::logit_workspace(self.spec, rows)
    }

    /// Score one row without materializing a dense matrix in device memory.
    pub fn try_decode(
        &self,
        gpu: &Gpu,
        input: &CudaSlice<u16>,
        output: &mut CudaSlice<u16>,
        partial: &mut CudaSlice<f32>,
    ) -> Result<bool> {
        let spec = self.spec;
        if !Self::supports_mul1(spec) {
            return Ok(false);
        }
        ensure!(
            input.len() >= spec.input
                && output.len() >= spec.output
                && partial.len() >= (spec.input / 128) * spec.output,
            "invalid EXL3 decode buffers"
        );
        status(
            unsafe {
                ampweave_exl3_mul1_decode(
                    gpu.raw(),
                    gpu.read(input).cast(),
                    gpu.read(&self.packed).cast(),
                    gpu.read(&self.input_scale).cast(),
                    gpu.read(&self.output_scale).cast(),
                    gpu.write(output).cast(),
                    gpu.write(partial).cast(),
                    spec.input.try_into()?,
                    spec.output.try_into()?,
                    spec.tile_words.try_into()?,
                )
            },
            "EXL3 Mul1 single row",
        )?;
        Ok(true)
    }

    /// Project four rows per tile reconstruction and round once to FP16.
    pub fn project_mul1(
        &self,
        gpu: &Gpu,
        input: &CudaSlice<u16>,
        output: &mut CudaSlice<u16>,
        partial: &mut impl DevicePtrMut<f32>,
        rows: usize,
    ) -> Result<()> {
        self.mul1_rows(gpu, input, output, partial, rows, ampweave_exl3_mul1_rows)
    }

    /// Keep the vocabulary projection packed, scoring bounded row panels into FP32.
    pub fn score_mul1(
        &self,
        gpu: &Gpu,
        input: &CudaSlice<u16>,
        output: &mut CudaSlice<f32>,
        partial: &mut impl DevicePtrMut<f32>,
        rows: usize,
    ) -> Result<()> {
        self.mul1_rows(gpu, input, output, partial, rows, ampweave_exl3_mul1_logits)
    }

    fn mul1_rows<T: DeviceRepr>(
        &self,
        gpu: &Gpu,
        input: &CudaSlice<u16>,
        output: &mut CudaSlice<T>,
        partial: &mut impl DevicePtrMut<f32>,
        rows: usize,
        project: Mul1Rows<T>,
    ) -> Result<()> {
        let spec = self.spec;
        ensure!(
            Self::supports_mul1(spec)
                && rows > 0
                && rows <= input.len() / spec.input
                && rows <= output.len() / spec.output
                && partial.len() >= Self::logit_workspace(spec, rows),
            "invalid packed EXL3 projection buffers"
        );
        let x = gpu.read(input).cast::<u16>();
        let y = gpu.write(output).cast::<T>();
        let p = gpu.write(partial).cast();
        let packed = gpu.read(&self.packed).cast();
        let su = gpu.read(&self.input_scale).cast();
        let sv = gpu.read(&self.output_scale).cast();
        let (k, n, words) = (
            spec.input.try_into()?,
            spec.output.try_into()?,
            spec.tile_words.try_into()?,
        );
        for first in (0..rows).step_by(4) {
            status(
                unsafe {
                    project(
                        gpu.raw(),
                        x.wrapping_add(first * spec.input),
                        packed,
                        su,
                        sv,
                        y.wrapping_add(first * spec.output),
                        p,
                        (rows - first).min(4) as i32,
                        k,
                        n,
                        words,
                    )
                },
                "packed EXL3 projection",
            )?;
        }
        Ok(())
    }

    pub fn load(
        gpu: &Gpu,
        archive: &WeightArchive,
        name: &str,
        input: usize,
        output: usize,
    ) -> Result<Self> {
        if gpu.staging.is_active() && cfg!(target_endian = "little") {
            return Self::load_streamed(gpu, archive, name, input, output);
        }
        let spec = LinearSpec::inspect(archive, name, input, output)?;
        Self::upload(
            gpu,
            spec,
            &archive.read_u16(&format!("{name}.trellis"))?,
            &archive.read_u16(&format!("{name}.suh"))?,
            &archive.read_u16(&format!("{name}.svh"))?,
        )
    }

    pub fn upload(
        gpu: &Gpu,
        spec: LinearSpec,
        packed: &[u16],
        input_scale: &[u16],
        output_scale: &[u16],
    ) -> Result<Self> {
        let spec = LinearSpec::new(spec.input, spec.output, spec.tile_words, spec.codebook)?;
        ensure!(
            spec.words() == Some(packed.len())
                && input_scale.len() == spec.input
                && output_scale.len() == spec.output,
            "invalid EXL3 payload spans"
        );
        Self::from_device(
            spec,
            gpu.upload(packed)?,
            gpu.upload(input_scale)?,
            gpu.upload(output_scale)?,
        )
    }

    pub(super) fn from_device(
        spec: LinearSpec,
        packed: CudaSlice<u16>,
        input_scale: CudaSlice<u16>,
        output_scale: CudaSlice<u16>,
    ) -> Result<Self> {
        ensure!(
            spec.words() == Some(packed.len())
                && input_scale.len() == spec.input
                && output_scale.len() == spec.output,
            "invalid resident EXL3 payload spans"
        );
        Ok(Self {
            spec,
            packed,
            input_scale,
            output_scale,
        })
    }

    pub(super) fn load_streamed(
        gpu: &Gpu,
        archive: &WeightArchive,
        name: &str,
        input: usize,
        output: usize,
    ) -> Result<Self> {
        let spec = LinearSpec::inspect(archive, name, input, output)?;
        let mut stager = Stager::new(gpu)?;
        let mut load = |suffix| {
            let key = format!("{name}.{suffix}");
            let bytes = archive.tensor(&key)?.byte_len().try_into()?;
            let mut source = archive.open_tensor(&key)?;
            stager.upload(&mut source, bytes, |_| Ok(()))
        };
        Ok(Self {
            spec,
            packed: load("trellis")?,
            input_scale: load("suh")?,
            output_scale: load("svh")?,
        })
    }

    pub fn reconstruct(
        &self,
        gpu: &Gpu,
        out: &mut CudaSlice<u16>,
        columns: Range<usize>,
    ) -> Result<()> {
        let width = columns.len();
        let spec = self.spec;
        let active = spec
            .input
            .checked_mul(width)
            .context("EXL3 output size overflow")?;
        ensure!(
            width != 0
                && width.is_multiple_of(128)
                && columns.start.is_multiple_of(128)
                && columns.end <= spec.output
                && active <= out.len(),
            "invalid EXL3 reconstruction span"
        );
        status(
            unsafe {
                ampweave_exl3_reconstruct_span(
                    gpu.raw(),
                    gpu.read(&self.packed).cast(),
                    gpu.read(&self.input_scale).cast(),
                    gpu.read(&self.output_scale).cast(),
                    gpu.write(out).cast(),
                    spec.input.try_into()?,
                    spec.output.try_into()?,
                    columns.start.try_into()?,
                    width.try_into()?,
                    spec.tile_words.try_into()?,
                    spec.codebook as i32,
                )
            },
            "EXL3 reconstruction span",
        )
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires one Meshify-admitted CUDA GPU and a synthetic EXL3 fixture"]
fn weight_staging_loads_exact_exl3_payloads() -> Result<()> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    let gpu = Gpu::open_ampweave(&uuid)?;
    let dir = std::env::var_os("AMPWEAVE_TEST_WEIGHT_FIXTURE").context("missing weight fixture")?;
    let archive = WeightArchive::open(std::path::Path::new(&dir))?;
    let control = PackedLinear::load(&gpu, &archive, "fixture", 2048, 12288)?;
    let actual = {
        let scope = gpu.staging_scope();
        let weights = PackedLinear::load(&gpu, &archive, "fixture", 2048, 12288)?;
        scope.finish()?;
        weights
    };
    for (a, b) in [
        (&control.packed, &actual.packed),
        (&control.input_scale, &actual.input_scale),
        (&control.output_scale, &actual.output_scale),
    ] {
        ensure!(
            gpu.download(a)? == gpu.download(b)?,
            "staged EXL3 words differ"
        );
    }
    Ok(())
}
