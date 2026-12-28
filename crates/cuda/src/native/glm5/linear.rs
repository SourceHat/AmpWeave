use super::super::{
    Const, Gpu, Ptr,
    exl3::PackedLinear,
    inkling::loader::{HalfWords, Stager},
    status,
};
use ampweave_core::model::{Dtype, WeightArchive};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DeviceRepr};
use half::{bf16, f16};
use std::ops::Range;

#[cfg(test)]
mod fixed_projection_test;
#[cfg(test)]
mod qwen4_wide_test;

unsafe extern "C" {
    fn ampweave_glm5_norm(
        stream: Ptr,
        input: Const,
        weight: Const,
        bias: Const,
        output: Ptr,
        rows: i32,
        width: i32,
        eps: f32,
        fp32: i32,
    ) -> i32;
}

/// Keep the normalized value in FP32 until the affine weight has been applied.
pub(crate) fn normalize<T: DeviceRepr>(
    gpu: &Gpu,
    x: &CudaSlice<T>,
    weights: &CudaSlice<f32>,
    bias: Option<&CudaSlice<f32>>,
    out: &mut CudaSlice<u16>,
    rows: usize,
    eps: f32,
) -> Result<()> {
    let width = weights.len();
    ensure!(
        rows > 0
            && width > 0
            && rows <= x.len().min(out.len()) / width
            && bias.is_none_or(|b| b.len() == width)
            && matches!(std::mem::size_of::<T>(), 2 | 4),
        "invalid GLM5 normalization spans"
    );
    status(
        unsafe {
            ampweave_glm5_norm(
                gpu.raw(),
                gpu.read(x),
                gpu.read(weights),
                bias.map_or(std::ptr::null(), |b| gpu.read(b)),
                gpu.write(out),
                rows.try_into()?,
                width.try_into()?,
                eps,
                i32::from(std::mem::size_of::<T>() == 4),
            )
        },
        "GLM5 normalization",
    )
}

pub(crate) fn floats(a: &WeightArchive, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let t = a.tensor(name)?;
    ensure!(t.shape == shape, "wrong GLM5 tensor shape: {name}");
    match t.dtype {
        Dtype::F32 => Ok(a
            .read(name)?
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()),
        Dtype::Bf16 => Ok(a
            .read_u16(name)?
            .into_iter()
            .map(|v| bf16::from_bits(v).to_f32())
            .collect()),
        Dtype::F16 => Ok(a
            .read_u16(name)?
            .into_iter()
            .map(|v| f16::from_bits(v).to_f32())
            .collect()),
        _ => anyhow::bail!("unsupported GLM5 tensor dtype: {name}"),
    }
}

pub(in crate::native) fn half_words(
    a: &WeightArchive,
    name: &str,
    shape: &[usize],
) -> Result<Vec<u16>> {
    let t = a.tensor(name)?;
    ensure!(t.shape == shape, "wrong GLM5 tensor shape: {name}");
    if t.dtype == Dtype::F16 {
        return a.read_u16(name);
    }
    Ok(floats(a, name, shape)?
        .into_iter()
        .map(|x| f16::from_f32(x).to_bits())
        .collect())
}

enum Storage {
    Fitq(super::super::fitq::Linear),
    Dense(CudaSlice<u16>),
    Packed(PackedLinear),
    // EXL3 reconstruction is [input, output], unlike checkpoint dense tensors.
    Reconstructed(CudaSlice<u16>),
}

fn load_dense_parts(
    gpu: &Gpu,
    archive: &WeightArchive,
    names: &[&str],
    input: usize,
    width: usize,
) -> Result<CudaSlice<u16>> {
    let part = input
        .checked_mul(width)
        .context("GLM5 dense part size overflow")?;
    let total = names
        .len()
        .checked_mul(part)
        .context("GLM5 dense weight size overflow")?;
    if gpu.staging.is_active() && cfg!(target_endian = "little") {
        // Every part is filled before a projection can access the matrix.
        let mut output = unsafe { gpu.stream.alloc::<u16>(total)? };
        let mut stager = Stager::new(gpu)?;
        for (i, name) in names.iter().enumerate() {
            let tensor = archive.tensor(name)?;
            ensure!(
                tensor.shape == [width, input],
                "wrong GLM5 tensor shape: {name}"
            );
            let mut reader = archive.open_tensor(name)?;
            let mut half = HalfWords::new(&mut reader, tensor.dtype, false);
            stager.fill(
                &mut output.slice_mut(i * part..(i + 1) * part),
                &mut half,
                |_| Ok(()),
            )?;
        }
        return Ok(output);
    }
    if let [only] = names {
        return gpu.upload(&half_words(archive, only, &[width, input])?);
    }
    let mut dense = Vec::with_capacity(total);
    for name in names {
        dense.extend(half_words(archive, name, &[width, input])?);
    }
    gpu.upload(&dense)
}

pub(crate) struct Matrix {
    data: Storage,
    input: usize,
    output: usize,
}

pub(crate) struct Projections {
    dense: CudaSlice<u16>,
    partial: CudaSlice<f32>,
    direct: bool,
}

impl Projections {
    pub(in crate::native) fn fitq_groups(
        &mut self,
        g: &Gpu,
        matrices: &[Matrix],
        x: &CudaSlice<u16>,
        y: &mut CudaSlice<u16>,
        rows: usize,
    ) -> Result<bool> {
        let Some(Storage::Fitq(first)) = matrices.first().map(|m| &m.data) else {
            return Ok(false);
        };
        ensure!(
            matrices
                .iter()
                .enumerate()
                .all(|(i, m)| matches!(&m.data,Storage::Fitq(part) if part.group_index(first,i))),
            "noncontiguous FITQ groups"
        );
        first.grouped_bf16(g, x, y, rows, matrices.len(), &mut self.partial)
    }

    pub(in crate::native) fn dense_scratch(&mut self) -> &mut CudaSlice<u16> {
        &mut self.dense
    }

    pub fn need(layers: &[&Matrix], rows: usize, direct: bool) -> (usize, usize) {
        let dense = layers
            .iter()
            .filter_map(|m| matches!(m.data, Storage::Packed(_)).then_some(m.input * m.output))
            .max()
            .unwrap_or(1);
        let partial = if direct {
            layers
                .iter()
                .filter_map(|m| match &m.data {
                    Storage::Packed(p) => Some(p.score_workspace(rows)),
                    _ => None,
                })
                .max()
                .unwrap_or(1)
        } else {
            1
        };
        let fitq = layers
            .iter()
            .filter_map(|m| match &m.data {
                Storage::Fitq(w) => Some(w.workspace(rows)),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        (dense, partial.max(fitq))
    }

    pub fn new(gpu: &Gpu, layers: &[&Matrix], rows: usize, direct: bool) -> Result<Self> {
        let (dense, partial) = Self::need(layers, rows, direct);
        Ok(Self {
            dense: gpu.zeros(dense)?,
            partial: gpu.zeros(partial)?,
            direct,
        })
    }
}

impl Matrix {
    pub(in crate::native) fn packed_weights(&self) -> Option<&PackedLinear> {
        match &self.data {
            Storage::Packed(weight) => Some(weight),
            Storage::Dense(_) | Storage::Reconstructed(_) | Storage::Fitq(_) => None,
        }
    }

    pub(in crate::native) fn retain_basis(&mut self, gpu: &Gpu, room: &mut usize) -> Result<()> {
        let bytes = self.input * self.output * size_of::<u16>();
        if bytes <= *room && matches!(self.data, Storage::Packed(_)) {
            let basis = self.reconstruct_fp16_basis(gpu)?;
            self.data = Storage::Reconstructed(basis);
            *room -= bytes;
        }
        Ok(())
    }

    pub(super) fn dense_values(
        gpu: &Gpu,
        values: &[u16],
        input: usize,
        output: usize,
    ) -> Result<Self> {
        ensure!(
            values.len() == input * output,
            "invalid GLM5 dense projection span"
        );
        Ok(Self {
            data: Storage::Dense(gpu.upload(values)?),
            input,
            output,
        })
    }

    pub(super) fn packed_tensor(
        gpu: &Gpu,
        a: &WeightArchive,
        name: &str,
        input: usize,
        output: usize,
    ) -> Result<Self> {
        Ok(Self {
            data: Storage::Packed(PackedLinear::load(gpu, a, name, input, output)?),
            input,
            output,
        })
    }

    pub(in crate::native) fn dense_weights(&self) -> Option<&CudaSlice<u16>> {
        match &self.data {
            Storage::Dense(weight) => Some(weight),
            Storage::Packed(_) | Storage::Reconstructed(_) | Storage::Fitq(_) => None,
        }
    }

    pub fn dense_tensor(
        gpu: &Gpu,
        a: &WeightArchive,
        name: &str,
        input: usize,
        output: usize,
    ) -> Result<Self> {
        Ok(Self {
            data: Storage::Dense(load_dense_parts(gpu, a, &[name], input, output)?),
            input,
            output,
        })
    }

    pub fn load(
        gpu: &Gpu,
        a: &WeightArchive,
        name: &str,
        input: usize,
        output: usize,
    ) -> Result<Self> {
        ensure!(
            !a.tensors.contains_key(&format!("{name}.bias")),
            "unsupported GLM5 projection bias: {name}"
        );
        let w = format!("{name}.weight");
        if let Some(m) = a.fitq()
            && m.get(&w)?.kind != ampweave_core::fitq::Kind::Exact
        {
            return Ok(Self {
                data: Storage::Fitq(super::super::fitq::Linear::load(gpu, a, &w, input, output)?),
                input,
                output,
            });
        }
        let dense = a.tensors.contains_key(&w);
        let packed = a.tensors.contains_key(&format!("{name}.trellis"));
        ensure!(
            dense != packed,
            "ambiguous or missing GLM5 projection: {name}"
        );
        if dense {
            return Self::dense_tensor(gpu, a, &w, input, output);
        }
        Self::packed_tensor(gpu, a, name, input, output)
    }

    pub(in crate::native) fn grouped_output(
        g: &Gpu,
        a: &WeightArchive,
        name: &str,
        k: usize,
        n: usize,
        groups: usize,
    ) -> Result<Vec<Self>> {
        use ampweave_core::fitq::Kind;
        let r = a.fitq().context("expected FITQ data")?.get(name)?;
        ensure!(r.shape == [groups * n, k], "wrong grouped output shape");
        if r.kind == Kind::Exact {
            a.require(name, Dtype::Bf16, &[groups * n, k])?;
            let data = a.read_u16(name)?;
            return data
                .chunks_exact(n * k)
                .map(|part| {
                    let half = part
                        .iter()
                        .map(|&x| f16::from_f32(bf16::from_bits(x).to_f32()).to_bits())
                        .collect::<Vec<_>>();
                    Self::dense_values(g, &half, k, n)
                })
                .collect();
        }
        let all = super::super::fitq::Linear::load(g, a, name, k, n * groups)?;
        Ok(all
            .groups(groups)?
            .into_iter()
            .map(|matrix| Self {
                data: Storage::Fitq(matrix),
                input: k,
                output: n,
            })
            .collect())
    }

    pub fn split_dense(
        gpu: &Gpu,
        a: &WeightArchive,
        names: &[String],
        input: usize,
        width: usize,
    ) -> Result<Self> {
        let names = names
            .iter()
            .map(|name| {
                ensure!(
                    !a.tensors.contains_key(&format!("{name}.bias"))
                        && !a.tensors.contains_key(&format!("{name}.trellis")),
                    "unsupported split GLM5 projection: {name}"
                );
                Ok(format!("{name}.weight"))
            })
            .collect::<Result<Vec<_>>>()?;
        let refs = names.iter().map(String::as_str).collect::<Vec<_>>();
        Ok(Self {
            data: Storage::Dense(load_dense_parts(gpu, a, &refs, input, width)?),
            input,
            output: names.len() * width,
        })
    }

    fn apply<T: DeviceRepr>(
        &self,
        gpu: &Gpu,
        w: &mut Projections,
        x: &CudaSlice<u16>,
        y: &mut CudaSlice<T>,
        rows: usize,
    ) -> Result<()> {
        let dims = (rows, self.input, self.output);
        match &self.data {
            Storage::Fitq(m) => m.apply(gpu, x, y, rows, &mut w.partial),
            Storage::Dense(m) => gpu.gemm(x, m, y, dims, true, true),
            Storage::Reconstructed(m) => gpu.gemm(x, m, y, dims, true, false),
            Storage::Packed(m) => {
                if m.try_fixed(gpu, x, y, rows)? {
                    return Ok(());
                }
                m.reconstruct(gpu, &mut w.dense, 0..self.output)?;
                gpu.gemm(x, &w.dense, y, dims, true, false)
            }
        }
    }

    pub(in crate::native) fn reconstruct_fp16_basis(&self, gpu: &Gpu) -> Result<CudaSlice<u16>> {
        let Storage::Packed(weight) = &self.data else {
            anyhow::bail!("FP16 basis reconstruction requires packed weights");
        };
        let mut dense = gpu.zeros(self.input * self.output)?;
        weight.reconstruct(gpu, &mut dense, 0..self.output)?;
        Ok(dense)
    }

    pub fn half(
        &self,
        gpu: &Gpu,
        w: &mut Projections,
        x: &CudaSlice<u16>,
        y: &mut CudaSlice<u16>,
        rows: usize,
    ) -> Result<()> {
        if let Storage::Packed(m) = &self.data
            && w.direct
            && !gpu.stable_fp16_matmul
            && rows == 1
            && m.try_decode(gpu, x, y, &mut w.partial)?
        {
            return Ok(());
        }
        self.apply(gpu, w, x, y, rows)
    }

    /// Slice whole output tiles without changing the fixed accumulation order.
    pub(in crate::native) fn half_fixed_span(
        &self,
        gpu: &Gpu,
        w: &mut Projections,
        x: &CudaSlice<u16>,
        y: &mut CudaSlice<u16>,
        rows: usize,
        columns: Range<usize>,
    ) -> Result<bool> {
        let Storage::Packed(m) = &self.data else {
            return Ok(false);
        };
        if !gpu.stable_fp16_matmul {
            return Ok(false);
        }
        if !m.try_fixed_span(gpu, x, y, rows, columns.clone())? {
            let width = columns.len();
            m.reconstruct(gpu, &mut w.dense, columns)?;
            gpu.gemm(x, &w.dense, y, (rows, self.input, width), true, false)?;
        }
        Ok(true)
    }

    pub fn float(
        &self,
        gpu: &Gpu,
        w: &mut Projections,
        x: &CudaSlice<u16>,
        y: &mut CudaSlice<f32>,
        rows: usize,
    ) -> Result<()> {
        if let Storage::Packed(m) = &self.data
            && w.direct
            && !gpu.stable_fp16_matmul
            && rows <= 4
            && m.supports_direct()
        {
            return m.score_mul1(gpu, x, y, &mut w.partial, rows);
        }
        self.apply(gpu, w, x, y, rows)
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires a Meshify-admitted GPU and a large dense fixture"]
fn streamed_dense_parts_keep_all_words_and_column_order() -> Result<()> {
    use std::{fs::OpenOptions, io::Write, path::PathBuf};

    let result = (|| -> Result<_> {
        let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
        ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
        let loc =
            PathBuf::from(std::env::var_os("AMPWEAVE_DENSE_LOAD_FIXTURE").context("fixture")?);
        let archive = WeightArchive::open(&loc)?;
        let gpu = Gpu::open_ampweave(&uuid)?;
        let (input, width) = (4096, 2304);
        let names = ["first", "second", "third"].map(String::from);
        let eager = Matrix::split_dense(&gpu, &archive, &names, input, width)?;
        let staged = {
            let loading = gpu.staging_scope();
            let grouped = Matrix::split_dense(&gpu, &archive, &names, input, width)?;
            let single = Matrix::dense_tensor(&gpu, &archive, "third.weight", input, width)?;
            loading.finish()?;
            (grouped, single)
        };
        let (Storage::Dense(eager), Storage::Dense(grouped), Storage::Dense(single)) =
            (eager.data, staged.0.data, staged.1.data)
        else {
            anyhow::bail!("missing dense weights")
        };
        let control = gpu.download(&eager)?;
        let sample = gpu.download(&grouped)?;
        ensure!(control == sample && sample.len() == 3 * width * input);
        ensure!(gpu.download(&single)? == control[2 * width * input..]);
        Ok(serde_json::json!({
            "passed":true,"checked_words":sample.len()+single.len(),
            "parts":["f16","bf16","f32"],"rows_per_part":width,"columns":input,"timing_claim":false
        }))
    })()
    .unwrap_or_else(|e| {
        let status = e
            .downcast_ref::<cudarc::driver::DriverError>()
            .map(|e| e.0 as u32);
        serde_json::json!({"passed":false,"failure_site":"dense_parts","driver_status":status})
    });
    let report = std::env::var_os("AMPWEAVE_DENSE_LOAD_REPORT").context("report path")?;
    let mut out = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(report)?;
    serde_json::to_writer_pretty(&mut out, &result)?;
    writeln!(out)?;
    ensure!(result["passed"] == true, "streamed dense fixture failed");
    Ok(())
}
