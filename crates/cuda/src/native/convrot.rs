//! Original Comfy INT8 ConvRot weights with grouped activation rotation.
use super::{Const, Gpu, Ptr, glm5::linear::floats, inkling::loader::Stager, status};
use ampweave_core::{
    model::{Dtype, WeightArchive},
    w4a8,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut, DeviceRepr};
use half::bf16;
use serde::Deserialize;
use std::ptr;

unsafe extern "C" {
    fn ampweave_convrot_prepare(
        stream: Ptr,
        x: Const,
        rotated: Ptr,
        codes: Ptr,
        row_scale: Ptr,
        rows: i32,
        k: i32,
        group: i32,
    ) -> i32;
    fn ampweave_convrot_prepare_swiglu(
        stream: Ptr,
        gate_and_up: Const,
        rotated: Ptr,
        codes: Ptr,
        row_scale: Ptr,
        rows: i32,
        k: i32,
        group: i32,
    ) -> i32;
    fn ampweave_convrot_project(
        stream: Ptr,
        blas: Ptr,
        codes: Const,
        row_scale: Const,
        weight: Const,
        scale: Const,
        bias: Const,
        out: Ptr,
        acc: Ptr,
        rows: i32,
        k: i32,
        n: i32,
        vector_scale: bool,
    ) -> i32;
    fn ampweave_convrot_w4a8(
        stream: Ptr,
        blas: Ptr,
        codes: Const,
        row_scale: Const,
        weight: Const,
        relative: Const,
        table: Const,
        scale: Const,
        bias: Const,
        out: Ptr,
        acc: Ptr,
        unpacked: Ptr,
        columns: i32,
        rows: i32,
        k: i32,
        n: i32,
        group: i32,
    ) -> i32;
    fn ampweave_convrot_weight_prepare(
        stream: Ptr,
        x: Const,
        rotated: Ptr,
        high: Ptr,
        low: Ptr,
        rows: i32,
        k: i32,
        group: i32,
    ) -> i32;
    fn ampweave_convrot_weight_project(
        stream: Ptr,
        blas: Ptr,
        rotated: Const,
        high: Const,
        low: Const,
        weight: Const,
        scale: Const,
        bias: Const,
        out: Ptr,
        tile: Ptr,
        rows: i32,
        k: i32,
        n: i32,
        columns: i32,
        vector_scale: bool,
    ) -> i32;
    fn ampweave_convrot_reference_f32(
        stream: Ptr,
        blas: Ptr,
        x: Const,
        weight: Const,
        scale: Const,
        bias: Const,
        out: Ptr,
        scratch: Ptr,
        scratch_words: usize,
        unpacked: Ptr,
        unpacked_words: usize,
        basis: Const,
        rows: i32,
        k: i32,
        n: i32,
        group: i32,
        vector_scale: bool,
    ) -> i32;
}

#[derive(Deserialize)]
struct Metadata {
    format: String,
    convrot: bool,
    convrot_groupsize: usize,
}

pub struct Matrix {
    k: usize,
    n: usize,
    group: usize,
    weight: Weights,
    scale: CudaSlice<f32>,
    bias: Option<CudaSlice<u16>>,
}

enum Weights {
    Int8(CudaSlice<i8>),
    W4A8 {
        codes: CudaSlice<u8>,
        relative: CudaSlice<u8>,
        table: CudaSlice<i8>,
        group: i32,
    },
}

pub(super) struct Workspace {
    tile: usize,
    k: usize,
    n: usize,
    buffers: Buffers,
}

enum Buffers {
    Int8 {
        rotated: CudaSlice<f32>,
        codes: CudaSlice<i8>,
        row_scale: CudaSlice<f32>,
        acc: CudaSlice<i32>,
        w4_tile: Option<CudaSlice<i32>>,
    },
    Matvec(CudaSlice<f32>),
    Matmul {
        high: CudaSlice<u16>,
        low: CudaSlice<u16>,
        weights: CudaSlice<u16>,
        columns: i32,
    },
    ReferenceF32 {
        restored: CudaSlice<f32>,
        unpacked: CudaSlice<f32>,
        basis: CudaSlice<f32>,
    },
}

pub(super) trait Activation: DeviceRepr {
    const FP32: bool;
}

impl Activation for u16 {
    const FP32: bool = false;
}

impl Activation for f32 {
    const FP32: bool = true;
}

impl Workspace {
    pub(super) fn new<T: Activation>(g: &Gpu, rows: usize, k: usize, n: usize) -> Result<Self> {
        ensure!(
            rows > 0 && (4..=65536).contains(&k) && (4..=65536).contains(&n),
            "invalid ConvRot workspace dimensions"
        );
        const TILE_WORDS: usize = 8 << 20;
        let (tile, buffers) = unsafe {
            if !T::FP32 {
                let tile = rows.min(128);
                (
                    tile,
                    Buffers::Int8 {
                        rotated: g.overwritten(tile * k)?,
                        codes: g.overwritten(tile * k)?,
                        row_scale: g.overwritten(tile)?,
                        acc: g.overwritten(if tile <= 2 { 1 } else { tile * n })?,
                        w4_tile: None,
                    },
                )
            } else if rows <= 2 {
                (rows, Buffers::Matvec(g.overwritten(rows * k)?))
            } else {
                let tile = rows.min((TILE_WORDS / k) / 32 * 32);
                let columns = n.min(1024).min(TILE_WORDS / k) / 4 * 4;
                (
                    tile,
                    Buffers::Matmul {
                        high: g.overwritten(tile * k)?,
                        low: g.overwritten(tile * k)?,
                        weights: g.overwritten(columns * k)?,
                        columns: columns as i32,
                    },
                )
            }
        };
        Ok(Self {
            tile,
            k,
            n,
            buffers,
        })
    }

    pub(super) fn reference_f32(
        g: &Gpu,
        rows: usize,
        hidden: usize,
        largest: usize,
    ) -> Result<Self> {
        let count = hidden
            .checked_mul(largest)
            .context("ConvRot FP32 weight span overflow")?;
        let free = g.memory()?.0 / size_of::<f32>();
        // Keep room for the CUDA and cuBLAS workspaces after the request buffers.
        let available = free.saturating_sub(16 << 20);
        // The untouched shape selects the original cuBLAS reduction when it fits.
        let unpacked = if count <= available / 2 {
            count
        } else {
            count.min(4 << 20)
        };
        let restored = count.min(available.saturating_sub(unpacked));
        ensure!(
            restored >= largest,
            "not enough VRAM for one FP32 ConvRot weight row"
        );
        let basis = (0..256)
            .flat_map(|x| {
                (0..256).map(move |y| {
                    let digits = x ^ y;
                    let signs = (0..4).filter(|i| (digits >> (2 * i) & 3) == 3).count();
                    if signs % 2 == 0 { 1. / 16. } else { -1. / 16. }
                })
            })
            .collect::<Vec<f32>>();
        Ok(Self {
            tile: rows,
            k: largest,
            n: largest,
            buffers: Buffers::ReferenceF32 {
                restored: unsafe { g.overwritten(restored)? },
                unpacked: unsafe { g.overwritten(unpacked)? },
                basis: g.upload(&basis)?,
            },
        })
    }
}

impl Buffers {
    fn prepare(
        &mut self,
        g: &Gpu,
        x: Const,
        rows: i32,
        k: i32,
        group: i32,
        swiglu: bool,
    ) -> Result<()> {
        let null = ptr::null_mut();
        status(
            unsafe {
                match self {
                    Self::Int8 {
                        rotated,
                        codes,
                        row_scale,
                        ..
                    } => {
                        let prepare = if swiglu {
                            ampweave_convrot_prepare_swiglu
                        } else {
                            ampweave_convrot_prepare
                        };
                        prepare(
                            g.raw(),
                            x,
                            g.write(rotated),
                            g.write(codes),
                            g.write(row_scale),
                            rows,
                            k,
                            group,
                        )
                    }
                    Self::Matvec(rotated) => ampweave_convrot_weight_prepare(
                        g.raw(),
                        x,
                        g.write(rotated),
                        null,
                        null,
                        rows,
                        k,
                        group,
                    ),
                    Self::Matmul { high, low, .. } => ampweave_convrot_weight_prepare(
                        g.raw(),
                        x,
                        null,
                        g.write(high),
                        g.write(low),
                        rows,
                        k,
                        group,
                    ),
                    Self::ReferenceF32 { .. } => 0,
                }
            },
            "ConvRot activation preparation",
        )
    }

    fn project(
        &mut self,
        g: &Gpu,
        matrix: &Matrix,
        input: Const,
        out: Ptr,
        rows: i32,
    ) -> Result<()> {
        let (k, n) = (matrix.k.try_into()?, matrix.n.try_into()?);
        let scale = g.read(&matrix.scale);
        let bias = matrix.bias.as_ref().map_or(ptr::null(), |b| g.read(b));
        let weight = match &matrix.weight {
            Weights::Int8(weight) => g.read(weight),
            Weights::W4A8 {
                codes: weight,
                relative,
                table,
                group,
            } => {
                let Self::Int8 {
                    codes,
                    row_scale,
                    acc,
                    w4_tile,
                    ..
                } = self
                else {
                    anyhow::bail!("W4A8 projection requires BF16 activations");
                };
                let (unpacked, columns) = if rows > 2 {
                    const TILE_BYTES: usize = 64 << 20;
                    let columns = (TILE_BYTES / matrix.k).min(matrix.n) / 4 * 4;
                    let words = (columns * matrix.k) / 4;
                    if w4_tile.as_ref().is_none_or(|t| t.len() < words) {
                        *w4_tile = Some(unsafe { g.overwritten(words)? });
                    }
                    (g.write(w4_tile.as_mut().unwrap()), columns.try_into()?)
                } else {
                    (ptr::null_mut(), 0)
                };
                return status(
                    unsafe {
                        ampweave_convrot_w4a8(
                            g.raw(),
                            g.blas,
                            g.read(codes),
                            g.read(row_scale),
                            g.read(weight),
                            g.read(relative),
                            g.read(table),
                            scale,
                            bias,
                            out,
                            g.write(acc),
                            unpacked,
                            columns,
                            rows,
                            k,
                            n,
                            *group,
                        )
                    },
                    "packed W4A8 ConvRot projection",
                );
            }
        };
        let vector = matrix.scale.len() != 1;
        let null = ptr::null();
        let (rotated, high, low, tile, columns) = match self {
            Self::Int8 {
                codes,
                row_scale,
                acc,
                ..
            } => {
                return status(
                    unsafe {
                        ampweave_convrot_project(
                            g.raw(),
                            g.blas,
                            g.read(codes),
                            g.read(row_scale),
                            weight,
                            scale,
                            bias,
                            out,
                            g.write(acc),
                            rows,
                            k,
                            n,
                            vector,
                        )
                    },
                    "INT8 ConvRot projection",
                );
            }
            Self::Matvec(rotated) => (g.read(rotated), null, null, ptr::null_mut(), 0),
            Self::Matmul {
                high,
                low,
                weights,
                columns,
            } => (null, g.read(high), g.read(low), g.write(weights), *columns),
            Self::ReferenceF32 {
                restored,
                unpacked,
                basis,
            } => {
                ensure!(matrix.k <= restored.len(), "short ConvRot FP32 workspace");
                return status(
                    unsafe {
                        ampweave_convrot_reference_f32(
                            g.raw(),
                            g.default_blas()?,
                            input,
                            weight,
                            scale,
                            bias,
                            out,
                            g.write(restored),
                            restored.len(),
                            g.write(unpacked),
                            unpacked.len(),
                            g.read(basis),
                            rows,
                            k,
                            n,
                            matrix.group.try_into()?,
                            vector,
                        )
                    },
                    "original-basis FP32 ConvRot projection",
                );
            }
        };
        status(
            unsafe {
                ampweave_convrot_weight_project(
                    g.raw(),
                    g.blas,
                    rotated,
                    high,
                    low,
                    weight,
                    scale,
                    bias,
                    out,
                    tile,
                    rows,
                    k,
                    n,
                    columns,
                    vector,
                )
            },
            "weight-only ConvRot projection",
        )
    }
}

impl Matrix {
    pub fn load(gpu: &Gpu, archive: &WeightArchive, name: &str) -> Result<Self> {
        Self::load_staged(gpu, archive, name, &mut Stager::new(gpu)?)
    }

    pub(super) fn load_staged(
        gpu: &Gpu,
        archive: &WeightArchive,
        name: &str,
        stage: &mut Stager<'_>,
    ) -> Result<Self> {
        let descriptor = format!("{name}.comfy_quant");
        let tag = archive.tensor(&descriptor)?;
        ensure!(
            tag.dtype == Dtype::U8 && tag.byte_len() < 4096,
            "invalid ConvRot tag"
        );
        let tag: Metadata = serde_json::from_slice(&archive.read(&descriptor)?)?;
        if tag.format == "asym_w4a8_int8" {
            return Self::load_w4a8(gpu, archive, name);
        }
        let group = tag.convrot_groupsize;
        ensure!(
            tag.format == "int8_tensorwise" && tag.convrot && matches!(group, 4 | 16 | 64 | 256),
            "unsupported ConvRot quantization"
        );
        let key = format!("{name}.weight");
        let weight = archive.tensor(&key)?;
        ensure!(
            weight.shape.len() == 2 && weight.dtype == Dtype::I8,
            "invalid ConvRot matrix"
        );
        let (n, k) = (weight.shape[0], weight.shape[1]);
        ensure!(
            (4..=65536).contains(&k)
                && k.is_multiple_of(group)
                && (4..=65536).contains(&n)
                && n.is_multiple_of(4),
            "unsupported ConvRot matrix dimensions"
        );
        let scale_key = format!("{name}.weight_scale");
        let scale = archive.tensor(&scale_key)?;
        let dims = scale.shape.as_slice();
        ensure!(
            scale.dtype == Dtype::F32
                && (matches!(dims, [] | [1] | [1, 1]) || dims == [n] || dims == [n, 1]),
            "invalid ConvRot scale shape"
        );
        let scale = floats(archive, &scale_key, dims)?;
        ensure!(
            scale.iter().all(|s| s.is_finite() && *s > 0.),
            "invalid ConvRot scale"
        );
        let bias = Self::bias(gpu, archive, name, n)?;
        let data = stage.upload(
            &mut archive.open_tensor(&key)?,
            weight.byte_len().try_into()?,
            |_| Ok(()),
        )?;
        Ok(Self {
            k,
            n,
            group,
            weight: Weights::Int8(data),
            scale: gpu.upload(&scale)?,
            bias,
        })
    }

    fn load_w4a8(gpu: &Gpu, archive: &WeightArchive, name: &str) -> Result<Self> {
        let packed = w4a8::PackedLinear::open(archive, name)?;
        let layout = packed.layout();
        let (k, n, group) = (layout.columns, layout.rows, layout.rotation_group);
        ensure!(
            (4..=65536).contains(&k)
                && (4..=65536).contains(&n)
                && n.is_multiple_of(4)
                && matches!(group, 4 | 16 | 64 | 256),
            "unsupported W4A8 ConvRot dimensions"
        );
        let rows = packed.read_rows(0..n)?;
        Ok(Self {
            k,
            n,
            group,
            weight: Weights::W4A8 {
                codes: gpu.upload(rows.packed())?,
                relative: gpu.upload(rows.relative_scales())?,
                table: gpu.upload(packed.decode_table().as_flattened())?,
                group: layout.quant_group.try_into()?,
            },
            scale: gpu.upload(rows.channel_scales())?,
            bias: Self::bias(gpu, archive, name, n)?,
        })
    }

    fn bias(
        gpu: &Gpu,
        archive: &WeightArchive,
        name: &str,
        n: usize,
    ) -> Result<Option<CudaSlice<u16>>> {
        let key = format!("{name}.bias");
        if !archive.tensors.contains_key(&key) {
            return Ok(None);
        }
        let words = floats(archive, &key, &[n])?
            .into_iter()
            .map(|v| bf16::from_f32(v).to_bits())
            .collect::<Vec<_>>();
        Ok(Some(gpu.upload(&words)?))
    }

    pub fn dimensions(&self) -> (usize, usize) {
        (self.k, self.n)
    }

    pub fn forward(&self, g: &Gpu, x: &CudaSlice<u16>, rows: usize) -> Result<CudaSlice<u16>> {
        let [result] = Self::forward_many(g, x, rows, [self])?;
        Ok(result)
    }

    /// Reuse an INT8 activation tile for projections with the same input and rotation.
    pub fn forward_many<const N: usize>(
        g: &Gpu,
        x: &CudaSlice<u16>,
        rows: usize,
        matrices: [&Self; N],
    ) -> Result<[CudaSlice<u16>; N]> {
        let first = matrices.first().context("no ConvRot projections")?;
        let width = matrices.iter().map(|m| m.n).fold(first.n, usize::max);
        let mut work = Workspace::new::<u16>(g, rows, first.k, width)?;
        let outputs = matrices
            .iter()
            .map(|m| {
                let words = rows
                    .checked_mul(m.n)
                    .context("ConvRot output size overflow")?;
                unsafe { g.overwritten::<u16>(words) }
            })
            .collect::<Result<Vec<_>>>()?;
        let mut outputs: [CudaSlice<u16>; N] = outputs
            .try_into()
            .ok()
            .context("ConvRot output count mismatch")?;
        Self::forward_into(g, x, rows, matrices, outputs.each_mut(), &mut work)?;
        Ok(outputs)
    }

    pub(super) fn forward_into<T: Activation, const N: usize>(
        g: &Gpu,
        x: &impl DevicePtr<T>,
        rows: usize,
        matrices: [&Self; N],
        outputs: [&mut impl DevicePtrMut<T>; N],
        w: &mut Workspace,
    ) -> Result<()> {
        Self::project(g, x, rows, matrices, outputs, w, false)
    }

    pub(super) fn forward_swiglu_into(
        &self,
        g: &Gpu,
        gate_and_up: &impl DevicePtr<u16>,
        rows: usize,
        output: &mut impl DevicePtrMut<u16>,
        w: &mut Workspace,
    ) -> Result<()> {
        Self::project(g, gate_and_up, rows, [self], [output], w, true)
    }

    fn project<T: Activation, const N: usize>(
        g: &Gpu,
        x: &impl DevicePtr<T>,
        rows: usize,
        matrices: [&Self; N],
        mut outputs: [&mut impl DevicePtrMut<T>; N],
        w: &mut Workspace,
        swiglu: bool,
    ) -> Result<()> {
        let first = matrices.first().context("no ConvRot projections")?;
        let (k, group) = (first.k, first.group);
        let input_width = k * if swiglu { 2 } else { 1 };
        let tile = rows.min(w.tile);
        ensure!(
            tile > 0
                && k <= w.k
                && input_width.checked_mul(rows) == Some(x.len())
                && (!swiglu || !T::FP32)
                && T::FP32 != matches!(w.buffers, Buffers::Int8 { .. }),
            "invalid ConvRot input span or workspace"
        );
        ensure!(
            matrices.iter().zip(&outputs).all(|(m, out)| {
                m.k == k
                    && m.group == group
                    && m.n.checked_mul(rows) == Some(out.len())
                    && m.n <= w.n
            }),
            "ConvRot projections do not share their input geometry or workspace"
        );
        for start in (0..rows).step_by(tile) {
            let count = (rows - start).min(tile).try_into()?;
            let input = g
                .read_view(x)
                .wrapping_byte_add(start * input_width * size_of::<T>());
            w.buffers
                .prepare(g, input, count, k.try_into()?, group.try_into()?, swiglu)?;
            for (m, out) in matrices.iter().zip(&mut outputs) {
                let dest = g
                    .write(&mut **out)
                    .wrapping_byte_add(start * m.n * size_of::<T>());
                w.buffers.project(g, m, input, dest, count)?;
            }
        }
        Ok(())
    }
}
