//! GPU-resident GGML projections with a shared scratch expansion for batches.

use super::{Const, Gpu, Ptr, status};
use ampweave_core::gguf::{Archive, WeightType};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtr, DeviceRepr};
unsafe extern "C" {
    fn ampweave_gguf_emulate_q8_1(stream: Ptr, input: Const, out: Ptr, count: usize) -> i32;
    fn ampweave_gguf_q8_gather_exact(
        stream: Ptr,
        weight: Const,
        ids: Const,
        out: Ptr,
        rows: i32,
        k: i32,
        n: i32,
        fp32: i32,
    ) -> i32;
    fn ampweave_gguf_gather(
        stream: Ptr,
        weight: Const,
        ids: Const,
        out: Ptr,
        rows: i32,
        k: i32,
        n: i32,
        quant: i32,
    ) -> i32;
    fn ampweave_gguf_score(
        stream: Ptr,
        weight: Const,
        input: Const,
        out: Ptr,
        rows: i32,
        k: i32,
        n: i32,
        quant: i32,
    ) -> i32;
    fn ampweave_gguf_score_workspace(rows: i32, k: i32) -> usize;
    fn ampweave_gguf_project_q8_tensor(
        stream: Ptr,
        weight: Const,
        input: Const,
        out: Ptr,
        work: Ptr,
        bytes: usize,
        rows: i32,
        k: i32,
        n: i32,
        tile: i32,
    ) -> i32;
    fn ampweave_gguf_repack_q8_tensor(stream: Ptr, weight: Const, dst: Ptr, k: i32, n: i32) -> i32;
    fn ampweave_gguf_project_q8_group_major(
        stream: Ptr,
        weight: Const,
        input: Const,
        out: Ptr,
        work: Ptr,
        bytes: usize,
        rows: i32,
        k: i32,
        n: i32,
    ) -> i32;
    fn ampweave_gguf_score_int8(
        stream: Ptr,
        weight: Const,
        input: Const,
        out: Ptr,
        work: Ptr,
        bytes: usize,
        rows: i32,
        k: i32,
        n: i32,
        quant: i32,
    ) -> i32;
    fn ampweave_gguf_dequant(
        stream: Ptr,
        weight: *const u8,
        dense: *mut u16,
        values: usize,
        quant: i32,
    ) -> i32;
    fn ampweave_gguf_dot(
        stream: Ptr,
        weight: *const u8,
        input: Const,
        output: *mut f32,
        k: i32,
        n: i32,
        quant: i32,
    ) -> i32;
    fn ampweave_gguf_q8_planes(stream: Ptr, src: Const, dst: Ptr, k: i32, n: i32) -> i32;
    fn ampweave_gguf_q8_fast_gemv(
        stream: Ptr,
        weight: Const,
        input: Const,
        output: Ptr,
        scratch: Ptr,
        scratch_bytes: usize,
        k: i32,
        n: i32,
    ) -> i32;
}

pub struct PackedLinear {
    k: usize,
    n: usize,
    quant: i32,
    blocks: CudaSlice<u8>,
}

/// Decode layout distinct from raw GGUF blocks and tensor-core tiles.
pub struct Q8Planes {
    pub k: usize,
    pub n: usize,
    pub(super) codes: CudaSlice<u8>,
}

impl Q8Planes {
    pub fn from_linear(gpu: &Gpu, w: &PackedLinear) -> Result<Self> {
        ensure!(w.quant == 8);
        let mut codes = gpu.zeros(w.blocks.len())?;
        status(
            unsafe {
                ampweave_gguf_q8_planes(
                    gpu.raw(),
                    gpu.read(&w.blocks),
                    gpu.write(&mut codes),
                    w.k.try_into()?,
                    w.n.try_into()?,
                )
            },
            "Q8 decode layout",
        )?;
        Ok(Self {
            k: w.k,
            n: w.n,
            codes,
        })
    }

    pub fn project(
        &self,
        gpu: &Gpu,
        input: &CudaSlice<f32>,
        output: &mut CudaSlice<f32>,
        scratch: &mut CudaSlice<u8>,
    ) -> Result<()> {
        ensure!(input.len() >= self.k && output.len() >= self.n);
        status(
            unsafe {
                ampweave_gguf_q8_fast_gemv(
                    gpu.raw(),
                    gpu.read(&self.codes),
                    gpu.read(input),
                    gpu.write(output),
                    gpu.write(scratch),
                    scratch.len(),
                    self.k.try_into()?,
                    self.n.try_into()?,
                )
            },
            "Q8 planar projection",
        )
    }
}

/// Shape of the output tile computed per warp by the Q8_0 projection.
#[derive(Clone, Copy, Debug)]
#[repr(i32)]
pub enum Q8Tile {
    R16C8 = 0,
    R16C16,
    R32C16,
    R16C32,
    R32C32,
}

/// Q8_0 codes and scales grouped by input block for aligned tensor core reads.
pub struct Q8TensorLinear {
    k: usize,
    n: usize,
    blocks: CudaSlice<u8>,
}

impl Q8TensorLinear {
    pub fn apply(
        &self,
        gpu: &Gpu,
        input: &CudaSlice<u16>,
        out: &mut CudaSlice<u16>,
        scratch: &mut CudaSlice<u8>,
        rows: usize,
    ) -> Result<()> {
        ensure!(
            rows <= (input.len() / self.k).min(out.len() / self.n)
                && scratch.len() >= PackedLinear::q8_tensor_scratch_bytes(rows, self.k)?,
            "invalid aligned Q8 tensor projection spans"
        );
        let bytes = scratch.len();
        status(
            unsafe {
                ampweave_gguf_project_q8_group_major(
                    gpu.raw(),
                    gpu.read(&self.blocks),
                    gpu.read(input),
                    gpu.write(out),
                    gpu.write(scratch),
                    bytes,
                    rows.try_into()?,
                    self.k.try_into()?,
                    self.n.try_into()?,
                )
            },
            "aligned Q8_0 tensor core projection",
        )
    }
}

impl PackedLinear {
    pub(crate) fn device_address(&self, gpu: &Gpu) -> u64 {
        self.blocks.device_ptr(&gpu.stream).0 as u64
    }

    pub(crate) fn packed_blocks(&self) -> &CudaSlice<u8> {
        &self.blocks
    }

    pub fn input_size(&self) -> usize {
        self.k
    }

    pub fn output_size(&self) -> usize {
        self.n
    }

    pub(crate) fn q8_project_many(
        gpu: &Gpu,
        weights: &[&PackedLinear],
        input: &CudaSlice<f32>,
        input_f16: &mut CudaSlice<u16>,
        outputs: &mut [&mut CudaSlice<f32>],
    ) -> Result<bool> {
        if weights.is_empty()
            || weights.len() != outputs.len()
            || weights.iter().any(|w| w.quant != 8 || w.k % 256 != 0)
        {
            return Ok(false);
        }
        let k = weights[0].k;
        if weights.iter().any(|w| w.k != k) || input.len() < k {
            return Ok(false);
        }
        if weights.len() != 3 {
            return Ok(false);
        }
        for (weight, output) in weights.iter().zip(outputs.iter_mut()) {
            if output.len() < weight.n {
                return Ok(false);
            }
        }
        gpu.mistral5_f32_to_f16(input, input_f16, k)?;
        let (first, rest) = outputs.split_at_mut(1);
        let (second, third) = rest.split_at_mut(1);
        gpu.gguf_q8_project_many(
            [
                weights[0].packed_blocks(),
                weights[1].packed_blocks(),
                weights[2].packed_blocks(),
            ],
            input_f16,
            first[0],
            second[0],
            third[0],
            k,
        )?;
        Ok(true)
    }

    pub fn q8_tensor_scratch_bytes(rows: usize, max_width: usize) -> Result<usize> {
        ensure!((1..=4096).contains(&rows), "invalid Q8 tensor batch");
        let row_bytes = unsafe { ampweave_gguf_score_workspace(1, max_width.try_into()?) };
        ensure!(row_bytes > 0, "invalid Q8 tensor input width");
        rows.checked_mul(row_bytes)
            .context("Q8 tensor scratch overflow")
    }

    pub fn apply_q8_tensor(
        &self,
        gpu: &Gpu,
        input: &CudaSlice<u16>,
        out: &mut CudaSlice<u16>,
        scratch: &mut CudaSlice<u8>,
        rows: usize,
    ) -> Result<()> {
        self.apply_q8_tensor_tile(gpu, input, out, scratch, rows, Q8Tile::R16C8)
    }

    pub fn apply_q8_tensor_tile(
        &self,
        gpu: &Gpu,
        input: &CudaSlice<u16>,
        out: &mut CudaSlice<u16>,
        scratch: &mut CudaSlice<u8>,
        rows: usize,
        tile: Q8Tile,
    ) -> Result<()> {
        ensure!(
            self.quant == 8
                && rows <= (input.len() / self.k).min(out.len() / self.n)
                && scratch.len() >= Self::q8_tensor_scratch_bytes(rows, self.k)?,
            "invalid Q8 tensor projection spans"
        );
        let bytes = scratch.len();
        status(
            unsafe {
                ampweave_gguf_project_q8_tensor(
                    gpu.raw(),
                    gpu.read(&self.blocks),
                    gpu.read(input),
                    gpu.write(out),
                    gpu.write(scratch),
                    bytes,
                    rows.try_into()?,
                    self.k.try_into()?,
                    self.n.try_into()?,
                    tile as i32,
                )
            },
            "Q8_0 tensor core projection",
        )
    }

    pub fn repack_q8_tensor(&self, gpu: &Gpu) -> Result<Q8TensorLinear> {
        ensure!(self.quant == 8, "aligned tensor core weights require Q8_0");
        let mut blocks = gpu.zeros(self.blocks.len())?;
        status(
            unsafe {
                ampweave_gguf_repack_q8_tensor(
                    gpu.raw(),
                    gpu.read(&self.blocks),
                    gpu.write(&mut blocks),
                    self.k.try_into()?,
                    self.n.try_into()?,
                )
            },
            "repack aligned Q8_0 weights",
        )?;
        Ok(Q8TensorLinear {
            k: self.k,
            n: self.n,
            blocks,
        })
    }

    pub(super) fn emulate_q8_1(
        &self,
        gpu: &Gpu,
        input: &CudaSlice<u16>,
        out: &mut CudaSlice<u16>,
        rows: usize,
    ) -> Result<()> {
        ensure!(
            self.quant == 8 && rows > 0 && rows <= input.len().min(out.len()) / self.k,
            "invalid GGUF reference activation spans"
        );
        status(
            unsafe {
                ampweave_gguf_emulate_q8_1(
                    gpu.raw(),
                    gpu.read(input),
                    gpu.write(out),
                    rows * self.k,
                )
            },
            "GGUF reference activation rounding",
        )
    }

    pub(super) fn gather_q8_exact<T: DeviceRepr>(
        &self,
        gpu: &Gpu,
        ids: &CudaSlice<i32>,
        out: &mut CudaSlice<T>,
    ) -> Result<()> {
        let width = size_of::<T>();
        ensure!(
            self.quant == 8
                && matches!(width, 2 | 4)
                && !ids.is_empty()
                && ids.len() <= out.len() / self.k,
            "invalid Q8_0 embedding spans"
        );
        status(
            unsafe {
                ampweave_gguf_q8_gather_exact(
                    gpu.raw(),
                    gpu.read(&self.blocks),
                    gpu.read(ids),
                    gpu.write(out),
                    ids.len().try_into()?,
                    self.k.try_into()?,
                    self.n.try_into()?,
                    i32::from(width == 4),
                )
            },
            "GGUF Q8_0 row gather",
        )
    }

    pub fn load(gpu: &Gpu, archive: &Archive, name: &str) -> Result<Self> {
        let tensor = archive
            .tensors()
            .get(name)
            .context("missing GGUF projection")?;
        ensure!(tensor.dimensions.len() == 2, "expected a GGUF matrix");
        Self::quant_id(tensor.ty)?;
        let mut packed = vec![0; tensor.bytes.try_into()?];
        archive.read_range(name, 0, &mut packed)?;
        Self::upload(
            gpu,
            tensor.ty,
            tensor.dimensions[0].try_into()?,
            tensor.dimensions[1].try_into()?,
            &packed,
        )
    }

    fn quant_id(ty: WeightType) -> Result<i32> {
        ty.projection_type()
            .with_context(|| format!("unsupported GGUF projection type {}", ty.name()))
    }

    pub fn upload(gpu: &Gpu, ty: WeightType, k: usize, n: usize, packed: &[u8]) -> Result<Self> {
        Self::from_blocks(ty, k, n, gpu.upload(packed)?)
    }

    pub(super) fn from_blocks(
        ty: WeightType,
        k: usize,
        n: usize,
        blocks: CudaSlice<u8>,
    ) -> Result<Self> {
        let quant = Self::quant_id(ty)?;
        let (values, bytes) = ty.block();
        let (values, bytes) = (values as usize, bytes as usize);
        ensure!(
            k > 0
                && n > 0
                && k.is_multiple_of(values)
                && k <= i32::MAX as usize
                && n <= i32::MAX as usize
                && k.checked_mul(n)
                    .and_then(|size| (size / values).checked_mul(bytes))
                    == Some(blocks.len()),
            "invalid packed GGUF matrix span"
        );
        Ok(Self {
            k,
            n,
            quant,
            blocks,
        })
    }

    pub(super) fn gather(
        &self,
        gpu: &Gpu,
        ids: &CudaSlice<i32>,
        out: &mut CudaSlice<u16>,
    ) -> Result<()> {
        ensure!(
            !ids.is_empty() && ids.len() <= out.len() / self.k,
            "invalid GGUF embedding spans"
        );
        status(
            unsafe {
                ampweave_gguf_gather(
                    gpu.raw(),
                    gpu.read(&self.blocks),
                    gpu.read(ids),
                    gpu.write(out),
                    ids.len().try_into()?,
                    self.k.try_into()?,
                    self.n.try_into()?,
                    self.quant,
                )
            },
            "GGUF packed embeddings",
        )
    }

    pub fn gather_rows(
        &self,
        gpu: &Gpu,
        ids: &CudaSlice<i32>,
        out: &mut CudaSlice<u16>,
    ) -> Result<()> {
        self.gather(gpu, ids, out)
    }

    pub(super) fn score(
        &self,
        gpu: &Gpu,
        input: &CudaSlice<u16>,
        rows: usize,
        int8_decode: bool,
    ) -> Result<CudaSlice<f32>> {
        ensure!(
            rows > 0 && rows <= input.len() / self.k,
            "invalid GGUF output head spans"
        );
        let mut out = gpu.zeros(rows.checked_mul(self.n).context("GGUF score overflow")?)?;
        let k = self.k.try_into()?;
        let n = self.n.try_into()?;
        // The CUDA head takes up to four rows, including the target row.
        // Speculative verification may add more rows than a whole decode batch.
        const TILE: usize = 4;
        let mut scratch = if int8_decode {
            let bytes = unsafe { ampweave_gguf_score_workspace(rows.min(TILE) as i32, k) };
            ensure!(bytes > 0, "invalid GGUF output head workspace");
            Some((gpu.zeros::<u8>(bytes)?, bytes))
        } else {
            None
        };
        for first in (0..rows).step_by(TILE) {
            let end = rows.min(first + TILE);
            let x = gpu.read_view(&input.slice(first * self.k..end * self.k));
            let y = gpu.write(&mut out.slice_mut(first * self.n..end * self.n));
            let count = (end - first) as i32;
            let weight = gpu.read(&self.blocks);
            let code = unsafe {
                if let Some((work, bytes)) = &mut scratch {
                    ampweave_gguf_score_int8(
                        gpu.raw(),
                        weight,
                        x,
                        y,
                        gpu.write(work),
                        *bytes,
                        count,
                        k,
                        n,
                        self.quant,
                    )
                } else {
                    ampweave_gguf_score(gpu.raw(), weight, x, y, count, k, n, self.quant)
                }
            };
            status(code, "GGUF packed output head")?;
        }
        Ok(out)
    }

    /// Expand into the caller's shared scratch matrix in output-major order.
    pub fn dequant(&self, gpu: &Gpu, dense: &mut CudaSlice<u16>) -> Result<()> {
        let elements = self.k * self.n;
        ensure!(dense.len() >= elements, "GGUF matrix scratch is too short");
        status(
            unsafe {
                ampweave_gguf_dequant(
                    gpu.raw(),
                    gpu.read(&self.blocks).cast(),
                    gpu.write(dense).cast(),
                    elements,
                    self.quant,
                )
            },
            "GGUF matrix dequantization",
        )
    }

    pub fn apply(
        &self,
        gpu: &Gpu,
        x: &CudaSlice<u16>,
        y: &mut CudaSlice<f32>,
        rows: usize,
        dense: &mut CudaSlice<u16>,
    ) -> Result<()> {
        ensure!(
            rows > 0 && rows <= x.len() / self.k && rows <= y.len() / self.n,
            "invalid GGUF projection spans"
        );
        if rows == 1 {
            return status(
                unsafe {
                    ampweave_gguf_dot(
                        gpu.raw(),
                        gpu.read(&self.blocks).cast(),
                        gpu.read(x),
                        gpu.write(y).cast(),
                        self.k.try_into()?,
                        self.n.try_into()?,
                        self.quant,
                    )
                },
                "GGUF fused matrix vector product",
            );
        }
        self.dequant(gpu, dense)?;
        gpu.gemm(x, dense, y, (rows, self.k, self.n), true, true)
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires one allocated CUDA device"]
fn verifier_head_preserves_rows_across_four_row_tiles() -> Result<()> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    let gpu = Gpu::open_ampweave(&uuid)?;
    let (k, n) = (256, 32);
    let mut blocks = Vec::new();
    for column in 0..n {
        for _ in 0..k / 32 {
            blocks.extend(half::f16::from_f32(0.125).to_le_bytes());
            blocks.extend([column as u8 + 1; 32]);
        }
    }
    let head = PackedLinear::upload(&gpu, WeightType::Q8_0, k, n, &blocks)?;
    let x: Vec<u16> = (0..9 * k)
        .map(|i| half::bf16::from_f32((i / k + 1) as f32).to_bits())
        .collect();
    let input = gpu.upload(&x)?;
    for int8 in [false, true] {
        let mut expected = Vec::new();
        for row in x.chunks_exact(k) {
            let one = head.score(&gpu, &gpu.upload(row)?, 1, int8)?;
            expected.extend(gpu.download(&one)?);
        }
        ensure!(expected[0] > 0. && expected[0] != expected[8 * n]);
        for rows in [4, 5, 6, 8, 9] {
            let out = head.score(&gpu, &input, rows, int8)?;
            assert_eq!(gpu.download(&out)?, expected[..rows * n]);
        }
    }
    Ok(())
}
