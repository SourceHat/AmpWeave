use super::{CacheWrite, IndexBatch, IndexCache, IndexOps, IndexQueries};
use crate::native::{
    Const, Gpu, Ptr,
    glm5::linear::{Matrix, Projections},
    status,
};
use ampweave_core::{
    deepseek::{AttentionLayout, Compression, Fp8IndexPages, LayerAttention},
    model::{Dtype, WeightArchive},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DeviceRepr};
use half::{bf16, f16};
use std::ops::Range;

const LATENT: usize = 512;
const HEAD: usize = Fp8IndexPages::HEAD;

#[cfg(test)]
mod draft_range_test;
#[cfg(test)]
mod output_groups_test;

unsafe extern "C" {
    fn ampweave_deepseek_unpack_groups(
        stream: Ptr,
        banks: *const [*const u16; 3],
        dense: Ptr,
        words: i32,
    ) -> i32;
    fn ampweave_deepseek_output_groups(
        stream: Ptr,
        dense: Const,
        input: Const,
        out: Ptr,
        scratch: Ptr,
        rows: i32,
    ) -> i32;

    fn ampweave_deepseek_draft_input(
        stream: Ptr,
        src: Const,
        dst: Ptr,
        scales: Ptr,
        rows: i32,
        width: i32,
    ) -> i32;

    fn ampweave_deepseek_index_cast(
        stream: Ptr,
        src: Const,
        dst: Ptr,
        count: usize,
        kind: i32,
    ) -> i32;
}

#[repr(i32)]
pub(super) enum Cast {
    Bf16ToHalf = 0,
    FloatToBf16 = 1,
    Bf16ToFloat = 2,
}

pub(super) fn cast<S: DeviceRepr, T: DeviceRepr>(
    gpu: &Gpu,
    x: &CudaSlice<S>,
    y: &mut CudaSlice<T>,
    count: usize,
    cast: Cast,
) -> Result<()> {
    cast_from(gpu, x, y, 0, count, cast)
}

fn cast_from<S: DeviceRepr, T: DeviceRepr>(
    gpu: &Gpu,
    x: &CudaSlice<S>,
    y: &mut CudaSlice<T>,
    start: usize,
    count: usize,
    cast: Cast,
) -> Result<()> {
    let widths = match cast {
        Cast::Bf16ToHalf => (2, 2),
        Cast::FloatToBf16 => (4, 2),
        Cast::Bf16ToFloat => (2, 4),
    };
    ensure!(
        count > 0
            && start <= x.len()
            && count <= (x.len() - start).min(y.len())
            && widths == (size_of::<S>(), size_of::<T>()),
        "invalid DeepSeek projection cast span"
    );
    status(
        unsafe {
            ampweave_deepseek_index_cast(
                gpu.raw(),
                gpu.read(x).wrapping_byte_add(start * size_of::<S>()),
                gpu.write(y),
                count,
                cast as i32,
            )
        },
        "DeepSeek projection dtype conversion",
    )
}

struct Key {
    projection: Matrix,
    gamma: Vec<u16>,
    mode: Compression,
}

/// Index-specific weights; consumers of a shared selection need no instance.
pub struct PackedIndexLayer {
    layer: usize,
    layout: LayerAttention,
    heads: usize,
    hidden: usize,
    rank: usize,
    epsilon: f32,
    query: Matrix,
    reducer: CudaSlice<u16>,
    key: Option<Key>,
}

pub struct IndexProjectionScratch {
    layer: usize,
    work: PackedWorkspace,
}

pub(super) struct PackedWorkspace {
    rows: usize,
    projection: Projections,
    input: CudaSlice<u16>,
    output: CudaSlice<f32>,
}

const GROUPS: usize = 8;
const GROUP_IN: usize = 4096;
const GROUP_OUT: usize = 1024;
const GROUP_VALUES: usize = GROUPS * GROUP_IN * GROUP_OUT;

pub(super) enum OutputGroups {
    Matrices(Vec<Matrix>),
    Resident(CudaSlice<u16>),
}

impl OutputGroups {
    pub(super) fn matrices(&self) -> &[Matrix] {
        match self {
            Self::Matrices(matrices) => matrices,
            Self::Resident(_) => &[],
        }
    }

    /// The unpacked layout is identical for the transient and retained path.
    fn unpack(&self, gpu: &Gpu, dense: &mut CudaSlice<u16>) -> Result<Option<usize>> {
        let groups = self.matrices();
        if groups.len() != GROUPS || dense.len() < GROUP_VALUES {
            return Ok(None);
        }
        let mut banks = [[std::ptr::null(); 3]; GROUPS];
        let mut words = 0;
        let mut released = 0;
        for (bank, matrix) in banks.iter_mut().zip(groups) {
            let Some(weight) = matrix.packed_weights() else {
                return Ok(None);
            };
            let Some((width, parts)) = weight.mul1_parts(gpu, GROUP_IN, GROUP_OUT) else {
                return Ok(None);
            };
            if !matches!(width, 64 | 96) || (words != 0 && words != width) {
                return Ok(None);
            }
            words = width;
            *bank = parts;
            released += weight.storage_bytes();
        }
        status(
            unsafe {
                ampweave_deepseek_unpack_groups(
                    gpu.raw(),
                    banks.as_ptr(),
                    gpu.write(dense),
                    words.try_into()?,
                )
            },
            "unpack DeepSeek grouped projections",
        )?;
        Ok(Some(released))
    }

    pub(super) fn retain(&mut self, gpu: &Gpu, room: &mut usize) -> Result<()> {
        let bytes = GROUP_VALUES * size_of::<u16>();
        if *room >= bytes && gpu.stable_fp16_matmul && self.matrices().len() == GROUPS {
            let mut dense = unsafe { gpu.overwritten(GROUP_VALUES)? };
            if let Some(released) = self.unpack(gpu, &mut dense)? {
                *self = Self::Resident(dense);
                *room -= bytes.saturating_sub(released);
            }
        }
        Ok(())
    }
}

impl PackedWorkspace {
    /// Pack all eight wo_a operations into the workspace already reserved for wq_b.
    pub(super) fn output_groups(
        &mut self,
        gpu: &Gpu,
        groups: &OutputGroups,
        attended: &CudaSlice<u16>,
        joined: &mut CudaSlice<u16>,
        rows: usize,
    ) -> Result<bool> {
        const K: usize = GROUP_IN;
        const N: usize = GROUP_OUT;
        if !gpu.stable_fp16_matmul
            || !(1..=4096).contains(&rows)
            || rows > self.rows
            || self.output.len() < rows * GROUPS * (K / 2 + N)
            || attended.len() != rows * GROUPS * K
            || joined.len() < rows * GROUPS * N
        {
            return Ok(false);
        }
        if self
            .projection
            .fitq_groups(gpu, groups.matrices(), attended, joined, rows)?
        {
            return Ok(true);
        }
        let dense = match groups {
            OutputGroups::Resident(dense) => dense,
            OutputGroups::Matrices(_) => {
                let scratch = self.projection.dense_scratch();
                if groups.unpack(gpu, scratch)?.is_none() {
                    return Ok(false);
                }
                &*scratch
            }
        };
        status(
            unsafe {
                ampweave_deepseek_output_groups(
                    gpu.raw(),
                    gpu.read(dense),
                    gpu.read(attended),
                    gpu.write(joined),
                    gpu.write(&mut self.output),
                    rows.try_into()?,
                )
            },
            "DeepSeek grouped output projection",
        )?;
        Ok(true)
    }

    pub(super) fn new(
        gpu: &Gpu,
        matrices: &[&Matrix],
        rows: usize,
        input: usize,
        output: usize,
    ) -> Result<Self> {
        ensure!(
            rows > 0 && input > 0 && output > 0,
            "empty DeepSeek projection workspace"
        );
        let span = |n| {
            rows.checked_mul(n)
                .context("DeepSeek projection span overflow")
        };
        Ok(Self {
            rows,
            projection: Projections::new(gpu, matrices, rows, true)?,
            input: unsafe { gpu.overwritten(span(input)?)? },
            output: unsafe { gpu.overwritten(span(output)?)? },
        })
    }

    pub(super) fn input(
        &mut self,
        gpu: &Gpu,
        x: &CudaSlice<u16>,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        self.input_rows(gpu, x, 0..rows, width)
    }

    pub(super) fn draft_input(
        &mut self,
        gpu: &Gpu,
        x: &CudaSlice<u16>,
        scales: &mut CudaSlice<f32>,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        ensure!(
            (1..=self.rows.min(scales.len())).contains(&rows)
                && width > 0
                && rows.checked_mul(width) == Some(x.len())
                && x.len() <= self.input.len(),
            "invalid DSpark projection input"
        );
        status(
            unsafe {
                ampweave_deepseek_draft_input(
                    gpu.raw(),
                    gpu.read(x),
                    gpu.write(&mut self.input),
                    gpu.write(scales),
                    rows.try_into()?,
                    width.try_into()?,
                )
            },
            "DSpark scaled projection input",
        )
    }

    pub(super) fn input_rows(
        &mut self,
        gpu: &Gpu,
        x: &CudaSlice<u16>,
        span: Range<usize>,
        width: usize,
    ) -> Result<()> {
        let rows = span.len();
        ensure!(
            rows > 0 && rows <= self.rows,
            "invalid DeepSeek projection row count"
        );
        let n = rows
            .checked_mul(width)
            .context("DeepSeek projection input overflow")?;
        let start = span
            .start
            .checked_mul(width)
            .context("DeepSeek projection offset overflow")?;
        cast_from(gpu, x, &mut self.input, start, n, Cast::Bf16ToHalf)
    }

    pub(super) fn bf16(
        &mut self,
        gpu: &Gpu,
        matrix: &Matrix,
        rows: usize,
        width: usize,
    ) -> Result<CudaSlice<u16>> {
        ensure!(
            rows > 0 && rows <= self.rows,
            "invalid DeepSeek projection output rows"
        );
        matrix.float(
            gpu,
            &mut self.projection,
            &self.input,
            &mut self.output,
            rows,
        )?;
        let n = rows
            .checked_mul(width)
            .context("DeepSeek projection output overflow")?;
        let mut y = unsafe { gpu.overwritten(n)? };
        cast(gpu, &self.output, &mut y, n, Cast::FloatToBf16)?;
        Ok(y)
    }

    pub(super) fn float(
        &mut self,
        gpu: &Gpu,
        matrix: &Matrix,
        rows: usize,
        width: usize,
    ) -> Result<CudaSlice<f32>> {
        ensure!(
            rows > 0 && rows <= self.rows,
            "invalid DeepSeek FP32 projection rows"
        );
        let n = rows
            .checked_mul(width)
            .context("DeepSeek FP32 output overflow")?;
        let mut y = unsafe { gpu.overwritten(n)? };
        matrix.float(gpu, &mut self.projection, &self.input, &mut y, rows)?;
        Ok(y)
    }
}

impl PackedIndexLayer {
    pub fn load(
        gpu: &Gpu,
        a: &WeightArchive,
        layout: &AttentionLayout,
        layer: usize,
    ) -> Result<Self> {
        let l = *layout
            .layers
            .get(layer)
            .filter(|l| l.selects_rows())
            .context("DeepSeek layer does not publish index choices")?;
        let prefix = format!("layers.{layer}.attn.indexer");
        let heads = layout.index_heads;
        let dim = heads * HEAD;
        let reducer = format!("{prefix}.weights_proj.weight");
        let bf16_reducer = a.fitq().is_some();
        a.require(
            &reducer,
            if bf16_reducer {
                Dtype::Bf16
            } else {
                Dtype::F16
            },
            &[heads, layout.hidden],
        )?;
        // The incumbent's unquantized projection runs with the model's BF16 dtype.
        let reduction = a
            .read_u16(&reducer)?
            .into_iter()
            .map(|x| {
                if bf16_reducer {
                    x
                } else {
                    bf16::from_f32(f16::from_bits(x).to_f32()).to_bits()
                }
            })
            .collect::<Vec<_>>();
        let key = if l.writes_kv() {
            let gamma = format!("{prefix}.k_norm.weight");
            a.require(&gamma, Dtype::Bf16, &[HEAD])?;
            Some(Key {
                projection: Matrix::load(gpu, a, &format!("{prefix}.wk"), LATENT, HEAD)?,
                gamma: a.read_u16(&gamma)?,
                mode: l
                    .shared
                    .context("DeepSeek key owner has no cache layout")?
                    .compression,
            })
        } else {
            None
        };
        Ok(Self {
            layer,
            layout: l,
            heads,
            hidden: layout.hidden,
            rank: layout.query_rank,
            epsilon: layout.epsilon,
            query: Matrix::load(gpu, a, &format!("{prefix}.wq_b"), layout.query_rank, dim)?,
            reducer: gpu.upload(&reduction)?,
            key,
        })
    }

    pub fn owners(&self) -> LayerAttention {
        self.layout
    }

    pub fn cache(&self, gpu: &Gpu, geometry: Fp8IndexPages) -> Result<IndexCache> {
        let k = self
            .key
            .as_ref()
            .context("DeepSeek index projection borrows its keys")?;
        IndexCache::new(gpu, geometry, k.mode, &k.gamma, self.epsilon)
    }

    pub fn scratch(&self, gpu: &Gpu, rows: usize) -> Result<IndexProjectionScratch> {
        let mut matrices = vec![&self.query];
        if let Some(key) = &self.key {
            matrices.push(&key.projection);
        }
        Ok(IndexProjectionScratch {
            layer: self.layer,
            work: PackedWorkspace::new(
                gpu,
                &matrices,
                rows,
                self.rank.max(LATENT),
                self.heads * HEAD,
            )?,
        })
    }

    fn packed(
        &self,
        gpu: &Gpu,
        work: &mut IndexProjectionScratch,
        matrix: &Matrix,
        x: &CudaSlice<u16>,
        input: usize,
        output: usize,
    ) -> Result<CudaSlice<u16>> {
        let rows = x.len() / input;
        ensure!(
            rows > 0 && x.len().is_multiple_of(input) && work.layer == self.layer,
            "invalid DeepSeek packed index input"
        );
        work.work.input(gpu, x, rows, input)?;
        work.work.bf16(gpu, matrix, rows, output)
    }

    /// Project the completed pre-RoPE latent supplied by the compressor.
    pub fn project_keys(
        &self,
        gpu: &Gpu,
        work: &mut IndexProjectionScratch,
        latent: &CudaSlice<u16>,
    ) -> Result<CudaSlice<u16>> {
        let key = self
            .key
            .as_ref()
            .context("DeepSeek index layer has no local keys")?;
        self.packed(gpu, work, &key.projection, latent, LATENT, HEAD)
    }

    pub fn write_keys(
        &self,
        gpu: &Gpu,
        work: &mut IndexProjectionScratch,
        ops: &IndexOps,
        cache: &mut IndexCache,
        latent: &CudaSlice<u16>,
        writes: &[Option<CacheWrite>],
    ) -> Result<()> {
        if writes.is_empty() {
            ensure!(latent.is_empty(), "unexpected DeepSeek latent rows");
            return Ok(());
        }
        let keys = self.project_keys(gpu, work, latent)?;
        ops.insert(gpu, cache, &keys, writes)
    }

    pub fn project_queries(
        &self,
        gpu: &Gpu,
        work: &mut IndexProjectionScratch,
        norm_query: &CudaSlice<u16>,
        hidden: &CudaSlice<u16>,
    ) -> Result<(CudaSlice<u16>, CudaSlice<f32>)> {
        self.project_query_rows(gpu, work, norm_query, hidden, false)
    }

    fn project_query_rows(
        &self,
        gpu: &Gpu,
        work: &mut IndexProjectionScratch,
        norm_query: &CudaSlice<u16>,
        hidden: &CudaSlice<u16>,
        verifying: bool,
    ) -> Result<(CudaSlice<u16>, CudaSlice<f32>)> {
        let rows = norm_query.len() / self.rank;
        ensure!(
            rows <= hidden.len() / self.hidden,
            "invalid DeepSeek index hidden span"
        );
        let q = self.packed(
            gpu,
            work,
            &self.query,
            norm_query,
            self.rank,
            self.heads * HEAD,
        )?;
        let n = rows * self.heads;
        let mut weights: CudaSlice<u16> = unsafe { gpu.overwritten(n)? };
        // cuBLAS rounds the narrow index-head reduction differently for
        // multiple rows. A single changed weight can reorder the top keys.
        let lanes = if verifying && rows > 1 {
            vec![1; rows]
        } else {
            Vec::new()
        };
        gpu.gemm_bf16_lanes(
            hidden,
            &self.reducer,
            &mut weights,
            (rows, self.hidden, self.heads),
            &lanes,
        )?;
        let mut promoted = unsafe { gpu.overwritten(n)? };
        cast(gpu, &weights, &mut promoted, n, Cast::Bf16ToFloat)?;
        Ok((q, promoted))
    }

    pub(super) fn prepare_verified<'batch>(
        &self,
        gpu: &Gpu,
        work: &mut IndexProjectionScratch,
        ops: &IndexOps,
        batch: &'batch IndexBatch,
        norm_query: &CudaSlice<u16>,
        hidden: &CudaSlice<u16>,
    ) -> Result<IndexQueries<'batch>> {
        let (q, w) = self.project_query_rows(gpu, work, norm_query, hidden, true)?;
        ops.prepare(gpu, batch, &q, &w, self.heads)
    }

    pub fn prepare<'batch>(
        &self,
        gpu: &Gpu,
        work: &mut IndexProjectionScratch,
        ops: &IndexOps,
        batch: &'batch IndexBatch,
        norm_query: &CudaSlice<u16>,
        hidden: &CudaSlice<u16>,
    ) -> Result<IndexQueries<'batch>> {
        let (q, w) = self.project_queries(gpu, work, norm_query, hidden)?;
        ops.prepare(gpu, batch, &q, &w, self.heads)
    }
}
