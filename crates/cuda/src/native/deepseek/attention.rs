use super::{
    LatentPages, SlotSelection, WindowCache,
    projection::{OutputGroups, PackedWorkspace},
    window::PreparedWindow,
};
use crate::native::{
    Const, Gpu, Ptr,
    glm5::linear::{Matrix, floats},
    status,
};
use ampweave_core::{
    deepseek::{AttentionLayout, Fp8MlaPages, LayerAttention, Rotary, WindowPlan, WindowShape},
    model::{Dtype, WeightArchive},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;

const HEAD: usize = Fp8MlaPages::HEAD;

unsafe extern "C" {
    fn ampweave_deepseek_attention_norm(
        stream: Ptr,
        q: Ptr,
        kv: Ptr,
        q_gamma: Const,
        kv_gamma: Const,
        rows: i32,
        rank: i32,
        eps: f32,
    ) -> i32;
    fn ampweave_deepseek_attention_rope(
        stream: Ptr,
        x: Ptr,
        positions: Const,
        frequency: Const,
        rows: i32,
        heads: i32,
        inverse: i32,
    ) -> i32;
    fn ampweave_deepseek_attention_columns(
        stream: Ptr,
        src: Const,
        dst: Ptr,
        rows: i32,
        width: i32,
        source_stride: i32,
        dst_stride: i32,
    ) -> i32;
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Geometry {
    hidden: usize,
    heads: usize,
    query_rank: usize,
    output_rank: usize,
    groups: usize,
    window: usize,
}

impl Geometry {
    fn heads_width(self) -> usize {
        self.heads * HEAD
    }
    fn group_width(self) -> usize {
        self.heads_width() / self.groups
    }
    fn output_width(self) -> usize {
        self.output_rank * self.groups
    }
}

/// One original DeepSeek attention branch. Packed tensors stay packed between
/// forwards; scratch for reconstruction and matmul is shared across layers.
pub struct PackedAttention {
    layer: LayerAttention,
    shape: Geometry,
    query_in: Matrix,
    query_out: Matrix,
    window_key: Matrix,
    group_out: OutputGroups,
    output: Matrix,
    q_norm: CudaSlice<u16>,
    k_norm: CudaSlice<u16>,
    frequency: CudaSlice<f32>,
    context: usize,
    sinks: CudaSlice<f32>,
    epsilon: f32,
}

pub struct AttentionScratch {
    shape: Geometry,
    rows: usize,
    projection: PackedWorkspace,
    group: CudaSlice<u16>,
    joined: CudaSlice<u16>,
}

pub struct AttentionInput<'batch> {
    batch: AttentionBatch<'batch>,
    owner: usize,
    normalized_query: CudaSlice<u16>,
    rotated_query: CudaSlice<u16>,
    normalized_key: CudaSlice<u16>,
}

enum AttentionBatch<'batch> {
    Standalone(&'batch WindowPlan, CudaSlice<u32>),
    Prepared(&'batch PreparedWindow<'batch>),
}

impl AttentionBatch<'_> {
    fn plan(&self) -> &WindowPlan {
        match self {
            Self::Standalone(plan, _) => plan,
            Self::Prepared(batch) => batch.plan(),
        }
    }

    fn positions(&self) -> &CudaSlice<u32> {
        match self {
            Self::Standalone(_, positions) => positions,
            Self::Prepared(batch) => batch.positions(),
        }
    }
}

impl AttentionInput<'_> {
    pub fn normalized_query(&self) -> &CudaSlice<u16> {
        &self.normalized_query
    }
    pub fn rotated_query(&self) -> &CudaSlice<u16> {
        &self.rotated_query
    }
    pub fn normalized_key(&self) -> &CudaSlice<u16> {
        &self.normalized_key
    }
}

impl PackedAttention {
    pub(super) fn retain_bases(&mut self, gpu: &Gpu, room: &mut usize) -> Result<()> {
        for matrix in [
            &mut self.query_out,
            &mut self.output,
            &mut self.query_in,
            &mut self.window_key,
        ] {
            matrix.retain_basis(gpu, room)?;
        }
        Ok(())
    }

    pub(super) fn retain_output_groups(&mut self, gpu: &Gpu, room: &mut usize) -> Result<()> {
        self.group_out.retain(gpu, room)
    }

    pub fn load(
        gpu: &Gpu,
        weights: &WeightArchive,
        layout: &AttentionLayout,
        rotary: &Rotary,
        index: usize,
    ) -> Result<Self> {
        let layer = *layout
            .layers
            .get(index)
            .context("invalid DeepSeek attention layer")?;
        Self::load_named(
            gpu,
            weights,
            layout,
            rotary,
            layer,
            &format!("layers.{index}.attn"),
        )
    }

    pub(super) fn load_named(
        gpu: &Gpu,
        weights: &WeightArchive,
        layout: &AttentionLayout,
        rotary: &Rotary,
        layer: LayerAttention,
        prefix: &str,
    ) -> Result<Self> {
        let h = layout.hidden;
        let r = layout.query_rank;
        let d = layout.head_dim;
        let shape = Geometry {
            hidden: h,
            heads: layout.query_heads,
            query_rank: r,
            output_rank: layout.output_rank,
            groups: layout.output_groups,
            window: layout.window,
        };
        ensure!(
            d == HEAD
                && layout.rotary_dim == Fp8MlaPages::ROTARY
                && shape.groups > 0
                && shape.heads > 0
                && shape.heads.is_multiple_of(shape.groups)
                && layout.context <= rotary.context(),
            "unsupported packed DeepSeek attention layout"
        );
        let matrix =
            |name: &str, k, n| Matrix::load(gpu, weights, &format!("{prefix}.{name}"), k, n);
        let norm = |suffix: &str, width| -> Result<CudaSlice<u16>> {
            let name = format!("{prefix}.{suffix}");
            weights.require(&name, Dtype::Bf16, &[width])?;
            gpu.upload(&weights.read_u16(&name)?)
        };
        let sink = format!("{prefix}.attn_sink");
        weights.require(&sink, Dtype::F32, &[shape.heads])?;
        let sinks = gpu.upload(&floats(weights, &sink, &[shape.heads])?)?;
        let group_out = if weights.fitq().is_some() {
            Matrix::grouped_output(
                gpu,
                weights,
                &format!("{prefix}.wo_a.weight"),
                shape.group_width(),
                shape.output_rank,
                shape.groups,
            )?
        } else {
            (0..shape.groups)
                .map(|g| {
                    matrix(
                        &format!("wo_a.slice.{g}"),
                        shape.group_width(),
                        shape.output_rank,
                    )
                })
                .collect::<Result<Vec<_>>>()?
        };
        Ok(Self {
            layer,
            shape,
            query_in: matrix("wq_a", h, r)?,
            query_out: matrix("wq_b", r, shape.heads_width())?,
            window_key: matrix("wkv", h, HEAD)?,
            group_out: OutputGroups::Matrices(group_out),
            output: matrix("wo_b", shape.output_width(), h)?,
            q_norm: norm("q_norm.weight", r)?,
            k_norm: norm("kv_norm.weight", HEAD)?,
            frequency: gpu.upload(rotary.inv_freq(layer.shared.is_some()))?,
            context: layout.context,
            sinks,
            epsilon: layout.epsilon,
        })
    }

    pub fn layout(&self) -> LayerAttention {
        self.layer
    }

    pub fn window(
        &self,
        gpu: &Gpu,
        shape: WindowShape,
        page: usize,
        rotary: &Rotary,
    ) -> Result<WindowCache> {
        ensure!(
            shape.width() == self.shape.window && shape.context() <= self.context,
            "DeepSeek rolling window does not match this layer"
        );
        WindowCache::new(gpu, shape, page, rotary, self.layer.shared.is_some())
    }

    /// Layers with the same geometry can reuse one workspace for the batch.
    pub fn scratch(gpu: &Gpu, layers: &[&Self], rows: usize) -> Result<AttentionScratch> {
        let shape = layers
            .first()
            .context("empty DeepSeek attention workspace")?
            .shape;
        ensure!(
            layers.iter().all(|l| l.shape == shape),
            "DeepSeek attention workspace geometry differs"
        );
        let mut matrices = Vec::new();
        for l in layers {
            matrices.extend([&l.query_in, &l.query_out, &l.window_key, &l.output]);
            matrices.extend(l.group_out.matrices());
        }
        let input = shape
            .hidden
            .max(shape.group_width())
            .max(shape.output_width())
            .max(shape.query_rank);
        let output = shape
            .heads_width()
            .max(shape.hidden)
            .max(shape.query_rank)
            .max(shape.output_rank);
        let span = |n| {
            rows.checked_mul(n)
                .context("DeepSeek attention scratch overflow")
        };
        Ok(AttentionScratch {
            shape,
            rows,
            projection: PackedWorkspace::new(gpu, &matrices, rows, input, output)?,
            group: unsafe { gpu.overwritten(span(shape.group_width())?)? },
            joined: unsafe { gpu.overwritten(span(shape.output_width())?)? },
        })
    }

    fn check(&self, work: &AttentionScratch, rows: usize) -> Result<()> {
        ensure!(
            work.shape == self.shape
                && rows > 0
                && rows <= work.rows
                && rows <= i32::MAX as usize / self.shape.heads,
            "invalid DeepSeek attention workspace geometry"
        );
        Ok(())
    }

    fn rotate(
        &self,
        gpu: &Gpu,
        x: &mut CudaSlice<u16>,
        positions: &CudaSlice<u32>,
        inverse: bool,
    ) -> Result<()> {
        ensure!(
            positions.len().checked_mul(self.shape.heads_width()) == Some(x.len()),
            "invalid DeepSeek rotary query span"
        );
        status(
            unsafe {
                ampweave_deepseek_attention_rope(
                    gpu.raw(),
                    gpu.write(x),
                    gpu.read(positions),
                    gpu.read(&self.frequency),
                    positions.len().try_into()?,
                    self.shape.heads.try_into()?,
                    inverse.into(),
                )
            },
            "DeepSeek attention rotary",
        )
    }

    pub fn project_input<'batch>(
        &self,
        gpu: &Gpu,
        work: &mut AttentionScratch,
        plan: &'batch WindowPlan,
        hidden: &CudaSlice<u16>,
    ) -> Result<AttentionInput<'batch>> {
        let positions = gpu.upload(plan.positions())?;
        self.project(
            gpu,
            work,
            AttentionBatch::Standalone(plan, positions),
            hidden,
        )
    }

    pub(super) fn project_prepared<'batch>(
        &self,
        gpu: &Gpu,
        work: &mut AttentionScratch,
        batch: &'batch PreparedWindow<'batch>,
        hidden: &CudaSlice<u16>,
    ) -> Result<AttentionInput<'batch>> {
        self.project(gpu, work, AttentionBatch::Prepared(batch), hidden)
    }

    fn project<'batch>(
        &self,
        gpu: &Gpu,
        work: &mut AttentionScratch,
        batch: AttentionBatch<'batch>,
        hidden: &CudaSlice<u16>,
    ) -> Result<AttentionInput<'batch>> {
        let plan = batch.plan();
        let rows = plan.positions().len();
        let shape = self.shape;
        self.check(work, rows)?;
        ensure!(
            hidden.len() >= rows * shape.hidden
                && plan.shape().width() == shape.window
                && plan.shape().context() <= self.context,
            "invalid DeepSeek attention input"
        );
        let work = &mut work.projection;
        work.input(gpu, hidden, rows, shape.hidden)?;
        let mut q = work.bf16(gpu, &self.query_in, rows, shape.query_rank)?;
        let mut kv = work.bf16(gpu, &self.window_key, rows, HEAD)?;
        status(
            unsafe {
                ampweave_deepseek_attention_norm(
                    gpu.raw(),
                    gpu.write(&mut q),
                    gpu.write(&mut kv),
                    gpu.read(&self.q_norm),
                    gpu.read(&self.k_norm),
                    rows.try_into()?,
                    shape.query_rank.try_into()?,
                    self.epsilon,
                )
            },
            "DeepSeek query and key RMSNorm",
        )?;
        work.input(gpu, &q, rows, shape.query_rank)?;
        let mut query = work.bf16(gpu, &self.query_out, rows, shape.heads_width())?;
        // Whatever the selected cache layout, this checkpoint does not apply
        // another RMSNorm across the expanded query heads.
        self.rotate(gpu, &mut query, batch.positions(), false)?;
        #[cfg(test)]
        {
            use super::pipeline::verification_trace::snapshot;
            snapshot(gpu, rows, hidden, shape.hidden)?;
            snapshot(gpu, rows, &q, shape.query_rank)?;
            snapshot(gpu, rows, &kv, HEAD)?;
            snapshot(gpu, rows, &query, shape.heads_width())?;
        }
        Ok(AttentionInput {
            batch,
            owner: self.layer.layer,
            normalized_query: q,
            rotated_query: query,
            normalized_key: kv,
        })
    }

    pub fn project_output(
        &self,
        gpu: &Gpu,
        work: &mut AttentionScratch,
        input: &AttentionInput<'_>,
        mut attended: CudaSlice<u16>,
    ) -> Result<CudaSlice<u16>> {
        let positions = input.batch.positions();
        let rows = positions.len();
        let shape = self.shape;
        self.check(work, rows)?;
        ensure!(
            input.owner == self.layer.layer,
            "DeepSeek attention input belongs to another layer"
        );
        self.rotate(gpu, &mut attended, positions, true)?;
        #[cfg(test)]
        super::pipeline::verification_trace::snapshot(gpu, rows, &attended, shape.heads_width())?;
        if (shape.groups, shape.group_width(), shape.output_rank) != (8, 4096, 1024)
            || !work.projection.output_groups(
                gpu,
                &self.group_out,
                &attended,
                &mut work.joined,
                rows,
            )?
        {
            let o = gpu.read(&attended);
            let group_in = shape.group_width();
            let joined = gpu.write(&mut work.joined);
            let rows_i32 = rows.try_into()?;
            let group_i32 = group_in.try_into()?;
            let heads_width = shape.heads_width().try_into()?;
            let rank_i32 = shape.output_rank.try_into()?;
            let combined = shape.output_width().try_into()?;
            ensure!(
                !self.group_out.matrices().is_empty(),
                "incompatible resident output geometry"
            );
            for (g, matrix) in self.group_out.matrices().iter().enumerate() {
                status(
                    unsafe {
                        ampweave_deepseek_attention_columns(
                            gpu.raw(),
                            o.wrapping_byte_add(g * group_in * 2),
                            gpu.write(&mut work.group),
                            rows_i32,
                            group_i32,
                            heads_width,
                            group_i32,
                        )
                    },
                    "gather DeepSeek output group",
                )?;
                work.projection.input(gpu, &work.group, rows, group_in)?;
                let small = work.projection.bf16(gpu, matrix, rows, shape.output_rank)?;
                status(
                    unsafe {
                        ampweave_deepseek_attention_columns(
                            gpu.raw(),
                            gpu.read(&small),
                            joined.wrapping_byte_add(g * shape.output_rank * 2),
                            rows_i32,
                            rank_i32,
                            rank_i32,
                            combined,
                        )
                    },
                    "join DeepSeek output groups",
                )?;
            }
        }
        #[cfg(test)]
        super::pipeline::verification_trace::snapshot(
            gpu,
            rows,
            &work.joined,
            shape.output_width(),
        )?;
        work.projection
            .input(gpu, &work.joined, rows, shape.output_width())?;
        work.projection.bf16(gpu, &self.output, rows, shape.hidden)
    }

    pub(super) fn project_context_key(
        &self,
        gpu: &Gpu,
        work: &mut AttentionScratch,
        hidden: &CudaSlice<u16>,
        rows: usize,
    ) -> Result<CudaSlice<u16>> {
        self.check(work, rows)?;
        work.projection
            .input(gpu, hidden, rows, self.shape.hidden)?;
        let mut key = work.projection.bf16(gpu, &self.window_key, rows, HEAD)?;
        super::draft::norm(gpu, &mut key, &self.k_norm, rows, self.epsilon)?;
        Ok(key)
    }

    pub(super) fn attend_draft(
        &self,
        gpu: &Gpu,
        work: &mut AttentionScratch,
        query: &AttentionInput<'_>,
        pages: &LatentPages,
        keys: &[&[super::SparseKey]],
    ) -> Result<CudaSlice<u16>> {
        let attended = pages.attend(
            gpu,
            None,
            &query.rotated_query,
            keys,
            &self.sinks,
            (HEAD as f32).sqrt().recip(),
        )?;
        self.project_output(gpu, work, query, attended)
    }

    /// Run the exact sliding-window plus selected compressed keys and project
    /// the result. A caller can stage more rows than it commits to the ring.
    pub fn finish(
        &self,
        gpu: &Gpu,
        work: &mut AttentionScratch,
        input: &AttentionInput<'_>,
        window: &mut WindowCache,
        shared: Option<(&LatentPages, &SlotSelection<'_>)>,
        accepted: &[usize],
    ) -> Result<CudaSlice<u16>> {
        ensure!(
            input.owner == self.layer.layer,
            "DeepSeek attention input belongs to another layer"
        );
        ensure!(
            match (self.layer.shared, shared) {
                (None, None) => true,
                (Some(mode), Some((_, selected))) =>
                    selected.matches(mode.compression, input.batch.plan().positions()),
                _ => false,
            },
            "DeepSeek compressed selection does not match the window batch"
        );
        let staged = match &input.batch {
            AttentionBatch::Standalone(plan, _) => {
                window.stage(gpu, plan, &input.normalized_key)?
            }
            AttentionBatch::Prepared(batch) => {
                window.stage_prepared(gpu, batch, &input.normalized_key)?
            }
        };
        let o = staged.attend(
            gpu,
            &input.rotated_query,
            shared,
            &self.sinks,
            (HEAD as f32).sqrt().recip(),
        )?;
        let output = self.project_output(gpu, work, input, o)?;
        staged.commit(gpu, accepted)?;
        Ok(output)
    }
}
