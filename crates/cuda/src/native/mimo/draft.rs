//! MiMo's original MOPD head. The target owns the shared vocabulary edges.
use super::{Cache, Checkpoint, DRAFT, Gpu, Layer, Sequence};
use crate::native::glm5::peer::{DraftLink, Embeddings};
use crate::native::glm5::{
    edge::{HiddenWorkspace, Output},
    linear::{Matrix, Projections, floats, normalize},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;

type Half = CudaSlice<u16>;

pub struct Head {
    width: usize,
    eps: f32,
    embed_norm: CudaSlice<f32>,
    target_norm: CudaSlice<f32>,
    final_norm: CudaSlice<f32>,
    input: Matrix,
    block: Layer,
}

pub struct Workspace {
    embed: Half,
    target: Half,
    joined: Half,
    residual: CudaSlice<f32>,
    output: Half,
    projection: Projections,
    block: super::Workspace,
}

pub(super) struct Resident {
    model: Head,
    work: Workspace,
    hidden: HiddenWorkspace,
    cache: Vec<Cache>,
    carry: Vec<Half>,
    embeddings: Half,
    shifted: Half,
    width: usize,
}

pub(super) struct Lesson<'a> {
    pub slot: usize,
    pub base: usize,
    pub committed: usize,
    /// The proposal already filled the first row of draft KV.
    pub skip: usize,
    pub embeddings: &'a Embeddings,
}

impl Resident {
    pub fn load(
        gpu: &Gpu,
        pack: &Checkpoint,
        output: &Output,
        limits: super::rank::Limits,
    ) -> Result<Self> {
        let width = pack.layout.hidden_size;
        let model = Head::load(gpu, pack, 0)?;
        Ok(Self {
            work: model.workspace(gpu, limits.rows, limits.packed_decode)?,
            hidden: output.hidden_workspace(gpu, limits.rows)?,
            cache: (0..limits.state_slots)
                .map(|_| model.cache(gpu))
                .collect::<Result<_>>()?,
            carry: (0..limits.state_slots)
                .map(|_| gpu.zeros(width))
                .collect::<Result<_>>()?,
            embeddings: gpu.zeros(limits.rows * width)?,
            shifted: gpu.zeros(limits.rows * width)?,
            width,
            model,
        })
    }

    pub fn copy_state(&mut self, gpu: &Gpu, from: usize, to: usize) -> Result<()> {
        ensure!(
            from != to && from.max(to) < self.cache.len(),
            "invalid MiMo draft state slots"
        );
        let (left, right) = self.cache.split_at_mut(from.max(to));
        let (src, dst) = if from < to {
            (&left[from], &mut right[0])
        } else {
            (&right[0], &mut left[to])
        };
        dst.copy_window_from(gpu, src)?;
        let (left, right) = self.carry.split_at_mut(from.max(to));
        if from < to {
            gpu.copy(&left[from], &mut right[0])
        } else {
            gpu.copy(&right[0], &mut left[to])
        }
    }

    pub fn propose(
        &mut self,
        gpu: &Gpu,
        slot: usize,
        base: usize,
        embed: &Embeddings,
        link: &mut DraftLink,
    ) -> Result<&Half> {
        ensure!(
            slot < self.cache.len() && base > 0 && embed.len() == self.width,
            "invalid MiMo MOPD proposal"
        );
        link.copy(gpu, embed, &mut self.embeddings, self.width)?;
        self.model.forward(
            gpu,
            &mut self.work,
            &mut self.cache[slot],
            &self.embeddings,
            &self.carry[slot],
            base,
            1,
        )
    }

    pub fn teach(
        &mut self,
        gpu: &Gpu,
        output: &Output,
        residual: &CudaSlice<f32>,
        lesson: Lesson<'_>,
        link: &mut DraftLink,
    ) -> Result<()> {
        let Lesson {
            slot,
            base,
            committed,
            skip,
            embeddings,
        } = lesson;
        let w = self.width;
        ensure!(
            slot < self.cache.len()
                && committed != 0
                && committed <= self.shifted.len() / w
                && skip <= 1
                && skip <= committed,
            "invalid MiMo MOPD lesson"
        );
        let rows = committed - skip;
        ensure!(
            embeddings.len() >= rows * w,
            "invalid MiMo draft embeddings"
        );
        let select = (0..committed)
            .map(u32::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let target = output.normalize_rows(gpu, &mut self.hidden, residual, &select)?;
        if rows > 0 {
            link.copy(gpu, embeddings, &mut self.embeddings, rows * w)?;
            let mut first = self.shifted.slice_mut(..w);
            if skip != 0 {
                gpu.stream.memcpy_dtod(&target.slice(..w), &mut first)?;
            } else if base == 0 {
                gpu.stream.memset_zeros(&mut first)?;
            } else {
                gpu.stream.memcpy_dtod(&self.carry[slot], &mut first)?;
            }
            if rows > 1 {
                gpu.stream.memcpy_dtod(
                    &target.slice(skip * w..(committed - 1) * w),
                    &mut self.shifted.slice_mut(w..rows * w),
                )?;
            }
            self.model.forward(
                gpu,
                &mut self.work,
                &mut self.cache[slot],
                &self.embeddings,
                &self.shifted,
                base + skip,
                rows,
            )?;
        }
        gpu.stream.memcpy_dtod(
            &target.slice((committed - 1) * w..committed * w),
            &mut self.carry[slot],
        )?;
        Ok(())
    }
}

impl Head {
    pub fn load(gpu: &Gpu, pack: &Checkpoint, depth: usize) -> Result<Self> {
        let layout = &pack.layout;
        let shape = layout.draft.get(depth).context("missing MiMo MOPD head")?;
        ensure!(
            shape.window.is_some() && shape.experts == 0,
            "invalid MiMo MOPD block"
        );
        let prefix = format!("{DRAFT}{depth}");
        let width = layout.hidden_size;
        let norm = |name, delta: f32| {
            let mut values = floats(&pack.weights, &format!("{prefix}.{name}.weight"), &[width])?;
            values.iter_mut().for_each(|x| *x += delta);
            gpu.upload(&values)
        };
        Ok(Self {
            width,
            eps: layout.rms_norm_eps,
            embed_norm: norm("enorm", 1.)?,
            target_norm: norm("hnorm", 1.)?,
            final_norm: norm("final_layernorm", 0.)?,
            input: Matrix::load(
                gpu,
                &pack.weights,
                &format!("{prefix}.eh_proj"),
                2 * width,
                width,
            )?,
            block: Layer::load_for(gpu, pack, depth, true)?,
        })
    }

    pub fn workspace(&self, gpu: &Gpu, rows: usize, packed_decode: bool) -> Result<Workspace> {
        let block = self.block.workspace(gpu, rows, packed_decode)?;
        let size = rows * self.width;
        Ok(Workspace {
            embed: gpu.zeros(size)?,
            target: gpu.zeros(size)?,
            joined: gpu.zeros(2 * size)?,
            residual: gpu.zeros(size)?,
            output: gpu.zeros(size)?,
            projection: Projections::new(gpu, &[&self.input], rows, packed_decode)?,
            block,
        })
    }

    pub fn cache(&self, gpu: &Gpu) -> Result<Cache> {
        // Draft branches always use a local ring.
        self.block.cache(gpu, 0)
    }

    #[expect(clippy::too_many_arguments)]
    pub fn forward<'a>(
        &self,
        gpu: &Gpu,
        work: &'a mut Workspace,
        cache: &mut Cache,
        embedding: &Half,
        target_hidden: &Half,
        base: usize,
        rows: usize,
    ) -> Result<&'a Half> {
        normalize(
            gpu,
            embedding,
            &self.embed_norm,
            None,
            &mut work.embed,
            rows,
            self.eps,
        )?;
        normalize(
            gpu,
            target_hidden,
            &self.target_norm,
            None,
            &mut work.target,
            rows,
            self.eps,
        )?;
        gpu.join_f16(
            &work.embed,
            &work.target,
            &mut work.joined,
            rows,
            self.width,
        )?;
        self.input.float(
            gpu,
            &mut work.projection,
            &work.joined,
            &mut work.residual,
            rows,
        )?;
        self.block.forward(
            gpu,
            &mut work.block,
            cache,
            Sequence {
                base,
                rows: 0..rows,
                pages: None,
            },
            &mut work.residual,
        )?;
        normalize(
            gpu,
            &work.residual,
            &self.final_norm,
            None,
            &mut work.output,
            rows,
            self.eps,
        )?;
        Ok(&work.output)
    }
}
