//! Original Flash Next MTP block with shared token embeddings and output weights.
use super::{layer, qsa, residual};
use crate::native::inkling_q8::Encoding;
use crate::native::{
    Const, Gpu, Ptr,
    glm5::linear::{Matrix, Projections, half_words},
    glm5::moe::DraftExpertPrecision,
    status,
};
use ampweave_core::{flash_next::DecoderLayout, model::WeightArchive};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;
use std::sync::Arc;

type Half = CudaSlice<u16>;
type Float = CudaSlice<f32>;

unsafe extern "C" {
    fn ampweave_flash_next_draft_norm(
        stream: Ptr,
        x: Const,
        w: Const,
        out: Ptr,
        rows: i32,
        streams: i32,
        width: i32,
        eps: f32,
    ) -> i32;
    fn ampweave_flash_next_draft_join(
        stream: Ptr,
        x: Const,
        embed: Const,
        out: Ptr,
        rows: i32,
        streams: i32,
        width: i32,
    ) -> i32;
    fn ampweave_flash_next_draft_round(stream: Ptr, x: Ptr, count: usize) -> i32;
}

pub struct Draft {
    hidden: usize,
    streams: usize,
    eps: f32,
    norm_hidden: Half,
    norm_embedding: Half,
    fc_hidden: Matrix,
    fc_embedding: Matrix,
    layer: layer::Layer,
    mixer: residual::Mixer,
}

pub struct Workspace {
    rows: usize,
    hidden_norm: Half,
    embedding_norm: Half,
    hidden_proj: Half,
    embedding_proj: Half,
    projections: Projections,
    layer: layer::Workspace,
    mixer: residual::Workspace,
}

impl Draft {
    /// Let the caller supply the original output mixer separately from the trunk.
    pub fn load(
        gpu: &Gpu,
        pack: &WeightArchive,
        mixer: &WeightArchive,
        layout: Arc<DecoderLayout>,
    ) -> Result<Self> {
        Self::load_with_experts(gpu, pack, mixer, layout, DraftExpertPrecision::Original)
    }

    pub(super) fn load_with_experts(
        gpu: &Gpu,
        pack: &WeightArchive,
        mixer: &WeightArchive,
        layout: Arc<DecoderLayout>,
        precision: DraftExpertPrecision,
    ) -> Result<Self> {
        let hidden = layout.text.hidden_size;
        let streams = layout.streams;
        let eps = layout.text.rms_norm_eps;
        let norm = |part, width| {
            gpu.upload(&half_words(
                pack,
                &format!("mtp.pre_fc_norm_{part}.weight"),
                &[width],
            )?)
        };
        let project = |part| Matrix::load(gpu, pack, &format!("mtp.fc_{part}"), hidden, hidden);
        Ok(Self {
            hidden,
            streams,
            eps,
            norm_hidden: norm("hidden", streams * hidden)?,
            norm_embedding: norm("embedding", hidden)?,
            fc_hidden: project("hidden")?,
            fc_embedding: project("embedding")?,
            layer: layer::Layer::load_draft(gpu, pack, layout, precision)?,
            mixer: residual::Mixer::load(
                gpu,
                mixer,
                "mtp.hyper_connection_mixer",
                (hidden, streams, eps),
                false,
            )?,
        })
    }

    pub(super) fn select_draft_int8(&mut self, on: bool) -> Result<()> {
        self.layer.select_draft_int8(on)
    }

    pub fn state(
        &self,
        gpu: &Gpu,
        pool: usize,
        slots: usize,
        rewind: usize,
    ) -> Result<layer::State> {
        self.layer.state(gpu, pool, slots, rewind)
    }

    pub fn state_with_encoding(
        &self,
        gpu: &Gpu,
        pool: usize,
        slots: usize,
        rewind: usize,
        encoding: Encoding,
    ) -> Result<layer::State> {
        self.layer
            .state_with_encoding(gpu, pool, slots, rewind, encoding)
    }

    pub fn workspace(&self, gpu: &Gpu, rows: usize) -> Result<Workspace> {
        self.runtime_workspace(gpu, rows, false, rows)
    }

    pub(super) fn runtime_workspace(
        &self,
        gpu: &Gpu,
        rows: usize,
        vision: bool,
        score_rows: usize,
    ) -> Result<Workspace> {
        ensure!((1..=4096).contains(&rows), "invalid Flash Next draft batch");
        let width = self.hidden * self.streams;
        Ok(Workspace {
            rows,
            hidden_norm: gpu.zeros(rows * width)?,
            embedding_norm: gpu.zeros(rows * self.hidden)?,
            hidden_proj: gpu.zeros(rows * width)?,
            embedding_proj: gpu.zeros(rows * self.hidden)?,
            projections: Projections::new(gpu, &[&self.fc_hidden, &self.fc_embedding], rows, true)?,
            layer: self.layer.workspace_for(gpu, rows, vision, score_rows)?,
            mixer: self.mixer.workspace(gpu, score_rows)?,
        })
    }

    pub fn prepare_input(
        &self,
        gpu: &Gpu,
        w: &mut Workspace,
        target: &Half,
        embedding: &Half,
        output: &mut Float,
        rows: usize,
    ) -> Result<()> {
        let width = self.hidden * self.streams;
        ensure!(
            (1..=w.rows).contains(&rows)
                && rows <= target.len().min(output.len()) / width
                && rows <= embedding.len() / self.hidden,
            "invalid Flash Next draft input"
        );
        let normalize = |x, weight, out: &mut Half, streams| {
            status(
                unsafe {
                    ampweave_flash_next_draft_norm(
                        gpu.raw(),
                        gpu.read(x),
                        gpu.read(weight),
                        gpu.write(out),
                        rows as i32,
                        streams as i32,
                        self.hidden as i32,
                        self.eps,
                    )
                },
                "Flash Next draft input norm",
            )
        };
        normalize(target, &self.norm_hidden, &mut w.hidden_norm, self.streams)?;
        normalize(embedding, &self.norm_embedding, &mut w.embedding_norm, 1)?;
        self.fc_hidden.half(
            gpu,
            &mut w.projections,
            &w.hidden_norm,
            &mut w.hidden_proj,
            rows * self.streams,
        )?;
        self.fc_embedding.half(
            gpu,
            &mut w.projections,
            &w.embedding_norm,
            &mut w.embedding_proj,
            rows,
        )?;
        status(
            unsafe {
                ampweave_flash_next_draft_join(
                    gpu.raw(),
                    gpu.read(&w.hidden_proj),
                    gpu.read(&w.embedding_proj),
                    gpu.write(output),
                    rows as i32,
                    self.streams as i32,
                    self.hidden as i32,
                )
            },
            "Flash Next draft stream join",
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        gpu: &Gpu,
        work: &mut Workspace,
        state: &mut layer::State,
        target: &Half,
        embedding: &Half,
        draft_stack: &mut Float,
        mixed: &mut Half,
        positions: &CudaSlice<i32>,
        segments: &[qsa::Span],
    ) -> Result<()> {
        self.prepare_input(gpu, work, target, embedding, draft_stack, positions.len())?;
        self.forward_prepared(gpu, work, state, draft_stack, mixed, positions, segments)
    }

    /// Populate draft history from preceding target residuals, without scoring proposals.
    #[allow(clippy::too_many_arguments)]
    pub fn teach(
        &self,
        gpu: &Gpu,
        work: &mut Workspace,
        state: &mut layer::State,
        target: &Half,
        embedding: &Half,
        draft_stack: &mut Float,
        positions: &CudaSlice<i32>,
        segments: &[qsa::Span],
    ) -> Result<()> {
        self.teach_with_positions(
            gpu,
            work,
            state,
            target,
            embedding,
            draft_stack,
            (positions, None),
            segments,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn teach_with_positions(
        &self,
        gpu: &Gpu,
        work: &mut Workspace,
        state: &mut layer::State,
        target: &Half,
        embedding: &Half,
        draft_stack: &mut Float,
        (positions, mrope): (&CudaSlice<i32>, Option<&CudaSlice<i32>>),
        segments: &[qsa::Span],
    ) -> Result<()> {
        self.prepare_input(gpu, work, target, embedding, draft_stack, positions.len())?;
        self.layer.cache_only(
            gpu,
            &mut work.layer,
            state,
            draft_stack,
            positions,
            mrope,
            segments,
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub fn forward_prepared(
        &self,
        gpu: &Gpu,
        work: &mut Workspace,
        state: &mut layer::State,
        draft_stack: &mut Float,
        mixed: &mut Half,
        positions: &CudaSlice<i32>,
        segments: &[qsa::Span],
    ) -> Result<()> {
        self.forward_observed(
            gpu,
            work,
            state,
            draft_stack,
            mixed,
            positions,
            segments,
            |_, _| Ok(()),
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub fn forward_observed(
        &self,
        gpu: &Gpu,
        work: &mut Workspace,
        state: &mut layer::State,
        draft_stack: &mut Float,
        mixed: &mut Half,
        positions: &CudaSlice<i32>,
        segments: &[qsa::Span],
        observe: impl FnMut(&'static str, layer::Boundary<'_>) -> Result<()>,
    ) -> Result<()> {
        self.run(
            gpu,
            work,
            state,
            draft_stack,
            mixed,
            (positions, None),
            segments,
            observe,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn propose_with_positions(
        &self,
        gpu: &Gpu,
        work: &mut Workspace,
        state: &mut layer::State,
        target: &Half,
        embedding: &Half,
        draft_stack: &mut Float,
        mixed: &mut Half,
        coord: (&CudaSlice<i32>, Option<&CudaSlice<i32>>),
        segments: &[qsa::Span],
    ) -> Result<()> {
        self.prepare_input(gpu, work, target, embedding, draft_stack, coord.0.len())?;
        self.run(
            gpu,
            work,
            state,
            draft_stack,
            mixed,
            coord,
            segments,
            |_, _| Ok(()),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        gpu: &Gpu,
        work: &mut Workspace,
        state: &mut layer::State,
        draft_stack: &mut Float,
        mixed: &mut Half,
        (positions, mrope): (&CudaSlice<i32>, Option<&CudaSlice<i32>>),
        segments: &[qsa::Span],
        observe: impl FnMut(&'static str, layer::Boundary<'_>) -> Result<()>,
    ) -> Result<()> {
        let rows = positions.len();
        self.layer.forward_observed(
            gpu,
            &mut work.layer,
            state,
            draft_stack,
            positions,
            mrope,
            segments,
            observe,
        )?;
        // The checkpoint's draft chain exports FP16 streams before the mixer.
        status(
            unsafe {
                ampweave_flash_next_draft_round(
                    gpu.raw(),
                    gpu.write(draft_stack),
                    rows * self.streams * self.hidden,
                )
            },
            "Flash Next draft stream rounding",
        )?;
        self.mixer
            .mix(gpu, &mut work.mixer, draft_stack, mixed, rows)?;
        Ok(())
    }
}
