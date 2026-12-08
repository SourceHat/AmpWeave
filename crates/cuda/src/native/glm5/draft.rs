//! GLM5 native draft block. The target supplies the original embedding,
//! its normalized hidden state, and the vocabulary projection.
use super::{
    super::Gpu,
    linear::{Matrix, Projections, floats, normalize},
    moe, sparse,
};
use ampweave_core::glm5::{TEXT, draft::Pack};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;

type Half = CudaSlice<u16>;

pub struct Block {
    hidden: usize,
    eps: f32,
    input: Matrix,
    embed_norm: CudaSlice<f32>,
    state_norm: CudaSlice<f32>,
    attention_norm: CudaSlice<f32>,
    moe_norm: CudaSlice<f32>,
    output_norm: CudaSlice<f32>,
    attention: sparse::Block,
    moe: moe::RoutedMlp,
}

pub struct Workspace {
    rows: usize,
    input_projection: Projections,
    embed_norm: Half,
    state_norm: Half,
    joined: Half,
    residual: CudaSlice<f32>,
    delta: CudaSlice<f32>,
    normalized: Half,
    attention: sparse::Workspace,
    moe: moe::Workspace,
}

impl Block {
    pub fn load(gpu: &Gpu, pack: &Pack<'_>) -> Result<Self> {
        let cfg = pack.text();
        let h = cfg.hidden_size;
        let a = pack.weights();
        let base = format!("{TEXT}{}", pack.index());
        let norm = |suffix: &str| gpu.upload(&floats(a, &format!("{base}.{suffix}.weight"), &[h])?);
        Ok(Self {
            hidden: h,
            eps: cfg.rms_norm_eps,
            input: Matrix::load(gpu, a, &format!("{base}.eh_proj"), 2 * h, h)?,
            embed_norm: norm("enorm")?,
            state_norm: norm("hnorm")?,
            attention_norm: norm("input_layernorm")?,
            moe_norm: norm("post_attention_layernorm")?,
            output_norm: norm("shared_head.norm")?,
            attention: sparse::Block::load_draft(gpu, pack)?,
            moe: moe::RoutedMlp::load_weights(gpu, cfg, a, pack.index())?,
        })
    }

    pub fn cache(
        &self,
        gpu: &Gpu,
        tokens: usize,
        slots: usize,
        precision: sparse::Precision,
    ) -> Result<sparse::Cache> {
        self.attention.cache(gpu, tokens, slots, precision)
    }

    pub fn workspace(&self, gpu: &Gpu, rows: usize) -> Result<Workspace> {
        ensure!(
            (1..=4096).contains(&rows),
            "invalid GLM5 draft row capacity"
        );
        let n = rows * self.hidden;
        Ok(Workspace {
            rows,
            input_projection: Projections::new(gpu, &[&self.input], rows, false)?,
            embed_norm: gpu.zeros(n)?,
            state_norm: gpu.zeros(n)?,
            joined: gpu.zeros(2 * n)?,
            residual: gpu.zeros(n)?,
            delta: gpu.zeros(n)?,
            normalized: gpu.zeros(n)?,
            attention: self.attention.workspace(gpu, rows, false)?,
            moe: self.moe.workspace(gpu, rows)?,
        })
    }

    fn prepare(
        &self,
        gpu: &Gpu,
        w: &mut Workspace,
        embed: &Half,
        state: &Half,
        rows: usize,
    ) -> Result<()> {
        ensure!(
            (1..=w.rows).contains(&rows),
            "GLM5 draft batch exceeds row capacity"
        );
        normalize(
            gpu,
            embed,
            &self.embed_norm,
            None,
            &mut w.embed_norm,
            rows,
            self.eps,
        )?;
        normalize(
            gpu,
            state,
            &self.state_norm,
            None,
            &mut w.state_norm,
            rows,
            self.eps,
        )?;
        gpu.join_f16(
            &w.embed_norm,
            &w.state_norm,
            &mut w.joined,
            rows,
            self.hidden,
        )?;
        self.input.float(
            gpu,
            &mut w.input_projection,
            &w.joined,
            &mut w.residual,
            rows,
        )?;
        normalize(
            gpu,
            &w.residual,
            &self.attention_norm,
            None,
            &mut w.normalized,
            rows,
            self.eps,
        )
    }

    fn add(&self, gpu: &Gpu, w: &mut Workspace, rows: usize) -> Result<()> {
        gpu.add_f32(&mut w.residual, &w.delta, rows * self.hidden)
    }

    /// Only populate draft KV for target-verified rows. No logits are needed.
    pub fn cache_only(
        &self,
        gpu: &Gpu,
        w: &mut Workspace,
        cache: &mut sparse::Cache,
        embed: &Half,
        state: &Half,
        batch: &sparse::Batch,
    ) -> Result<()> {
        self.prepare(gpu, w, embed, state, batch.rows())?;
        self.attention
            .cache_only(gpu, &mut w.attention, cache, &w.normalized, batch)
    }

    /// Produce the normalized input for the target's shared vocabulary head.
    pub fn forward<'a>(
        &self,
        gpu: &Gpu,
        w: &'a mut Workspace,
        cache: &mut sparse::Cache,
        embed: &Half,
        state: &Half,
        batch: &sparse::Batch,
    ) -> Result<&'a Half> {
        let rows = batch.rows();
        self.prepare(gpu, w, embed, state, rows)?;
        self.attention.forward(
            gpu,
            &mut w.attention,
            cache,
            &w.normalized,
            &mut w.delta,
            batch,
        )?;
        self.add(gpu, w, rows)?;
        normalize(
            gpu,
            &w.residual,
            &self.moe_norm,
            None,
            &mut w.normalized,
            rows,
            self.eps,
        )?;
        self.moe
            .forward(gpu, &mut w.moe, &w.normalized, &mut w.delta, rows)?;
        self.add(gpu, w, rows)?;
        normalize(
            gpu,
            &w.residual,
            &self.output_norm,
            None,
            &mut w.normalized,
            rows,
            self.eps,
        )?;
        Ok(&w.normalized)
    }
}
