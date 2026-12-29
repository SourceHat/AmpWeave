//! Native MiMo text transformer layers for the original EXL3 checkpoint.
pub mod draft;
pub mod rank;
pub mod runner;
pub mod serving;
pub mod stage;
pub mod vision;
pub mod vision_attention;

use super::{
    Gpu,
    glm5::{
        layer::{FeedForward, FfnScratch},
        linear::{floats, normalize},
        moe::{RoutedMlp, SigmoidExperts, Workspace as ExpertScratch},
    },
    mimo_attention::{Block, BlockWorkspace, Cache, Sequence},
};
use ampweave_core::mimo::{Checkpoint, DRAFT, TRUNK};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;

#[expect(clippy::large_enum_variant)]
enum Mlp {
    Dense(FeedForward),
    Routed(Box<RoutedMlp>),
}

#[expect(clippy::large_enum_variant)]
enum MlpScratch {
    Dense(FfnScratch),
    Routed(ExpertScratch),
}

pub struct Layer {
    hidden: usize,
    eps: f32,
    pre_attention: CudaSlice<f32>,
    pre_mlp: CudaSlice<f32>,
    attention: Block,
    mlp: Mlp,
}

pub struct Workspace {
    attention: BlockWorkspace,
    mlp: MlpScratch,
    normalized: CudaSlice<u16>,
    branch: CudaSlice<f32>,
}

impl Layer {
    pub fn load(gpu: &Gpu, pack: &Checkpoint, layer: usize) -> Result<Self> {
        Self::load_for(gpu, pack, layer, false)
    }

    fn load_for(gpu: &Gpu, pack: &Checkpoint, layer: usize, draft: bool) -> Result<Self> {
        let layout = &pack.layout;
        let (parts, prefix) = if draft {
            (&layout.draft, DRAFT)
        } else {
            (&layout.text, TRUNK)
        };
        let shape = parts.get(layer).context("missing MiMo layer")?;
        let hidden = layout.hidden_size;
        let prefix = format!("{prefix}{layer}.");
        let weight = |part| {
            gpu.upload(&floats(
                &pack.weights,
                &format!("{prefix}{part}.weight"),
                &[hidden],
            )?)
        };
        let mlp = format!("{prefix}mlp");
        let mlp = if shape.experts == 0 {
            Mlp::Dense(FeedForward::load_weights(
                gpu,
                &pack.weights,
                &mlp,
                hidden,
                shape.intermediate_size,
                0.,
            )?)
        } else {
            Mlp::Routed(Box::new(RoutedMlp::load_sigmoid(
                gpu,
                &pack.weights,
                &mlp,
                SigmoidExperts {
                    hidden,
                    intermediate: shape.intermediate_size,
                    experts: shape.experts,
                    top: layout.experts_per_token,
                    scale: layout.routed_scale * shape.routed_scale_multiplier,
                    limit: 0.,
                    shared_experts: 0,
                },
            )?))
        };
        Ok(Self {
            hidden,
            eps: layout.rms_norm_eps,
            pre_attention: weight("input_layernorm")?,
            pre_mlp: weight(if draft {
                "pre_mlp_layernorm"
            } else {
                "post_attention_layernorm"
            })?,
            attention: Block::load_for(gpu, pack, layer, draft)?,
            mlp,
        })
    }

    pub fn workspace(&self, gpu: &Gpu, rows: usize, packed_decode: bool) -> Result<Workspace> {
        let attention = self
            .attention
            .workspace_with_packed_decode(gpu, rows, packed_decode)?;
        let mlp = match &self.mlp {
            Mlp::Dense(mlp) => MlpScratch::Dense(mlp.workspace(gpu, rows, packed_decode)?),
            Mlp::Routed(mlp) => MlpScratch::Routed(mlp.workspace(gpu, rows)?),
        };
        Ok(Workspace {
            attention,
            mlp,
            normalized: gpu.zeros(rows * self.hidden)?,
            branch: gpu.zeros(rows * self.hidden)?,
        })
    }

    pub fn cache(&self, gpu: &Gpu, pool_tokens: usize) -> Result<Cache> {
        self.attention.cache(gpu, pool_tokens)
    }

    pub fn forward(
        &self,
        gpu: &Gpu,
        w: &mut Workspace,
        cache: &mut Cache,
        seq: Sequence<'_>,
        residual: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let rows = seq.rows.len();
        ensure!(
            seq.rows.start == 0 && (1..=4096).contains(&rows),
            "invalid MiMo text rows"
        );
        normalize(
            gpu,
            residual,
            &self.pre_attention,
            None,
            &mut w.normalized,
            rows,
            self.eps,
        )?;
        let pending = self.attention.begin(
            gpu,
            &mut w.attention,
            cache,
            &w.normalized,
            seq,
            &mut w.branch,
        )?;
        gpu.add_f32(residual, &w.branch, rows * self.hidden)?;
        normalize(
            gpu,
            residual,
            &self.pre_mlp,
            None,
            &mut w.normalized,
            rows,
            self.eps,
        )?;
        match (&self.mlp, &mut w.mlp) {
            (Mlp::Dense(mlp), MlpScratch::Dense(s)) => {
                mlp.forward(gpu, s, &w.normalized, &mut w.branch, rows)?
            }
            (Mlp::Routed(mlp), MlpScratch::Routed(s)) => {
                mlp.forward(gpu, s, &w.normalized, &mut w.branch, rows)?
            }
            _ => anyhow::bail!("MiMo MLP workspace does not match the layer"),
        }
        gpu.add_f32(residual, &w.branch, rows * self.hidden)?;
        pending.commit(rows)
    }
}

impl Workspace {
    /// Operator probes only; serving keeps routes on the device.
    pub fn inspect_routes(&self, gpu: &Gpu) -> Result<Option<(Vec<i32>, Vec<f32>)>> {
        match &self.mlp {
            MlpScratch::Dense(_) => Ok(None),
            MlpScratch::Routed(routed) => routed.inspect_routes(gpu).map(Some),
        }
    }
}
