use super::{
    AttentionScratch, Gpu, PackedAttention, ResidualBatch, ResidualMixer, ResidualSite,
    ResidualWorkspace,
    projection::{Cast, cast},
};
use crate::native::glm5::moe::{RoutedMlp, Workspace};
use ampweave_core::{
    deepseek::{AttentionLayout, ExpertLayout, LayerAttention, ResidualLayout, Rotary},
    model::WeightArchive,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;

pub struct Layer {
    layout: ResidualLayout,
    attention: PackedAttention,
    pre_attn: ResidualMixer,
    pre_ffn: ResidualMixer,
    ffn: RoutedMlp,
}

pub struct LayerWorkspace {
    rows: usize,
    pub(super) attention: AttentionScratch,
    residual: ResidualWorkspace,
    ffn: Workspace,
    ffn_input: CudaSlice<u16>,
    branch: CudaSlice<f32>,
}

pub(super) enum Branch<'a> {
    Attention {
        input: &'a CudaSlice<u16>,
        output: &'a CudaSlice<u16>,
    },
    Experts {
        input: &'a CudaSlice<u16>,
        output: &'a CudaSlice<f32>,
    },
}

impl Layer {
    pub(super) fn retain_output_groups(&mut self, gpu: &Gpu, room: &mut usize) -> Result<()> {
        self.attention.retain_output_groups(gpu, room)
    }

    pub(super) fn retain_bases(&mut self, gpu: &Gpu, room: &mut usize) -> Result<()> {
        self.attention.retain_bases(gpu, room)?;
        self.ffn.retain_shared(gpu, room)
    }

    pub fn load(
        gpu: &Gpu,
        weights: &WeightArchive,
        attention: &AttentionLayout,
        experts: ExpertLayout,
        residual: ResidualLayout,
        rope: &Rotary,
        layer: usize,
    ) -> Result<Self> {
        ensure!(
            attention.hidden == experts.hidden
                && experts.hidden == residual.hidden()
                && attention.layers.len() == experts.layers
                && experts.layers == residual.layers(),
            "DeepSeek trunk layouts do not describe the same model"
        );
        Ok(Self {
            layout: residual,
            attention: PackedAttention::load(gpu, weights, attention, rope, layer)?,
            pre_attn: ResidualMixer::load(gpu, weights, residual, ResidualSite::Attention(layer))?,
            pre_ffn: ResidualMixer::load(gpu, weights, residual, ResidualSite::FeedForward(layer))?,
            ffn: RoutedMlp::load_deepseek(gpu, weights, layer, experts)?,
        })
    }

    pub(super) fn load_draft(
        gpu: &Gpu,
        weights: &WeightArchive,
        attention: &AttentionLayout,
        experts: ExpertLayout,
        residual: ResidualLayout,
        rope: &Rotary,
        index: usize,
    ) -> Result<Self> {
        ensure!(
            index < experts.layers
                && experts.hidden == residual.hidden()
                && attention.hidden == residual.hidden(),
            "invalid DeepSeek draft layer"
        );
        let prefix = format!("mtp.{index}");
        Ok(Self {
            layout: residual,
            attention: PackedAttention::load_named(
                gpu,
                weights,
                attention,
                rope,
                LayerAttention {
                    layer: residual.layers() + index,
                    shared: None,
                },
                &format!("{prefix}.attn"),
            )?,
            pre_attn: ResidualMixer::load_named(gpu, weights, residual, &prefix, "attn")?,
            pre_ffn: ResidualMixer::load_named(gpu, weights, residual, &prefix, "ffn")?,
            ffn: RoutedMlp::load_deepseek_named(gpu, weights, &format!("{prefix}.ffn"), experts)?,
        })
    }

    pub fn attention(&self) -> &PackedAttention {
        &self.attention
    }

    pub fn layout(&self) -> LayerAttention {
        self.attention.layout()
    }

    /// The caller owns Engram and the shared attention state. Narrow rank
    /// boundaries mail the carried pre-mix together with the BF16 streams.
    pub fn forward<F>(
        &self,
        gpu: &Gpu,
        work: &mut LayerWorkspace,
        batch: &mut ResidualBatch,
        vision: Option<&CudaSlice<u8>>,
        attend: F,
    ) -> Result<()>
    where
        F: FnOnce(
            &PackedAttention,
            &mut AttentionScratch,
            &CudaSlice<u16>,
        ) -> Result<CudaSlice<u16>>,
    {
        self.forward_observed(gpu, work, batch, vision, attend, |_| Ok(()))
    }

    pub(super) fn forward_observed(
        &self,
        gpu: &Gpu,
        work: &mut LayerWorkspace,
        batch: &mut ResidualBatch,
        vision: Option<&CudaSlice<u8>>,
        attend: impl FnOnce(
            &PackedAttention,
            &mut AttentionScratch,
            &CudaSlice<u16>,
        ) -> Result<CudaSlice<u16>>,
        mut observe: impl FnMut(Branch<'_>) -> Result<()>,
    ) -> Result<()> {
        let rows = batch.rows();
        ensure!(rows <= work.rows, "DeepSeek layer batch exceeds workspace");
        let att = self.pre_attn.prepare(gpu, &mut work.residual, batch)?;
        let branch = attend(&self.attention, &mut work.attention, att.input())?;
        #[cfg(test)]
        super::pipeline::verification_trace::attention(
            gpu,
            rows,
            self.layout.hidden(),
            att.input(),
            &branch,
        )?;
        observe(Branch::Attention {
            input: att.input(),
            output: &branch,
        })?;
        att.commit(gpu, &branch)?;
        let ffn = self.pre_ffn.prepare(gpu, &mut work.residual, batch)?;
        cast(
            gpu,
            ffn.input(),
            &mut work.ffn_input,
            rows * self.layout.hidden(),
            Cast::Bf16ToHalf,
        )?;
        self.ffn.forward_with_vision(
            gpu,
            &mut work.ffn,
            &work.ffn_input,
            &mut work.branch,
            rows,
            vision,
        )?;
        observe(Branch::Experts {
            input: ffn.input(),
            output: &work.branch,
        })?;
        #[cfg(test)]
        super::pipeline::verification_trace::experts(
            gpu,
            rows,
            self.layout.hidden(),
            ffn.input(),
            &work.branch,
        )?;
        ffn.commit_float(gpu, &work.branch)
    }
}

impl LayerWorkspace {
    #[doc(hidden)]
    pub fn inspect_routes(&self, gpu: &Gpu) -> Result<Vec<i32>> {
        self.ffn.inspect_routes(gpu).map(|(ids, _)| ids)
    }

    pub fn new(gpu: &Gpu, layers: &[Layer], rows: usize) -> Result<Self> {
        Self::with_attention_rows(gpu, layers, rows, rows)
    }

    pub(super) fn with_attention_rows(
        gpu: &Gpu,
        layers: &[Layer],
        rows: usize,
        attention_rows: usize,
    ) -> Result<Self> {
        let head = layers.first().context("no loaded DeepSeek layers")?;
        ensure!(
            layers.iter().all(|l| l.layout == head.layout),
            "incompatible DeepSeek layer workspace"
        );
        let attention = layers.iter().map(|l| &l.attention).collect::<Vec<_>>();
        let residual = ResidualWorkspace::new(gpu, head.layout, rows)?;
        let width = rows * head.layout.hidden();
        Ok(Self {
            rows,
            attention: PackedAttention::scratch(gpu, &attention, attention_rows)?,
            residual,
            ffn: head.ffn.workspace(gpu, rows)?,
            ffn_input: unsafe { gpu.overwritten(width)? },
            branch: unsafe { gpu.overwritten(width)? },
        })
    }
}
