use super::{
    AvBlock, AvBlockOptions, AvBlockWork, AvPrompt, EgressWork, Gpu, IngressWork, LatentEgress,
    LatentIngress, PredictedLatents,
};
use crate::native::{
    ltx_time::{AvTime, TimeBank},
    split_rope::DeviceAvRope,
};
use ampweave_core::ltx::{AudioGeometry, Checkpoint, Geometry, TimeStep};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;

/// A single resident copy of the LTX flow model, without the text encoder or VAEs.
pub struct AvDenoiser {
    pack: Checkpoint,
    ingress: LatentIngress,
    time: TimeBank,
    blocks: Vec<AvBlock>,
    egress: LatentEgress,
}

pub struct AvDenoiserWork {
    video: Geometry,
    audio: AudioGeometry,
    rope: DeviceAvRope,
    ingress: IngressWork,
    block: AvBlockWork,
    egress: EgressWork,
}

pub struct DenoiserStep<'a> {
    pub video: &'a CudaSlice<f32>,
    pub audio: &'a CudaSlice<f32>,
    pub prompt: AvPrompt<'a>,
    pub time: &'a AvTime,
    pub options: AvBlockOptions<'a>,
}

impl AvDenoiserWork {
    pub fn geometry(&self) -> (Geometry, AudioGeometry) {
        (self.video, self.audio)
    }
}

impl AvDenoiser {
    pub fn load(g: &Gpu, pack: Checkpoint) -> Result<Self> {
        let ingress = LatentIngress::load(g, &pack)?;
        let time = TimeBank::load(g, &pack)?;
        let egress = LatentEgress::load(g, &pack)?;
        let blocks = (0..pack.layers)
            .map(|i| {
                AvBlock::load(g, &pack, i)
                    .with_context(|| format!("load LTX transformer block {i}"))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            pack,
            ingress,
            time,
            blocks,
            egress,
        })
    }

    pub fn checkpoint(&self) -> &Checkpoint {
        &self.pack
    }

    /// Allocate once per clip. The block and output tiles are reused across all steps.
    pub fn workspace(
        &self,
        g: &Gpu,
        video: Geometry,
        audio: AudioGeometry,
        fps: usize,
        tile_rows: usize,
    ) -> Result<AvDenoiserWork> {
        let first = self
            .blocks
            .first()
            .context("missing LTX transformer blocks")?;
        let rope = DeviceAvRope::upload(g, &self.pack.rotary_tables(video, audio, fps)?)?;
        Ok(AvDenoiserWork {
            video,
            audio,
            rope,
            ingress: self.ingress.workspace(g, video, audio)?,
            block: first.workspace(g, tile_rows)?,
            egress: self.egress.workspace(g, tile_rows)?,
        })
    }

    /// Independent of text conditioning; CFG branches can share this result.
    pub fn condition(&self, g: &Gpu, step: &TimeStep) -> Result<AvTime> {
        let mut work = self.time.workspace(g, step)?;
        self.time.forward(g, step, &mut work)
    }

    pub fn forward(
        &self,
        g: &Gpu,
        step: DenoiserStep<'_>,
        work: &mut AvDenoiserWork,
        mut before_block: impl FnMut(usize) -> Result<()>,
    ) -> Result<PredictedLatents> {
        ensure!(
            step.time.video.rows == work.video.video_tokens
                && step.time.audio.rows == work.audio.shape[1],
            "LTX step timestep rows differ from its latent grid"
        );
        let mut hidden = self.ingress.forward(
            g,
            (step.video, work.video),
            (step.audio, work.audio),
            &mut work.ingress,
        )?;
        for (i, block) in self.blocks.iter().enumerate() {
            before_block(i)?;
            block.apply(
                g,
                &mut hidden,
                step.prompt,
                step.time,
                &work.rope,
                step.options,
                &mut work.block,
            )?;
        }
        self.egress.forward(
            g,
            &hidden,
            step.time,
            work.video,
            work.audio,
            0,
            &mut work.egress,
        )
    }
}
