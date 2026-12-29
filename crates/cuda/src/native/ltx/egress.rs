use super::{Const, Gpu, HiddenLatents, Linear, Ptr, status, unpack_latent, words};
use crate::native::{
    ltx_modulation::{Layout, learned_words},
    ltx_time::{AvTime, TimeIndex},
};
use ampweave_core::ltx::{AudioGeometry, Checkpoint, Geometry, Stream, TimeRole};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;

unsafe extern "C" {
    fn ampweave_ltx_output_norm(
        stream: Ptr,
        input: Const,
        learned: Const,
        timestep: Const,
        index: Const,
        out: Ptr,
        layout: Layout,
        rows: u32,
    ) -> i32;
}

struct Head {
    proj: Linear,
    learned: CudaSlice<u16>,
    role: TimeRole,
}

impl Head {
    fn load(
        g: &Gpu,
        pack: &Checkpoint,
        stream: Stream,
        role: TimeRole,
        prefix: &str,
    ) -> Result<Self> {
        let name = format!("model.diffusion_model.{prefix}scale_shift_table");
        let archive = &pack.denoiser;
        ensure!(
            archive.tensor(&name)?.shape == [2, stream.width],
            "invalid LTX output modulation shape"
        );
        let count = stream
            .width
            .checked_mul(2)
            .context("LTX output table overflow")?;
        let learned = g.upload(&learned_words(archive, &name, 0..count)?)?;
        let proj = Linear::load(
            g,
            archive,
            &format!("{prefix}proj_out"),
            stream.width,
            stream.latent_features,
            true,
        )?;
        Ok(Self {
            proj,
            learned,
            role,
        })
    }

    #[expect(clippy::too_many_arguments)]
    fn forward(
        &self,
        g: &Gpu,
        hidden: &CudaSlice<u16>,
        time: &AvTime,
        index: &TimeIndex,
        shape: [usize; 3],
        first: usize,
        work: &mut EgressWork,
    ) -> Result<CudaSlice<f32>> {
        let [channels, rows, freq] = shape;
        let count = words(shape)?;
        let width = self.proj.width;
        let output = self.proj.columns;
        ensure!(
            channels.checked_mul(freq) == Some(output),
            "invalid LTX output patch width"
        );
        let embedded = time
            .clocks
            .iter()
            .find(|x| x.role == self.role)
            .and_then(|x| x.embedded.as_ref())
            .context("missing LTX output timestep embedding")?;
        let full_rows = self.proj.rows(hidden.len())?;
        ensure!(
            first.checked_add(rows) == Some(full_rows) && full_rows == index.rows,
            "LTX output rows differ from the latent grid"
        );
        ensure!(
            !embedded.is_empty() && embedded.len().is_multiple_of(width),
            "wrong LTX output timestep width"
        );
        let tile_rows = (work.hidden.len() / width).min(rows);
        ensure!(tile_rows > 0, "empty LTX output workspace");
        let mut projected = unsafe { g.overwritten(count)? };
        for offset in (0..rows).step_by(tile_rows) {
            let size = tile_rows.min(rows - offset);
            let start = first + offset;
            let (map, stride) = index.device_span(g, start, size)?;
            let layout = Layout {
                width: width.try_into()?,
                parts: 2,
                slots: (embedded.len() / width).try_into()?,
                first: start.try_into()?,
                stride,
            };
            let src = hidden.slice(start * width..(start + size) * width);
            let mut norm = work.hidden.slice_mut(..size * width);
            status(
                unsafe {
                    ampweave_ltx_output_norm(
                        g.raw(),
                        g.read_view(&src),
                        g.read(&self.learned),
                        g.read(embedded),
                        map,
                        g.write(&mut norm),
                        layout,
                        size.try_into()?,
                    )
                },
                "LTX output LayerNorm and modulation",
            )?;
            let mut dst = projected.slice_mut(offset * output..(offset + size) * output);
            self.proj
                .forward_f32_bias(g, &norm, &mut dst, &mut work.accumulator)?;
        }
        unpack_latent(g, shape, &projected)
    }
}

pub struct LatentEgress {
    video: Head,
    audio: Head,
}

pub struct EgressWork {
    hidden: CudaSlice<u16>,
    accumulator: CudaSlice<f32>,
}

/// The flow model's predictions in the sampler's FP32 latent order.
pub struct PredictedLatents {
    pub video: CudaSlice<f32>,
    pub audio: CudaSlice<f32>,
}

impl LatentEgress {
    pub fn load(g: &Gpu, device_pack: &Checkpoint) -> Result<Self> {
        Ok(Self {
            video: Head::load(g, device_pack, device_pack.video, TimeRole::VideoSelf, "")?,
            audio: Head::load(
                g,
                device_pack,
                device_pack.audio,
                TimeRole::AudioSelf,
                "audio_",
            )?,
        })
    }

    pub fn workspace(&self, g: &Gpu, tile_rows: usize) -> Result<EgressWork> {
        let width = self.video.proj.width.max(self.audio.proj.width);
        let count = tile_rows
            .checked_mul(width)
            .context("LTX output tile overflow")?;
        let outputs = self.video.proj.columns.max(self.audio.proj.columns);
        let accumulator = tile_rows
            .min(128)
            .checked_mul(outputs)
            .context("LTX output accumulator overflow")?;
        ensure!(count > 0, "empty LTX output tile");
        Ok(EgressWork {
            hidden: unsafe { g.overwritten(count)? },
            accumulator: unsafe { g.overwritten(accumulator)? },
        })
    }

    #[expect(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        g: &Gpu,
        hidden: &HiddenLatents,
        time: &AvTime,
        video: Geometry,
        audio: AudioGeometry,
        reference_audio_rows: usize,
        work: &mut EgressWork,
    ) -> Result<PredictedLatents> {
        let video_shape = [self.video.proj.columns, video.video_tokens, 1];
        let video =
            self.video
                .forward(g, &hidden.video, time, &time.video, video_shape, 0, work)?;
        let audio = self.audio.forward(
            g,
            &hidden.audio,
            time,
            &time.audio,
            audio.shape,
            reference_audio_rows,
            work,
        )?;
        Ok(PredictedLatents { video, audio })
    }
}
