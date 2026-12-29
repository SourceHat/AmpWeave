use super::{
    AttentionBias, AvFeedForward, FeedForwardWork, Gpu, HiddenLatents,
    attention::{Attention, Routing, add, normalized},
};
use crate::native::{
    ltx_modulation::{AffineMode, BlockModulations, BlockTables, Modulation},
    ltx_time::AvTime,
    split_rope::{DeviceAvRope, DeviceSplitRope},
};
use ampweave_core::ltx::{Checkpoint, TimeRole};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;

#[derive(Clone, Copy)]
pub struct AvPrompt<'a> {
    pub video: &'a CudaSlice<u16>,
    pub audio: &'a CudaSlice<u16>,
    pub video_bias: AttentionBias<'a>,
    pub audio_bias: AttentionBias<'a>,
}

#[derive(Clone, Copy)]
pub struct AvBlockOptions<'a> {
    pub video: bool,
    pub audio: bool,
    pub audio_to_video: bool,
    pub video_to_audio: bool,
    pub value_only_self_attention: bool,
    pub video_self_bias: AttentionBias<'a>,
}

impl Default for AvBlockOptions<'_> {
    fn default() -> Self {
        Self {
            video: true,
            audio: true,
            audio_to_video: true,
            video_to_audio: true,
            value_only_self_attention: false,
            video_self_bias: AttentionBias::None,
        }
    }
}

fn affine(
    g: &Gpu,
    input: &CudaSlice<u16>,
    clock: &Modulation<'_>,
    parts: [u32; 2],
    mode: AffineMode,
) -> Result<CudaSlice<u16>> {
    let mut output = unsafe { g.overwritten(input.len())? };
    clock.transform(g, 0, input, &mut output, parts, mode)?;
    Ok(output)
}

struct StreamAttention {
    self_attention: Attention,
    text_attention: Attention,
    local_role: TimeRole,
    prompt_role: TimeRole,
    affine_mode: AffineMode,
    prompt_adaln: bool,
    width: usize,
}

impl StreamAttention {
    fn load(g: &Gpu, pack: &Checkpoint, layer: usize, video: bool) -> Result<Self> {
        use AffineMode::*;
        use TimeRole::*;
        let (stream, text, own, prompt, mode, self_name, text_name) = if video {
            (
                pack.video,
                pack.video_text_width,
                VideoSelf,
                VideoPrompt,
                FusedRms,
                "attn1",
                "attn2",
            )
        } else {
            (
                pack.audio,
                pack.audio_text_width,
                AudioSelf,
                AudioPrompt,
                StagedRms,
                "audio_attn1",
                "audio_attn2",
            )
        };
        let load = |name, keys| {
            Attention::load(
                g,
                pack,
                layer,
                name,
                stream.width,
                keys,
                stream.heads,
                stream.head_dim,
            )
        };
        Ok(Self {
            self_attention: load(self_name, stream.width)?,
            text_attention: load(text_name, text)?,
            local_role: own,
            prompt_role: prompt,
            affine_mode: mode,
            prompt_adaln: pack.time.prompt_adaln(),
            width: stream.width,
        })
    }

    #[expect(clippy::too_many_arguments)]
    fn apply(
        &self,
        g: &Gpu,
        state: &mut CudaSlice<u16>,
        rope: &DeviceSplitRope,
        context: (&CudaSlice<u16>, AttentionBias<'_>),
        self_route: (bool, AttentionBias<'_>),
        mods: &BlockModulations<'_>,
        scratch: &mut CudaSlice<u8>,
    ) -> Result<()> {
        let clock = mods.get(self.local_role)?;
        {
            let input = affine(g, state, clock, [0, 1], self.affine_mode)?;
            let route = Routing {
                rotary: Some((rope, rope)),
                bias: self_route.1,
                value_only: self_route.0,
            };
            let update = self
                .self_attention
                .forward(g, &input, None, route, scratch)?;
            clock.add_residual(g, 0, state, &update, 2, true)?;
        }
        let route = Routing {
            bias: context.1,
            ..Routing::default()
        };
        if self.prompt_adaln {
            let input = affine(g, state, clock, [6, 7], AffineMode::FusedRms)?;
            let ctx = affine(
                g,
                context.0,
                mods.get(self.prompt_role)?,
                [0, 1],
                AffineMode::NoNorm,
            )?;
            let update = self
                .text_attention
                .forward(g, &input, Some(&ctx), route, scratch)?;
            clock.add_residual(g, 0, state, &update, 8, false)?;
        } else {
            let input = normalized(g, state, self.width)?;
            let update = self
                .text_attention
                .forward(g, &input, Some(context.0), route, scratch)?;
            add(g, state, &update)?;
        }
        Ok(())
    }
}

/// Original BF16 LTX video/audio transformer block. Context rows are the
/// outputs of the two caption connectors, with optional additive masks.
pub struct AvBlock {
    tables: BlockTables,
    video: StreamAttention,
    audio: StreamAttention,
    audio_to_video: Attention,
    video_to_audio: Attention,
    feed_forward: AvFeedForward,
}

pub struct AvBlockWork {
    affine: CudaSlice<u8>,
    ff: FeedForwardWork,
}

impl AvBlock {
    pub fn load(g: &Gpu, pack: &Checkpoint, layer: usize) -> Result<Self> {
        ensure!(layer < pack.layers, "LTX block index out of range");
        let cross = |name, qw, kw| {
            Attention::load(
                g,
                pack,
                layer,
                name,
                qw,
                kw,
                pack.audio.heads,
                pack.audio.head_dim,
            )
        };
        Ok(Self {
            tables: BlockTables::load(g, pack, layer)?,
            video: StreamAttention::load(g, pack, layer, true)?,
            audio: StreamAttention::load(g, pack, layer, false)?,
            audio_to_video: cross("audio_to_video_attn", pack.video.width, pack.audio.width)?,
            video_to_audio: cross("video_to_audio_attn", pack.audio.width, pack.video.width)?,
            feed_forward: AvFeedForward::load(g, pack, layer)?,
        })
    }

    pub fn workspace(&self, g: &Gpu, ff_rows: usize) -> Result<AvBlockWork> {
        Ok(AvBlockWork {
            affine: unsafe { g.overwritten(1 << 20)? },
            ff: self.feed_forward.workspace(g, ff_rows)?,
        })
    }

    #[doc(hidden)]
    pub fn probe_wide_bias(&mut self, enabled: bool) {
        for attention in [
            &mut self.video.self_attention,
            &mut self.video.text_attention,
            &mut self.audio.self_attention,
            &mut self.audio.text_attention,
            &mut self.audio_to_video,
            &mut self.video_to_audio,
        ] {
            attention.wide_bias = enabled;
        }
    }

    #[doc(hidden)]
    pub fn probe_audio_value(
        &self,
        g: &Gpu,
        audio: &CudaSlice<u16>,
        time: &AvTime,
        work: &mut AvBlockWork,
    ) -> Result<[CudaSlice<u16>; 3]> {
        let mods = self.tables.prepare(g, time)?;
        let input = affine(
            g,
            audio,
            mods.get(TimeRole::AudioSelf)?,
            [0, 1],
            AffineMode::StagedRms,
        )?;
        let [fast, wide] = self
            .audio
            .self_attention
            .compare_value(g, &input, &mut work.affine)?;
        Ok([input, fast, wide])
    }

    #[expect(clippy::too_many_arguments)]
    pub fn apply(
        &self,
        g: &Gpu,
        state: &mut HiddenLatents,
        prompt: AvPrompt<'_>,
        time: &AvTime,
        rope: &DeviceAvRope,
        opts: AvBlockOptions<'_>,
        work: &mut AvBlockWork,
    ) -> Result<()> {
        use AffineMode::*;
        use TimeRole::*;
        let mods = self.tables.prepare(g, time)?;
        let run_audio = opts.audio && !state.audio.is_empty();
        let a2v = opts.video && opts.audio_to_video && !state.audio.is_empty();
        let v2a = run_audio && opts.video_to_audio;
        if opts.video {
            self.video.apply(
                g,
                &mut state.video,
                &rope.video,
                (prompt.video, prompt.video_bias),
                (opts.value_only_self_attention, opts.video_self_bias),
                &mods,
                &mut work.affine,
            )?;
        }
        if run_audio {
            self.audio.apply(
                g,
                &mut state.audio,
                &rope.audio,
                (prompt.audio, prompt.audio_bias),
                (opts.value_only_self_attention, AttentionBias::None),
                &mods,
                &mut work.affine,
            )?;
        }
        if a2v || v2a {
            let video_clock = mods.get(VideoCross)?;
            let audio_clock = mods.get(AudioCross)?;
            let audio = normalized(g, &state.audio, self.audio.width)?;
            // Both cross directions read the same audio RMS; V->A sees the updated video.
            if a2v {
                let vq = affine(g, &state.video, video_clock, [1, 0], FusedRms)?;
                let akv = affine(g, &audio, audio_clock, [1, 0], NoNorm)?;
                let route = Routing {
                    rotary: Some((&rope.video_cross, rope.audio_cross())),
                    ..Routing::default()
                };
                let out =
                    self.audio_to_video
                        .forward(g, &vq, Some(&akv), route, &mut work.affine)?;
                mods.get(AudioToVideoGate)?
                    .add_residual(g, 0, &mut state.video, &out, 0, true)?;
            }
            if v2a {
                let aq = affine(g, &audio, audio_clock, [3, 2], NoNorm)?;
                let vkv = affine(g, &state.video, video_clock, [3, 2], FusedRms)?;
                let route = Routing {
                    rotary: Some((rope.audio_cross(), &rope.video_cross)),
                    ..Routing::default()
                };
                let out =
                    self.video_to_audio
                        .forward(g, &aq, Some(&vkv), route, &mut work.affine)?;
                mods.get(VideoToAudioGate)?
                    .add_residual(g, 0, &mut state.audio, &out, 0, true)?;
            }
        }
        self.feed_forward.apply_enabled(
            g,
            opts.video.then_some(&mut state.video),
            run_audio.then_some(&mut state.audio),
            &mods,
            &mut work.ff,
        )
    }
}
