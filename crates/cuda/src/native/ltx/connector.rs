use super::{AttentionBias, AvPrompt, Gpu, ProjectedText, attention, feed_forward::FeedForward};
use crate::native::split_rope::DeviceSplitRope;
use ampweave_core::{
    ltx::{Checkpoint, TextConnectorLayout},
    model::Dtype,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;

struct Layer {
    attn: attention::Attention,
    ff: FeedForward,
}

struct Connector {
    layout: TextConnectorLayout,
    registers: Option<CudaSlice<u16>>,
    layers: Vec<Layer>,
}

impl Connector {
    fn load(g: &Gpu, pack: &Checkpoint, stream: &str, layout: TextConnectorLayout) -> Result<Self> {
        let root = format!("{stream}_embeddings_connector");
        let weights = &pack.denoiser;
        let width = layout.width;
        let registers = (layout.registers > 0)
            .then(|| -> Result<_> {
                let name = format!("model.diffusion_model.{root}.learnable_registers");
                weights.require(&name, Dtype::Bf16, &[layout.registers, width])?;
                g.upload(&weights.read_u16(&name)?)
            })
            .transpose()?;
        let layers = (0..layout.layers)
            .map(|i| {
                let name = format!("{root}.transformer_1d_blocks.{i}");
                Ok(Layer {
                    attn: attention::Attention::load_named(
                        g,
                        weights,
                        &format!("{name}.attn1"),
                        (width, width),
                        (layout.heads, layout.head_dim),
                        layout.gated,
                    )?,
                    ff: FeedForward::load_named(g, weights, &format!("{name}.ff"), width, true)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            layout,
            registers,
            layers,
        })
    }

    fn forward(
        &self,
        g: &Gpu,
        input: &CudaSlice<u16>,
        scratch: &mut CudaSlice<u8>,
    ) -> Result<CudaSlice<u16>> {
        let width = self.layout.width;
        ensure!(
            input.len().is_multiple_of(width),
            "invalid LTX projected text geometry"
        );
        let first = input.len() / width;
        let rows = self.layout.rows(first)?;
        let words = rows.checked_mul(width).context("LTX connected text size")?;
        let mut state = unsafe { g.overwritten(words)? };
        g.stream
            .memcpy_dtod(input, &mut state.slice_mut(..input.len()))?;
        if let Some(registers) = &self.registers {
            for (row, source) in self.layout.register_chunks(first)? {
                let count = source.len();
                g.stream.memcpy_dtod(
                    &registers.slice(source.start * width..source.end * width),
                    &mut state.slice_mut(row * width..(row + count) * width),
                )?;
            }
        }

        let rope = DeviceSplitRope::upload(g, &self.layout.rotary(rows)?)?;
        let route = attention::Routing {
            rotary: Some((&rope, &rope)),
            ..Default::default()
        };
        for layer in &self.layers {
            let norm = attention::normalized(g, &state, width)?;
            let update = layer.attn.forward(g, &norm, None, route, scratch)?;
            attention::add(g, &mut state, &update)?;
            let norm = attention::normalized(g, &state, width)?;
            let update = layer.ff.forward(g, &norm, scratch)?;
            attention::add(g, &mut state, &update)?;
        }
        attention::normalized(g, &state, width)
    }
}

pub struct ConnectedText {
    pub video: CudaSlice<u16>,
    pub audio: CudaSlice<u16>,
}

impl ConnectedText {
    pub fn prompt(&self) -> AvPrompt<'_> {
        AvPrompt {
            video: &self.video,
            audio: &self.audio,
            video_bias: AttentionBias::None,
            audio_bias: AttentionBias::None,
        }
    }
}

pub struct TextConnectors {
    video: Connector,
    audio: Connector,
}

impl TextConnectors {
    pub fn load(g: &Gpu, pack: &Checkpoint) -> Result<Self> {
        let [video, audio] = pack.text_connectors()?;
        Ok(Self {
            video: Connector::load(g, pack, "video", video)?,
            audio: Connector::load(g, pack, "audio", audio)?,
        })
    }

    pub fn forward(&self, g: &Gpu, text: &ProjectedText) -> Result<ConnectedText> {
        let mut scratch = unsafe { g.overwritten(1 << 20)? };
        Ok(ConnectedText {
            video: self.video.forward(g, &text.video, &mut scratch)?,
            audio: self.audio.forward(g, &text.audio, &mut scratch)?,
        })
    }
}
