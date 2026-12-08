use super::{
    Attention, AttentionKind, Conditioning, Const, Expert, Geometry, Gpu, PatchEmbedding,
    Projection, Ptr, TextKv, VideoRope, Words, ampweave_wan_condition_activation, status,
    upload_words,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use std::ptr::null;
use std::rc::Rc;

unsafe extern "C" {
    fn ampweave_wan_modulation(
        stream: Ptr,
        learned: Const,
        time: Const,
        out: Ptr,
        width: i32,
        parts: i32,
        broadcast: bool,
    ) -> i32;
    fn ampweave_wan_layer_norm(
        stream: Ptr,
        input: Const,
        out: Ptr,
        rows: i32,
        width: i32,
        weight: Const,
        bias: Const,
        shift: Const,
        scale: Const,
    ) -> i32;
    fn ampweave_wan_residual(
        stream: Ptr,
        main: Ptr,
        branch: Const,
        gate: Const,
        rows: i32,
        width: i32,
    ) -> i32;
    fn ampweave_wan_unpatch(
        stream: Ptr,
        rows: Const,
        latent: Ptr,
        frames: i32,
        height: i32,
        width: i32,
        channels: i32,
    ) -> i32;
}

fn combine(g: &Gpu, learned: &Words, time: &Words, width: usize, parts: usize) -> Result<Words> {
    let broadcast = time.len() == width;
    ensure!(
        learned.len() == width * parts && (broadcast || time.len() == learned.len()),
        "invalid Wan timestep conditioning"
    );
    let mut out = unsafe { g.overwritten(learned.len())? };
    status(
        unsafe {
            ampweave_wan_modulation(
                g.raw(),
                g.read(learned),
                g.read(time),
                g.write(&mut out),
                width.try_into()?,
                parts.try_into()?,
                broadcast,
            )
        },
        "Wan layer timestep modulation",
    )?;
    Ok(out)
}

enum Norm<'a> {
    Affine(&'a Words, &'a Words),
    Modulated(&'a Words, usize),
}

fn normalize(
    g: &Gpu,
    input: &impl DevicePtr<u16>,
    out: &mut impl DevicePtrMut<u16>,
    width: usize,
    norm: Norm<'_>,
) -> Result<()> {
    let rows = input.len() / width;
    let (weight, bias, shift, scale) = match norm {
        Norm::Affine(w, b) => (g.read(w), g.read(b), null(), null()),
        Norm::Modulated(e, i) => (
            null(),
            null(),
            g.read_view(&e.slice(i * width..(i + 1) * width)),
            g.read_view(&e.slice((i + 1) * width..(i + 2) * width)),
        ),
    };
    status(
        unsafe {
            ampweave_wan_layer_norm(
                g.raw(),
                g.read_view(input),
                g.write(out),
                rows.try_into()?,
                width.try_into()?,
                weight,
                bias,
                shift,
                scale,
            )
        },
        "Wan LayerNorm",
    )
}

fn residual(
    g: &Gpu,
    main: &mut impl DevicePtrMut<u16>,
    branch: &impl DevicePtr<u16>,
    gate: Option<(&Words, usize)>,
    width: usize,
) -> Result<()> {
    let rows = main.len() / width;
    let gate = gate.map_or(null(), |(e, i)| {
        g.read_view(&e.slice(i * width..(i + 1) * width))
    });
    status(
        unsafe {
            ampweave_wan_residual(
                g.raw(),
                g.write(main),
                g.read_view(branch),
                gate,
                rows.try_into()?,
                width.try_into()?,
            )
        },
        "Wan gated or additive residual",
    )
}

struct Block {
    video: Attention,
    text: Attention,
    norm: [Words; 2],
    modulation: Words,
    up: Projection,
    down: Projection,
}

impl Block {
    fn load(g: &Gpu, expert: &Expert, block: usize) -> Result<Self> {
        let root = format!("blocks.{block}");
        let read = |name| upload_words(g, expert, &format!("{root}.{name}"));
        let h = expert.layout.hidden;
        let ff = expert.layout.intermediate;
        Ok(Self {
            video: Attention::load(g, expert, block, AttentionKind::Video)?,
            text: Attention::load(g, expert, block, AttentionKind::Text)?,
            norm: [read("norm3.weight")?, read("norm3.bias")?],
            modulation: read("modulation")?,
            up: Projection::load(g, expert, &format!("{root}.ffn.0"), h, ff)?,
            down: Projection::load(g, expert, &format!("{root}.ffn.2"), ff, h)?,
        })
    }

    fn forward(
        &self,
        g: &Gpu,
        state: &mut Words,
        text: &TextKv,
        time: &Words,
        rope: &VideoRope,
        chunk: usize,
    ) -> Result<()> {
        let width = self.up.input;
        let e = combine(g, &self.modulation, time, width, 6)?;
        {
            let mut n = unsafe { g.overwritten(state.len())? };
            normalize(g, state, &mut n, width, Norm::Modulated(&e, 0))?;
            let y = self.video.forward_video(g, &n, rope, chunk)?;
            residual(g, state, &y, Some((&e, 2)), width)?;
            drop(y);
            let [w, b] = &self.norm;
            normalize(g, state, &mut n, width, Norm::Affine(w, b))?;
            let y = self.text.forward_text(g, &n, text, chunk)?;
            residual(g, state, &y, None, width)?;
        }
        self.feed_forward(g, state, &e, chunk)
    }

    fn feed_forward(&self, g: &Gpu, state: &mut Words, e: &Words, chunk: usize) -> Result<()> {
        let width = self.up.input;
        let mid = self.up.output;
        let rows = state.len() / width;
        let tile = rows.min(chunk);
        let mut n = unsafe { g.overwritten::<u16>(tile * width)? };
        let mut wide = unsafe { g.overwritten::<u16>(tile * mid)? };
        let mut y = unsafe { g.overwritten::<u16>(tile * width)? };
        let mut scratch = unsafe { g.overwritten::<f32>(tile * width.max(mid))? };
        let up = self.up.prepare(g)?;
        let down = self.down.prepare(g)?;
        for first in (0..rows).step_by(tile) {
            let end = (first + tile).min(rows);
            let count = end - first;
            let mut x = state.slice_mut(first * width..end * width);
            let mut norm = n.slice_mut(..count * width);
            let mut f = wide.slice_mut(..count * mid);
            let mut branch = y.slice_mut(..count * width);
            normalize(g, &x, &mut norm, width, Norm::Modulated(e, 3))?;
            up.forward_into(g, &norm, &mut scratch, &mut f)?;
            let data = g.write(&mut f);
            status(
                unsafe {
                    ampweave_wan_condition_activation(
                        g.raw(),
                        data.cast_const(),
                        data,
                        f.len(),
                        false,
                    )
                },
                "Wan feed-forward GELU",
            )?;
            down.forward_into(g, &f, &mut scratch, &mut branch)?;
            residual(g, &mut x, &branch, Some((e, 5)), width)?;
        }
        Ok(())
    }
}

struct Head {
    projection: Projection,
    modulation: Words,
    channels: usize,
}

impl Head {
    fn load(g: &Gpu, expert: &Expert) -> Result<Self> {
        let h = expert.layout.hidden;
        let channels = expert.layout.output_channels;
        Ok(Self {
            projection: Projection::load(g, expert, "head.head", h, 4 * channels)?,
            modulation: upload_words(g, expert, "head.modulation")?,
            channels,
        })
    }

    fn forward(
        &self,
        g: &Gpu,
        input: &Words,
        time: &Words,
        geometry: Geometry,
        chunk: usize,
    ) -> Result<CudaSlice<f32>> {
        let width = self.projection.input;
        let out_width = self.projection.output;
        let rows = geometry.rows;
        let tile = rows.min(chunk);
        let e = combine(g, &self.modulation, time, width, 2)?;
        let words = rows
            .checked_mul(out_width)
            .context("Wan output is too large")?;
        let mut patches = unsafe { g.overwritten::<u16>(words)? };
        let mut n = unsafe { g.overwritten::<u16>(tile * width)? };
        let mut scratch = unsafe { g.overwritten(tile * out_width)? };
        let projection = self.projection.prepare(g)?;
        for first in (0..rows).step_by(tile) {
            let end = (first + tile).min(rows);
            let mut n = n.slice_mut(..(end - first) * width);
            normalize(
                g,
                &input.slice(first * width..end * width),
                &mut n,
                width,
                Norm::Modulated(&e, 0),
            )?;
            projection.forward_into(
                g,
                &n,
                &mut scratch,
                &mut patches.slice_mut(first * out_width..end * out_width),
            )?;
        }
        let [frames, height, width] = geometry.latent;
        let mut result = unsafe { g.overwritten(words)? };
        status(
            unsafe {
                ampweave_wan_unpatch(
                    g.raw(),
                    g.read(&patches),
                    g.write(&mut result),
                    frames.try_into()?,
                    height.try_into()?,
                    width.try_into()?,
                    self.channels.try_into()?,
                )
            },
            "Wan channel-major latent reconstruction",
        )?;
        Ok(result)
    }
}

/// All resident weights for one original Wan diffusion expert.
pub struct Denoiser {
    patch: PatchEmbedding,
    conditioning: Conditioning,
    blocks: Vec<Block>,
    head: Head,
}

impl Denoiser {
    pub fn load(g: &Gpu, expert: &Expert) -> Result<Self> {
        Self::load_prefix(g, expert, expert.layout.layers)
    }

    #[doc(hidden)]
    pub fn load_prefix(g: &Gpu, expert: &Expert, blocks: usize) -> Result<Self> {
        Self::load_controlled(g, expert, blocks, &|| false)
    }

    pub(super) fn load_controlled(
        g: &Gpu,
        expert: &Expert,
        blocks: usize,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Self> {
        ensure!(!cancelled(), "Wan generation cancelled");
        ensure!(
            (1..=expert.layout.layers).contains(&blocks),
            "invalid Wan layer count"
        );
        let patch = PatchEmbedding::load(g, expert)?;
        let conditioning = Conditioning::load(g, expert)?;
        let blocks = (0..blocks)
            .map(|i| {
                ensure!(!cancelled(), "Wan generation cancelled");
                Block::load(g, expert, i).with_context(|| format!("Wan block {i}"))
            })
            .collect::<Result<_>>()?;
        let head = Head::load(g, expert)?;
        Ok(Self {
            patch,
            conditioning,
            blocks,
            head,
        })
    }

    pub fn prepare<'a>(
        &'a self,
        g: &Gpu,
        text: &Words,
        geometry: Geometry,
        chunk: usize,
    ) -> Result<PreparedDenoiser<'a>> {
        self.prepare_with_rope(
            g,
            text,
            geometry,
            chunk,
            Rc::new(VideoRope::new(g, geometry)?),
        )
    }

    pub(super) fn input_channels(&self) -> usize {
        self.patch.channels
    }

    pub(super) fn prepare_with_rope<'a>(
        &'a self,
        g: &Gpu,
        text: &Words,
        geometry: Geometry,
        chunk: usize,
        rope: Rc<VideoRope>,
    ) -> Result<PreparedDenoiser<'a>> {
        let [t, h, w] = geometry.grid;
        let [frames, height, width] = geometry.latent;
        ensure!(
            chunk > 0
                && frames == t
                && height.is_multiple_of(2)
                && height / 2 == h
                && width.is_multiple_of(2)
                && width / 2 == w,
            "invalid Wan latent geometry or chunk"
        );
        let text = self.conditioning.project_text(g, text)?;
        let text_kv = self
            .blocks
            .iter()
            .map(|block| block.text.prepare_text(g, &text, chunk))
            .collect::<Result<_>>()?;
        Ok(PreparedDenoiser {
            expert: self,
            text_kv,
            geometry,
            chunk,
            rope,
        })
    }
}

/// Immutable text and positions, reused for each step on this expert.
pub struct PreparedDenoiser<'a> {
    expert: &'a Denoiser,
    text_kv: Vec<TextKv>,
    geometry: Geometry,
    chunk: usize,
    rope: Rc<VideoRope>,
}

impl PreparedDenoiser<'_> {
    /// Input and output are FP32 [C, T, H, W]; the transformer is FP16.
    pub fn predict(
        &self,
        g: &Gpu,
        latent: &CudaSlice<f32>,
        timestep: f32,
    ) -> Result<CudaSlice<f32>> {
        self.predict_controlled(g, latent, timestep, &|| false)
    }

    pub(super) fn predict_controlled(
        &self,
        g: &Gpu,
        latent: &CudaSlice<f32>,
        timestep: f32,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<CudaSlice<f32>> {
        ensure!(!cancelled(), "Wan generation cancelled");
        ensure!(timestep.is_finite(), "non-finite Wan timestep");
        let net = self.expert;
        let time = net.conditioning.project_time(g, &g.upload(&[timestep])?)?;
        let mut x = net.patch.forward(g, latent, self.geometry, self.chunk)?;
        for (i, (block, text)) in net.blocks.iter().zip(&self.text_kv).enumerate() {
            ensure!(!cancelled(), "Wan generation cancelled");
            block
                .forward(g, &mut x, text, &time.modulation, &self.rope, self.chunk)
                .with_context(|| format!("Wan block {i}"))?;
        }
        net.head
            .forward(g, &x, &time.embedding, self.geometry, self.chunk)
    }
}
