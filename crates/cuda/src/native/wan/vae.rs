//! Native Wan VAE with original BF16 weights and bounded frame groups.
use super::{Const, Gpu, Ptr, Words, status};
use ampweave_core::{model::Dtype, wan::VaeCheckpoint};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::ptr::null;

mod encoder;
pub use encoder::{EncodedLatents, VaeEncoder};

unsafe extern "C" {
    fn ampweave_wan_vae_conv(
        stream: Ptr,
        blas: Ptr,
        x: Const,
        past: Const,
        weight: Const,
        bias: Const,
        out: Ptr,
        columns: Ptr,
        accumulation: Ptr,
        shape: *const ConvCall,
    ) -> i32;
    fn ampweave_wan_vae_norm(
        s: Ptr,
        x: Const,
        gamma: Const,
        y: Ptr,
        rows: i32,
        channels: i32,
        silu: bool,
    ) -> i32;
    fn ampweave_wan_vae_ingress(
        s: Ptr,
        x: Const,
        out: Ptr,
        total: i32,
        first: i32,
        frames: i32,
        channels: i32,
        plane: usize,
    ) -> i32;
    fn ampweave_wan_vae_time_shuffle(
        s: Ptr,
        x: Const,
        out: Ptr,
        frames: i32,
        channels: i32,
        plane: usize,
    ) -> i32;
    fn ampweave_qwen_image_vae_attention(
        s: Ptr,
        blas: Ptr,
        qkv: Const,
        out: Ptr,
        scores: Ptr,
        weights: Ptr,
        rows: i32,
        channels: i32,
        tile: i32,
    ) -> i32;
    fn ampweave_qwen_image_vae_add(s: Ptr, out: Ptr, residual: Const, words: usize) -> i32;
}

#[repr(C)]
struct ConvCall {
    frames: i32,
    history: i32,
    height: i32,
    width: i32,
    input: i32,
    output: i32,
    time: i32,
    side: i32,
    spatial: i32,
    tile: i32,
    time_stride: i32,
}

#[derive(Clone, Copy)]
struct Shape {
    frames: usize,
    height: usize,
    width: usize,
    channels: usize,
}

impl Shape {
    fn rows(self) -> Result<usize> {
        self.frames
            .checked_mul(self.height)
            .and_then(|v| v.checked_mul(self.width))
            .filter(|&v| v > 0 && i32::try_from(v).is_ok())
            .context("invalid Wan VAE extent")
    }

    fn words(self) -> Result<usize> {
        self.rows()?
            .checked_mul(self.channels)
            .context("Wan VAE span overflow")
    }

    fn allocate(self, g: &Gpu) -> Result<Clip> {
        Ok(Clip {
            shape: self,
            words: unsafe { g.overwritten(self.words()?)? },
        })
    }
}

struct Clip {
    shape: Shape,
    words: Words,
}

impl Clip {
    fn subframes(&self, g: &Gpu, first: usize, frames: usize) -> Result<Self> {
        let mut result = Shape {
            frames,
            ..self.shape
        }
        .allocate(g)?;
        let span = self.words.len() / self.shape.frames;
        g.stream.memcpy_dtod(
            &self.words.slice(first * span..(first + frames) * span),
            &mut result.words,
        )?;
        Ok(result)
    }

    fn append(&self, g: &Gpu, next: &Clip) -> Result<Self> {
        let s = self.shape;
        ensure!(
            (s.height, s.width, s.channels)
                == (next.shape.height, next.shape.width, next.shape.channels),
            "Wan deferred feature extent changed"
        );
        let mut result = Shape {
            frames: s.frames + next.shape.frames,
            ..s
        }
        .allocate(g)?;
        let split = self.words.len();
        g.stream
            .memcpy_dtod(&self.words, &mut result.words.slice_mut(..split))?;
        g.stream
            .memcpy_dtod(&next.words, &mut result.words.slice_mut(split..))?;
        Ok(result)
    }
}

#[derive(Clone, Copy)]
#[repr(i32)]
enum Spatial {
    Same = 0,
    Up = 1,
    Down = 2,
}

impl Spatial {
    fn extent(self, n: usize) -> Result<usize> {
        match self {
            Self::Same => Ok(n),
            Self::Up => n.checked_mul(2).context("Wan VAE spatial extent overflow"),
            Self::Down => Ok(n / 2),
        }
    }
}

struct Scratch {
    columns: Words,
    accumulation: CudaSlice<f32>,
    tile: i32,
}

impl Scratch {
    fn new(g: &Gpu, tile: usize, base: usize) -> Result<Self> {
        Ok(Self {
            columns: unsafe {
                g.overwritten(
                    tile.checked_mul(108 * base)
                        .context("Wan column span overflow")?,
                )?
            },
            accumulation: unsafe {
                g.overwritten(
                    tile.checked_mul(12 * base)
                        .context("Wan accumulation span overflow")?,
                )?
            },
            tile: tile.try_into()?,
        })
    }
}

struct History {
    slots: Vec<Option<Clip>>,
    keep: bool,
}

impl History {
    fn new(slots: usize, keep: bool) -> Self {
        Self {
            slots: std::iter::repeat_with(|| None).take(slots).collect(),
            keep,
        }
    }
}

struct Convolution {
    weight: Words,
    bias: Words,
    input: usize,
    output: usize,
    time: usize,
    time_stride: usize,
    side: usize,
    spatial: Spatial,
    history: Option<usize>,
}

impl Convolution {
    fn forward(
        &self,
        g: &Gpu,
        x: Clip,
        store: &mut History,
        scratch: &mut Scratch,
    ) -> Result<Clip> {
        let s = x.shape;
        ensure!(
            s.channels == self.input,
            "Wan VAE convolution channel mismatch"
        );
        let prior = self.history.and_then(|i| store.slots[i].as_ref());
        let frames = if self.time_stride == 2 {
            if prior.is_none() {
                ensure!(
                    s.frames == 1 && self.input == self.output,
                    "invalid Wan temporal prefix"
                );
                if let Some(i) = self.history.filter(|_| store.keep) {
                    store.slots[i] = Some(x.subframes(g, 0, 1)?);
                }
                return Ok(x);
            }
            ensure!(s.frames >= 2, "short Wan temporal downsample group");
            s.frames / 2
        } else {
            s.frames
        };
        let result = Shape {
            frames,
            channels: self.output,
            height: self.spatial.extent(s.height)?,
            width: self.spatial.extent(s.width)?,
            ..s
        };
        let mut output = result.allocate(g)?;
        let args = ConvCall {
            frames: s.frames.try_into()?,
            history: prior.map_or(0, |old| old.shape.frames).try_into()?,
            height: s.height.try_into()?,
            width: s.width.try_into()?,
            input: self.input.try_into()?,
            output: self.output.try_into()?,
            time: self.time.try_into()?,
            side: self.side.try_into()?,
            spatial: self.spatial as i32,
            tile: scratch.tile,
            time_stride: self.time_stride.try_into()?,
        };
        status(
            unsafe {
                ampweave_wan_vae_conv(
                    g.raw(),
                    g.blas,
                    g.read(&x.words),
                    prior.map_or(null(), |p| g.read(&p.words)),
                    g.read(&self.weight),
                    g.read(&self.bias),
                    g.write(&mut output.words),
                    g.write(&mut scratch.columns),
                    g.write(&mut scratch.accumulation),
                    &args,
                )
            },
            "Wan VAE causal convolution",
        )?;
        if let Some(i) = self.history.filter(|_| store.keep) {
            let tail = if self.time_stride == 2 {
                x.subframes(g, s.frames - 1, 1)?
            } else if s.frames <= 2 {
                x
            } else {
                x.subframes(g, s.frames - 2, 2)?
            };
            store.slots[i] = Some(tail);
        }
        Ok(output)
    }
}

fn normalize(g: &Gpu, x: &Clip, gamma: &Words, silu: bool) -> Result<Clip> {
    let mut y = x.shape.allocate(g)?;
    status(
        unsafe {
            ampweave_wan_vae_norm(
                g.raw(),
                g.read(&x.words),
                g.read(gamma),
                g.write(&mut y.words),
                x.shape.rows()?.try_into()?,
                x.shape.channels.try_into()?,
                silu,
            )
        },
        "Wan VAE channel RMS normalization",
    )?;
    Ok(y)
}

fn add(g: &Gpu, x: &mut Clip, y: &Clip) -> Result<()> {
    status(
        unsafe {
            ampweave_qwen_image_vae_add(
                g.raw(),
                g.write(&mut x.words),
                g.read(&y.words),
                y.words.len(),
            )
        },
        "Wan VAE residual addition",
    )
}

struct Residual {
    first: Convolution,
    second: Convolution,
    gamma: [Words; 2],
    shortcut: Option<Convolution>,
}

impl Residual {
    fn forward(&self, g: &Gpu, x: Clip, h: &mut History, w: &mut Scratch) -> Result<Clip> {
        let a = self
            .first
            .forward(g, normalize(g, &x, &self.gamma[0], true)?, h, w)?;
        let n = normalize(g, &a, &self.gamma[1], true)?;
        drop(a);
        let mut y = self.second.forward(g, n, h, w)?;
        let x = match &self.shortcut {
            Some(projection) => projection.forward(g, x, h, w)?,
            None => x,
        };
        add(g, &mut y, &x)?;
        Ok(y)
    }
}

struct Attention {
    norm: Words,
    qkv: Convolution,
    proj: Convolution,
}

impl Attention {
    fn forward(&self, g: &Gpu, x: Clip, h: &mut History, w: &mut Scratch) -> Result<Clip> {
        let s = x.shape;
        let qkv = self
            .qkv
            .forward(g, normalize(g, &x, &self.norm, false)?, h, w)?;
        let mut mix = s.allocate(g)?;
        let n = s.height * s.width;
        let tile = n.min(128);
        let mut scores = unsafe { g.overwritten::<f32>(n * tile)? };
        let mut weights = unsafe { g.overwritten::<u16>(n * tile)? };
        for t in 0..s.frames {
            let start = t * n * s.channels;
            let end = (t + 1) * n * s.channels;
            status(
                unsafe {
                    ampweave_qwen_image_vae_attention(
                        g.raw(),
                        g.blas,
                        g.read_view(&qkv.words.slice(3 * start..3 * end)),
                        g.write(&mut mix.words.slice_mut(start..end)),
                        g.write(&mut scores),
                        g.write(&mut weights),
                        n.try_into()?,
                        s.channels.try_into()?,
                        tile.try_into()?,
                    )
                },
                "Wan VAE per-frame spatial attention",
            )?;
        }
        drop(qkv);
        let mut output = self.proj.forward(g, mix, h, w)?;
        add(g, &mut output, &x)?;
        Ok(output)
    }
}

struct Upsample {
    time: Option<Convolution>,
    spatial: Convolution,
}

impl Upsample {
    fn forward(
        &self,
        g: &Gpu,
        x: Clip,
        first: bool,
        h: &mut History,
        w: &mut Scratch,
    ) -> Result<Clip> {
        let x = match &self.time {
            Some(time) if !first => {
                let s = x.shape;
                let phases = time.forward(g, x, h, w)?;
                let mut doubled = Shape {
                    frames: s.frames * 2,
                    ..s
                }
                .allocate(g)?;
                status(
                    unsafe {
                        ampweave_wan_vae_time_shuffle(
                            g.raw(),
                            g.read(&phases.words),
                            g.write(&mut doubled.words),
                            s.frames.try_into()?,
                            s.channels.try_into()?,
                            s.height * s.width,
                        )
                    },
                    "Wan VAE temporal upsampling",
                )?;
                doubled
            }
            _ => x,
        };
        self.spatial.forward(g, x, h, w)
    }
}

struct Loader<'a> {
    g: &'a Gpu,
    checkpoint: &'a VaeCheckpoint,
    slots: usize,
}

impl Loader<'_> {
    fn words(&self, key: &str, shape: &[usize]) -> Result<Words> {
        let a = &self.checkpoint.weights;
        a.require(key, Dtype::Bf16, shape)?;
        self.g.upload(&a.read_u16(key)?)
    }

    fn norm(&self, name: &str, channels: usize, spatial: bool) -> Result<Words> {
        let shape = [channels, 1, 1, 1];
        self.words(
            &format!("{name}.gamma"),
            &shape[..if spatial { 3 } else { 4 }],
        )
    }

    fn conv(
        &mut self,
        name: &str,
        input: usize,
        output: usize,
        (time, side): (usize, usize),
        spatial: Spatial,
    ) -> Result<Convolution> {
        let a = &self.checkpoint.weights;
        let name_w = format!("{name}.weight");
        let shape = [output, input, time, side, side];
        // Spatial resampling and attention use Conv2d records.
        let spatial_weight = [output, input, side, side];
        let expected = if a.tensor(&name_w)?.shape.len() == 4 {
            &spatial_weight[..]
        } else {
            &shape[..]
        };
        a.require(&name_w, Dtype::Bf16, expected)?;
        ensure!(
            expected.len() == 5 || time == 1,
            "missing Wan temporal convolution taps"
        );
        let original = a.read_u16(&name_w)?;
        let taps = time * side * side;
        let weight = if taps == 1 {
            self.g.upload(&original)?
        } else {
            let mut packed = vec![0; original.len()];
            for (src, dst) in original
                .chunks_exact(taps * input)
                .zip(packed.chunks_exact_mut(taps * input))
            {
                for c in 0..input {
                    for tap in 0..taps {
                        dst[tap * input + c] = src[c * taps + tap];
                    }
                }
            }
            self.g.upload(&packed)?
        };
        let history = (time > 1).then(|| {
            let id = self.slots;
            self.slots += 1;
            id
        });
        Ok(Convolution {
            weight,
            bias: self.words(&format!("{name}.bias"), &[output])?,
            input,
            output,
            time,
            time_stride: 1,
            side,
            spatial,
            history,
        })
    }

    fn residual(&mut self, root: &str, input: usize, output: usize) -> Result<Residual> {
        let same = Spatial::Same;
        Ok(Residual {
            gamma: [
                self.norm(&format!("{root}.residual.0"), input, false)?,
                self.norm(&format!("{root}.residual.3"), output, false)?,
            ],
            first: self.conv(&format!("{root}.residual.2"), input, output, (3, 3), same)?,
            second: self.conv(&format!("{root}.residual.6"), output, output, (3, 3), same)?,
            shortcut: (input != output)
                .then(|| self.conv(&format!("{root}.shortcut"), input, output, (1, 1), same))
                .transpose()?,
        })
    }

    fn attention(&mut self, root: &str, width: usize) -> Result<Attention> {
        Ok(Attention {
            norm: self.norm(&format!("{root}.norm"), width, true)?,
            qkv: self.conv(
                &format!("{root}.to_qkv"),
                width,
                3 * width,
                (1, 1),
                Spatial::Same,
            )?,
            proj: self.conv(&format!("{root}.proj"), width, width, (1, 1), Spatial::Same)?,
        })
    }
}

struct Stage {
    residuals: [Residual; 3],
    upsample: Option<Upsample>,
}

pub struct DecodedFrames {
    /// Raw BF16 decoder values in [T, H, W, RGB] order.
    pub rgb: Words,
    pub shape: [usize; 3],
}

pub struct VaeDecoder {
    post: Convolution,
    entry: Convolution,
    mid: (Residual, Attention, Residual),
    stages: Vec<Stage>,
    head: (Words, Convolution),
    slots: usize,
    base: usize,
}

impl VaeDecoder {
    pub fn load(g: &Gpu, checkpoint: &VaeCheckpoint) -> Result<Self> {
        let base = checkpoint.base;
        let wide = 4 * base;
        let z = VaeCheckpoint::LATENT;
        let mut a = Loader {
            g,
            checkpoint,
            slots: 0,
        };
        let same = Spatial::Same;
        let post = a.conv("conv2", z, z, (1, 1), same)?;
        let entry = a.conv("decoder.conv1", z, wide, (3, 3), same)?;
        let mid = (
            a.residual("decoder.middle.0", wide, wide)?,
            a.attention("decoder.middle.1", wide)?,
            a.residual("decoder.middle.2", wide, wide)?,
        );
        let mut stages = Vec::new();
        let mut input = wide;
        for (index, output) in [wide, wide, 2 * base, base].into_iter().enumerate() {
            let root = |layer| format!("decoder.upsamples.{}", 4 * index + layer);
            let residuals = [
                a.residual(&root(0), input, output)?,
                a.residual(&root(1), output, output)?,
                a.residual(&root(2), output, output)?,
            ];
            let upsample = if index < 3 {
                let time = (index < 2)
                    .then(|| {
                        a.conv(
                            &format!("{}.time_conv", root(3)),
                            output,
                            2 * output,
                            (3, 1),
                            same,
                        )
                    })
                    .transpose()?;
                let spatial = a.conv(
                    &format!("{}.resample.1", root(3)),
                    output,
                    output / 2,
                    (1, 3),
                    Spatial::Up,
                )?;
                Some(Upsample { time, spatial })
            } else {
                None
            };
            stages.push(Stage {
                residuals,
                upsample,
            });
            input = output / 2;
        }
        let head = (
            a.norm("decoder.head.0", base, false)?,
            a.conv("decoder.head.2", base, VaeCheckpoint::RGB, (3, 3), same)?,
        );
        Ok(Self {
            post,
            entry,
            mid,
            stages,
            head,
            slots: a.slots,
            base,
        })
    }

    /// Decode FP32 VAE-space [16,T,H,W], handing at most two frames to `emit` at a time.
    pub fn decode(
        &self,
        g: &Gpu,
        latent: &CudaSlice<f32>,
        shape: [usize; 3],
        tile: usize,
        mut emit: impl FnMut(DecodedFrames) -> Result<()>,
    ) -> Result<()> {
        let [frames, height, width] = shape;
        let out = VaeCheckpoint::output_shape(shape)?;
        let z = VaeCheckpoint::LATENT;
        let input = Shape {
            frames,
            height,
            width,
            channels: z,
        };
        ensure!(
            tile > 0 && latent.len() == input.words()?,
            "invalid Wan VAE input extent"
        );
        let tile = tile.min(
            out[1]
                .checked_mul(out[2])
                .context("Wan output plane overflow")?,
        );
        let mut scratch = Scratch::new(g, tile, self.base)?;
        let mut history = History::new(self.slots, frames > 1);
        let mut first = 0;
        while first < frames {
            let count = if first == 0 {
                1
            } else {
                (frames - first).min(2)
            };
            let mut x = Shape {
                frames: count,
                ..input
            }
            .allocate(g)?;
            status(
                unsafe {
                    ampweave_wan_vae_ingress(
                        g.raw(),
                        g.read(latent),
                        g.write(&mut x.words),
                        frames.try_into()?,
                        first.try_into()?,
                        count.try_into()?,
                        z.try_into()?,
                        height * width,
                    )
                },
                "Wan VAE latent layout",
            )?;
            let x = self.post.forward(g, x, &mut history, &mut scratch)?;
            let x = self.entry.forward(g, x, &mut history, &mut scratch)?;
            let x = self.mid.0.forward(g, x, &mut history, &mut scratch)?;
            let x = self.mid.1.forward(g, x, &mut history, &mut scratch)?;
            let x = self.mid.2.forward(g, x, &mut history, &mut scratch)?;
            self.finish(g, x, 0, first == 0, &mut history, &mut scratch, &mut emit)?;
            first += count;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn finish(
        &self,
        g: &Gpu,
        mut x: Clip,
        index: usize,
        first: bool,
        h: &mut History,
        w: &mut Scratch,
        emit: &mut impl FnMut(DecodedFrames) -> Result<()>,
    ) -> Result<()> {
        if let Some(stage) = self.stages.get(index) {
            for block in &stage.residuals {
                x = block.forward(g, x, h, w)?;
            }
            if let Some(up) = &stage.upsample {
                x = up.forward(g, x, first, h, w)?;
                if up.time.is_some() && x.shape.frames > 2 {
                    for t in (0..x.shape.frames).step_by(2) {
                        let chunk = x.subframes(g, t, (x.shape.frames - t).min(2))?;
                        self.finish(g, chunk, index + 1, first, h, w, emit)?;
                    }
                    return Ok(());
                }
            }
            return self.finish(g, x, index + 1, first, h, w, emit);
        }
        let n = normalize(g, &x, &self.head.0, true)?;
        drop(x);
        let out = self.head.1.forward(g, n, h, w)?;
        let s = out.shape;
        emit(DecodedFrames {
            rgb: out.words,
            shape: [s.frames, s.height, s.width],
        })
    }
}
