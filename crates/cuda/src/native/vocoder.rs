//! Shared FP32 BigVGAN operators and generator.
use super::{Const, Gpu, Ptr, status};
use ampweave_core::model::{Dtype, WeightArchive};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use half::bf16;

type Device = CudaSlice<f32>;
const CONV_ROWS: usize = 512;

unsafe extern "C" {
    fn ampweave_h3_audio_columns(
        s: Ptr,
        x: Const,
        col: Ptr,
        channels: i32,
        extent: i32,
        first: i32,
        taps: i32,
        dilation: i32,
        rows: i32,
    ) -> i32;
    fn ampweave_h3_audio_bias(s: Ptr, x: Ptr, bias: Const, width: i32, n: usize) -> i32;
    fn ampweave_h3_audio_upsample(
        s: Ptr,
        product: Const,
        bias: Const,
        out: Ptr,
        channels: i32,
        frames: i32,
        stride: i32,
        taps: i32,
    ) -> i32;
    fn ampweave_h3_audio_activate(
        s: Ptr,
        x: Const,
        up: Const,
        down: Const,
        alpha: Const,
        inverse_beta: Const,
        work: Ptr,
        out: Ptr,
        width: i32,
        rows: i32,
    ) -> i32;
    fn ampweave_vocoder_finish(s: Ptr, x: Ptr, n: usize, scale: f32, clamp: bool) -> i32;
}

pub(super) fn values(a: &WeightArchive, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let t = a.tensor(name)?;
    ensure!(t.shape == shape, "invalid vocoder tensor shape {name}");
    Ok(match t.dtype {
        Dtype::F32 => a
            .read(name)?
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
        Dtype::Bf16 => a
            .read_u16(name)?
            .into_iter()
            .map(|b| bf16::from_bits(b).to_f32())
            .collect(),
        _ => anyhow::bail!("unsupported vocoder tensor type {name}"),
    })
}

pub(super) fn parameter(g: &Gpu, a: &WeightArchive, name: &str, shape: &[usize]) -> Result<Device> {
    g.upload(&values(a, name, shape)?)
}

pub(super) struct Conv {
    input: usize,
    output: usize,
    taps: usize,
    dilation: usize,
    weights: Device,
    bias: Option<Device>,
}

impl Conv {
    pub(super) fn load(
        g: &Gpu,
        a: &WeightArchive,
        name: &str,
        (input, output): (usize, usize),
        taps: usize,
        dilation: usize,
        bias: bool,
    ) -> Result<Self> {
        let original = values(a, &format!("{name}.weight"), &[output, input, taps])?;
        let weights = if taps == 1 {
            original
        } else {
            let mut packed = vec![0.; original.len()];
            for (src, dst) in original
                .chunks_exact(input * taps)
                .zip(packed.chunks_exact_mut(input * taps))
            {
                for c in 0..input {
                    for t in 0..taps {
                        dst[t * input + c] = src[c * taps + t];
                    }
                }
            }
            packed
        };
        Ok(Self {
            input,
            output,
            taps,
            dilation,
            weights: g.upload(&weights)?,
            bias: bias
                .then(|| parameter(g, a, &format!("{name}.bias"), &[output]))
                .transpose()?,
        })
    }

    pub(super) fn run(&self, g: &Gpu, x: &Device, columns: &mut Device) -> Result<Device> {
        let rows = x.len() / self.input;
        let mut out: Device = unsafe { g.overwritten(rows * self.output)? };
        let k = self.input * self.taps;
        if self.taps == 1 {
            g.gemm_f32(x, &self.weights, &mut out, (rows, k, self.output), true)?;
        } else {
            for first in (0..rows).step_by(CONV_ROWS) {
                let take = (rows - first).min(CONV_ROWS);
                let mut c = columns.slice_mut(..take * k);
                status(
                    unsafe {
                        ampweave_h3_audio_columns(
                            g.raw(),
                            g.read(x),
                            g.write(&mut c),
                            self.input as i32,
                            rows as i32,
                            first as i32,
                            self.taps as i32,
                            self.dilation as i32,
                            take as i32,
                        )
                    },
                    "vocoder convolution gather",
                )?;
                g.gemm_f32_view(
                    &c,
                    &self.weights,
                    &mut out.slice_mut(first * self.output..(first + take) * self.output),
                    (take, k, self.output),
                    true,
                )?;
            }
        }
        if let Some(bias) = &self.bias {
            let n = out.len();
            status(
                unsafe {
                    ampweave_h3_audio_bias(
                        g.raw(),
                        g.write(&mut out),
                        g.read(bias),
                        self.output as i32,
                        n,
                    )
                },
                "vocoder convolution bias",
            )?;
        }
        Ok(out)
    }
}

struct Upsample {
    input: usize,
    output: usize,
    taps: usize,
    stride: usize,
    weights: Device,
    bias: Device,
}

impl Upsample {
    fn load(
        g: &Gpu,
        a: &WeightArchive,
        name: &str,
        input: usize,
        output: usize,
        stride: usize,
        taps: usize,
    ) -> Result<Self> {
        let w = values(a, &format!("{name}.weight"), &[input, output, taps])?;
        let mut packed = vec![0.; w.len()];
        for c in 0..input {
            for o in 0..output {
                for tap in 0..taps {
                    packed[(tap * output + o) * input + c] = w[(c * output + o) * taps + tap];
                }
            }
        }
        Ok(Self {
            input,
            output,
            taps,
            stride,
            weights: g.upload(&packed)?,
            bias: parameter(g, a, &format!("{name}.bias"), &[output])?,
        })
    }

    fn run(&self, g: &Gpu, x: &Device) -> Result<Device> {
        let rows = x.len() / self.input;
        let n = self.taps * self.output;
        let mut product: Device = unsafe { g.overwritten(rows * n)? };
        g.gemm_f32(x, &self.weights, &mut product, (rows, self.input, n), true)?;
        let mut out: Device = unsafe { g.overwritten(rows * self.stride * self.output)? };
        status(
            unsafe {
                ampweave_h3_audio_upsample(
                    g.raw(),
                    g.read(&product),
                    g.read(&self.bias),
                    g.write(&mut out),
                    self.output as i32,
                    rows as i32,
                    self.stride as i32,
                    self.taps as i32,
                )
            },
            "vocoder transposed convolution",
        )?;
        Ok(out)
    }
}

struct Activation {
    up: Device,
    down: Device,
    alpha: Device,
    inv_beta: Device,
}

impl Activation {
    fn load(g: &Gpu, a: &WeightArchive, name: &str, width: usize) -> Result<Self> {
        let alpha = values(a, &format!("{name}.act.alpha"), &[width])?;
        let beta = values(a, &format!("{name}.act.beta"), &[width])?;
        Ok(Self {
            up: parameter(g, a, &format!("{name}.upsample.filter"), &[1, 1, 12])?,
            down: parameter(
                g,
                a,
                &format!("{name}.downsample.lowpass.filter"),
                &[1, 1, 12],
            )?,
            alpha: g.upload(&alpha.into_iter().map(f32::exp).collect::<Vec<_>>())?,
            inv_beta: g.upload(
                &beta
                    .into_iter()
                    .map(|v| (v.exp() + 1e-9).recip())
                    .collect::<Vec<_>>(),
            )?,
        })
    }

    fn run(&self, g: &Gpu, x: &Device, scratch: &mut Device) -> Result<Device> {
        let width = self.alpha.len();
        ensure!(
            scratch.len() >= 2 * x.len(),
            "short vocoder filter workspace"
        );
        let mut out: Device = unsafe { g.overwritten(x.len())? };
        status(
            unsafe {
                ampweave_h3_audio_activate(
                    g.raw(),
                    g.read(x),
                    g.read(&self.up),
                    g.read(&self.down),
                    g.read(&self.alpha),
                    g.read(&self.inv_beta),
                    g.write(scratch),
                    g.write(&mut out),
                    width as i32,
                    (x.len() / width) as i32,
                )
            },
            "vocoder anti-aliased Snake activation",
        )?;
        Ok(out)
    }
}

struct Residual {
    convs: Vec<(Activation, Conv)>,
}

pub(super) struct AudioScratch {
    pub columns: Device,
    high: Device,
}

impl Residual {
    fn load(
        g: &Gpu,
        a: &WeightArchive,
        base: &str,
        width: usize,
        filter: &Filter,
        names: Names,
    ) -> Result<Self> {
        let taps = filter.taps;
        let mut convs = Vec::with_capacity(2 * filter.dilation.len());
        for (i, &dilation) in filter.dilation.iter().enumerate() {
            for (sub, d) in [dilation, 1].into_iter().enumerate() {
                let act = match names {
                    Names::Flat => format!("{base}.activations.{}", 2 * i + sub),
                    Names::Split => format!("{base}.acts{}.{i}", sub + 1),
                };
                let activation = Activation::load(g, a, &act, width)?;
                let conv = Conv::load(
                    g,
                    a,
                    &format!("{base}.convs{}.{i}", sub + 1),
                    (width, width),
                    taps,
                    d,
                    true,
                )?;
                convs.push((activation, conv));
            }
        }
        Ok(Self { convs })
    }

    fn run(&self, g: &Gpu, x: &Device, scratch: &mut AudioScratch) -> Result<Device> {
        let mut prev = None;
        for pair in self.convs.chunks_exact(2) {
            let [(act1, conv1), (act2, conv2)] = pair else {
                unreachable!()
            };
            let residual = prev.as_ref().unwrap_or(x);
            let y = act1.run(g, residual, &mut scratch.high)?;
            let y = conv1.run(g, &y, &mut scratch.columns)?;
            let y = act2.run(g, &y, &mut scratch.high)?;
            let mut y = conv2.run(g, &y, &mut scratch.columns)?;
            g.add_f32(&mut y, residual, x.len())?;
            prev = Some(y);
        }
        Ok(prev.unwrap())
    }
}

#[derive(Clone, Copy)]
pub(super) enum Names {
    Flat,
    Split,
}

pub(super) struct Filter<'a> {
    pub taps: usize,
    pub dilation: &'a [usize],
}

/// Generator weights are laid out as [output,input,tap], except the
/// transposed stage kernels. The two formats differ in archive names.
pub(super) struct Spec<'a> {
    pub root: &'a str,
    pub names: Names,
    pub input: usize,
    pub hidden: usize,
    pub output: usize,
    pub upsamples: &'a [(usize, usize)],
    pub filters: &'a [Filter<'a>],
    pub post_bias: bool,
    pub clamp: bool,
}

struct Stage {
    up: Upsample,
    filters: Vec<Residual>,
}

pub(super) struct Generator {
    ingress: Conv,
    stages: Vec<Stage>,
    activation: Activation,
    egress: Conv,
    column_words: usize,
    clamp: bool,
}

impl Generator {
    pub(super) fn load(g: &Gpu, a: &WeightArchive, s: Spec<'_>) -> Result<Self> {
        let tail = match s.names {
            Names::Flat => "activation_post",
            Names::Split => "act_post",
        };
        let mut columns = s.input * 7;
        let mut stages = Vec::with_capacity(s.upsamples.len());
        let mut width = s.hidden;
        for (i, &(rate, taps)) in s.upsamples.iter().enumerate() {
            let input = width;
            width = s.hidden >> (i + 1);
            let suffix = if matches!(s.names, Names::Flat) {
                ".0"
            } else {
                ""
            };
            let up = Upsample::load(
                g,
                a,
                &format!("{}.ups.{i}{suffix}", s.root),
                input,
                width,
                rate,
                taps,
            )?;
            let mut filters = Vec::with_capacity(s.filters.len());
            for (j, filter) in s.filters.iter().enumerate() {
                columns = columns.max(width * filter.taps);
                let name = format!("{}.resblocks.{}", s.root, i * s.filters.len() + j);
                filters.push(Residual::load(g, a, &name, width, filter, s.names)?);
            }
            stages.push(Stage { up, filters });
        }
        Ok(Self {
            ingress: Conv::load(
                g,
                a,
                &format!("{}.conv_pre", s.root),
                (s.input, s.hidden),
                7,
                1,
                true,
            )?,
            stages,
            activation: Activation::load(g, a, &format!("{}.{tail}", s.root), width)?,
            egress: Conv::load(
                g,
                a,
                &format!("{}.conv_post", s.root),
                (width, s.output),
                7,
                1,
                s.post_bias,
            )?,
            column_words: CONV_ROWS * columns.max(width * 7),
            clamp: s.clamp,
        })
    }

    pub(super) fn work(&self, g: &Gpu, mut frames: usize) -> Result<AudioScratch> {
        let mut high = 0;
        for stage in &self.stages {
            frames = frames
                .checked_mul(stage.up.stride)
                .context("vocoder time extent")?;
            let words = frames
                .checked_mul(stage.up.output)
                .context("vocoder buffer extent")?;
            high = high.max(words);
        }
        ensure!(
            frames > 0 && high > 0 && i32::try_from(high).is_ok(),
            "invalid vocoder extent"
        );
        Ok(AudioScratch {
            columns: unsafe { g.overwritten(self.column_words)? },
            high: unsafe { g.overwritten(2 * high)? },
        })
    }

    pub(super) fn run(
        &self,
        g: &Gpu,
        x: &Device,
        w: &mut AudioScratch,
        cancelled: &impl Fn() -> bool,
    ) -> Result<Device> {
        let mut x = self.ingress.run(g, x, &mut w.columns)?;
        for stage in &self.stages {
            ensure!(!cancelled(), "audio decode cancelled");
            let up = stage.up.run(g, &x)?;
            let mut filters = stage.filters.iter();
            let mut sum = filters
                .next()
                .context("vocoder has no residual filters")?
                .run(g, &up, w)?;
            for filter in filters {
                let branch = filter.run(g, &up, w)?;
                g.add_f32(&mut sum, &branch, up.len())?;
            }
            let scale = 1.0 / stage.filters.len() as f32;
            status(
                unsafe {
                    ampweave_vocoder_finish(g.raw(), g.write(&mut sum), sum.len(), scale, false)
                },
                "vocoder residual average",
            )?;
            x = sum;
        }
        let x = self.activation.run(g, &x, &mut w.high)?;
        let mut x = self.egress.run(g, &x, &mut w.columns)?;
        if self.clamp {
            status(
                unsafe { ampweave_vocoder_finish(g.raw(), g.write(&mut x), x.len(), 1., true) },
                "vocoder waveform range",
            )?;
        }
        Ok(x)
    }
}
