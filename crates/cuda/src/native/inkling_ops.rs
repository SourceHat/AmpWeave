use super::{Const, Gpu, Ptr, status};
use ampweave_core::ampweave::Experts;
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::{ops::Range, rc::Rc};

pub type Bf = CudaSlice<u16>;
pub type Float = CudaSlice<f32>;

#[derive(Clone)]
pub enum Tensor {
    Bf(Rc<Bf>),
    Float(Rc<Float>),
    Half(Rc<CudaSlice<u16>>),
}

impl Tensor {
    pub fn bf(&self) -> Result<&Bf> {
        match self {
            Self::Bf(t) => Ok(t),
            _ => anyhow::bail!("expected BF16 Inkling tensor"),
        }
    }

    pub fn into_bf(self) -> Result<Bf> {
        match self {
            Self::Bf(t) => {
                Rc::try_unwrap(t).map_err(|_| anyhow::anyhow!("Inkling tensor still shared"))
            }
            _ => anyhow::bail!("expected BF16 Inkling tensor"),
        }
    }

    pub fn float(&self) -> Result<&Float> {
        match self {
            Self::Float(t) => Ok(t),
            _ => anyhow::bail!("expected FP32 Inkling tensor"),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Bf(t) => t.len(),
            Self::Float(t) => t.len(),
            Self::Half(t) => t.len(),
        }
    }

    fn view(&self, gpu: &Gpu) -> View {
        match self {
            Self::Bf(t) => View {
                ptr: gpu.read(t),
                kind: 0,
            },
            Self::Float(t) => View {
                ptr: gpu.read(t),
                kind: 1,
            },
            Self::Half(t) => View {
                ptr: gpu.read(t),
                kind: 2,
            },
        }
    }
}

impl From<Bf> for Tensor {
    fn from(t: Bf) -> Self {
        Self::Bf(Rc::new(t))
    }
}
impl From<Float> for Tensor {
    fn from(t: Float) -> Self {
        Self::Float(Rc::new(t))
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct View {
    ptr: Const,
    kind: i32,
}

impl View {
    fn null() -> Self {
        Self {
            ptr: std::ptr::null(),
            kind: 0,
        }
    }
}

#[repr(C)]
struct States {
    values: [View; 16],
}

unsafe extern "C" {
    fn ampweave_inkling_cast(s: Ptr, x: View, out: Ptr, len: i32, kind: i32) -> i32;
    fn ampweave_inkling_softcap(s: Ptr, x: Const, y: Ptr, n: i32, cap: f32) -> i32;
    fn ampweave_inkling_norm(
        s: Ptr,
        x: View,
        w: View,
        y: Ptr,
        pos: Const,
        rows: i32,
        width: i32,
        groups: i32,
        l2: i32,
        threshold: f32,
        alpha: f32,
        floor: f32,
    ) -> i32;
    fn ampweave_inkling_combine(
        s: Ptr,
        a: View,
        b: View,
        c: View,
        d: View,
        out: Ptr,
        len: i32,
        op: i32,
        fp32: i32,
    ) -> i32;
    fn ampweave_inkling_join(s: Ptr, a: Const, b: Const, out: Ptr, rows: i32, width: i32) -> i32;
    fn ampweave_inkling_state_attention(
        s: Ptr,
        states: *const States,
        q: Const,
        out: Ptr,
        rows: i32,
        width: i32,
        count: i32,
    ) -> i32;
    fn ampweave_inkling_conv(
        s: Ptr,
        x: Const,
        w: View,
        dynamic: Const,
        hist: Ptr,
        out: Ptr,
        rows: i32,
        width: i32,
        kernel: i32,
        base: i32,
        dynamic_heads: i32,
        position: Const,
    ) -> i32;
    fn ampweave_inkling_route(
        s: Ptr,
        logits: Const,
        bias: Const,
        ids: Ptr,
        weights: Ptr,
        rows: i32,
        experts: i32,
        top_k: i32,
        scale: f32,
    ) -> i32;
}

pub struct Ops<'a>(pub &'a Gpu);

impl Ops<'_> {
    pub(super) fn to_half(&self, source: &Tensor) -> Result<CudaSlice<u16>> {
        let mut out = unsafe { self.0.overwritten(source.len())? };
        self.cast(source, self.0.write(&mut out), 2)?;
        Ok(out)
    }

    fn cast(&self, source: &Tensor, out: Ptr, kind: i32) -> Result<()> {
        status(
            unsafe {
                ampweave_inkling_cast(
                    self.0.raw(),
                    source.view(self.0),
                    out,
                    source.len().try_into()?,
                    kind,
                )
            },
            "Inkling tensor cast",
        )
    }

    pub fn project(
        &self,
        x: &Tensor,
        w: &Tensor,
        shape: (usize, usize, usize),
        transpose: bool,
        fp32: bool,
    ) -> Result<Tensor> {
        let len = shape.0 * shape.2;
        // GEMM uses beta = 0, so none of these result buffers are read before write.
        if !matches!(w, Tensor::Bf(_)) {
            let mut y = unsafe { self.0.overwritten::<f32>(len)? };
            match w {
                Tensor::Half(weight) => {
                    let x = self.to_half(x)?;
                    self.0.gemm(&x, weight, &mut y, shape, true, transpose)?;
                }
                Tensor::Float(weight) => {
                    if let Tensor::Float(x) = x {
                        self.0.gemm_f32(x, weight, &mut y, shape, transpose)?;
                    } else {
                        let mut values = unsafe { self.0.overwritten::<f32>(x.len())? };
                        self.cast(x, self.0.write(&mut values), 1)?;
                        self.0.gemm_f32(&values, weight, &mut y, shape, transpose)?;
                    }
                }
                Tensor::Bf(_) => unreachable!(),
            }
            let output = y.into();
            if fp32 {
                return Ok(output);
            }
            let mut bf = unsafe { self.0.overwritten::<u16>(len)? };
            self.cast(&output, self.0.write(&mut bf), 0)?;
            return Ok(bf.into());
        }
        if fp32 {
            let mut y = unsafe { self.0.overwritten::<f32>(len)? };
            self.0
                .gemm(x.bf()?, w.bf()?, &mut y, shape, false, transpose)?;
            Ok(y.into())
        } else {
            let mut y = unsafe { self.0.overwritten::<u16>(len)? };
            self.0
                .gemm(x.bf()?, w.bf()?, &mut y, shape, false, transpose)?;
            Ok(y.into())
        }
    }

    pub fn cap_logits(
        &self,
        source: &Float,
        target: &mut Float,
        (rows, stride, vocab): (usize, usize, usize),
        cap: f32,
    ) -> Result<()> {
        let gpu = self.0;
        ensure!(
            vocab <= stride && source.len() >= rows * stride && target.len() >= rows * vocab,
            "not enough logits for Inkling softcap"
        );
        let n = vocab.try_into()?;
        let input = gpu.read(source);
        let output = gpu.write(target);
        for row in 0..rows {
            // The model head pads each row; those extra scores are never sampled.
            status(
                unsafe {
                    ampweave_inkling_softcap(
                        gpu.raw(),
                        input.wrapping_byte_add(row * stride * std::mem::size_of::<f32>()),
                        output.wrapping_byte_add(row * vocab * std::mem::size_of::<f32>()),
                        n,
                        cap,
                    )
                },
                "Inkling logit softcap",
            )?;
        }
        Ok(())
    }

    pub fn norm(
        &self,
        src: &Tensor,
        weight: Option<&Tensor>,
        width: usize,
        eps: f32,
    ) -> Result<Tensor> {
        self.norm_heads(src, weight, (width, 1), eps, None)
    }

    #[expect(clippy::too_many_arguments)]
    pub fn l2_clip(
        &self,
        src: &Tensor,
        weight: Option<&Tensor>,
        channels: (usize, usize),
        limit: f32,
        positions: &CudaSlice<i32>,
        alpha: f32,
        floor: f32,
    ) -> Result<Tensor> {
        self.norm_heads(
            src,
            weight,
            channels,
            limit,
            Some((positions, alpha, floor)),
        )
    }

    fn norm_heads(
        &self,
        x: &Tensor,
        w: Option<&Tensor>,
        (width, groups): (usize, usize),
        scale: f32,
        log: Option<(&CudaSlice<i32>, f32, f32)>,
    ) -> Result<Tensor> {
        let g = self.0;
        let n = x.len();
        ensure!(
            n > 0 && n.is_multiple_of(width * groups),
            "invalid Inkling norm shape"
        );
        let rows = n / (width * groups);
        ensure!(
            w.is_none_or(|t| t.len() == width * groups),
            "invalid Inkling norm weights"
        );
        let (positions, alpha, floor) =
            log.map_or((std::ptr::null(), 0., 1.), |(p, a, f)| (g.read(p), a, f));
        let mut out = unsafe { g.overwritten::<u16>(n)? };
        status(
            unsafe {
                ampweave_inkling_norm(
                    g.raw(),
                    x.view(g),
                    w.map_or_else(View::null, |t| t.view(g)),
                    g.write(&mut out),
                    positions,
                    rows.try_into()?,
                    width.try_into()?,
                    groups.try_into()?,
                    i32::from(log.is_some()),
                    scale,
                    alpha,
                    floor,
                )
            },
            "Inkling norm",
        )?;
        Ok(out.into())
    }

    pub fn combine(
        &self,
        x: &Tensor,
        y: &Tensor,
        op: i32,
        gates: Option<(&Tensor, &Tensor)>,
        fp32: bool,
    ) -> Result<Tensor> {
        let g = self.0;
        let n = x.len();
        ensure!(
            y.len() == n && gates.is_none_or(|(a, b)| a.len() == n && b.len() == n),
            "invalid Inkling elementwise shape"
        );
        let (a, b) = gates.map_or((View::null(), View::null()), |(a, b)| {
            (a.view(g), b.view(g))
        });
        let dispatch = |ptr| {
            status(
                unsafe {
                    ampweave_inkling_combine(
                        g.raw(),
                        x.view(g),
                        y.view(g),
                        a,
                        b,
                        ptr,
                        n.try_into()?,
                        op,
                        i32::from(fp32),
                    )
                },
                "Inkling residual",
            )
        };
        if fp32 {
            let mut z = unsafe { g.overwritten::<f32>(n)? };
            dispatch(g.write(&mut z))?;
            Ok(z.into())
        } else {
            let mut z = unsafe { g.overwritten::<u16>(n)? };
            dispatch(g.write(&mut z))?;
            Ok(z.into())
        }
    }

    pub fn join(&self, a: &Tensor, b: &Tensor, width: usize) -> Result<Tensor> {
        let g = self.0;
        ensure!(
            a.len() == b.len() && a.len().is_multiple_of(width),
            "invalid Inkling gate width"
        );
        let mut out = unsafe { g.overwritten::<u16>(2 * a.len())? };
        join_planes(g, a.bf()?, b.bf()?, &mut out, a.len() / width, width)?;
        Ok(out.into())
    }

    pub fn state_attention(
        &self,
        saved: &[Tensor],
        partial: &Tensor,
        query: &Tensor,
        index: usize,
        width: usize,
    ) -> Result<Tensor> {
        let g = self.0;
        let n = partial.len();
        ensure!(
            n.is_multiple_of(width)
                && saved.len() < 16
                && saved.iter().all(|t| t.len() == n)
                && (index + 1) * width <= query.len(),
            "invalid Inkling block state shape"
        );
        let mut states = States {
            values: [View::null(); 16],
        };
        for (i, x) in saved.iter().chain([partial]).enumerate() {
            states.values[i] = x.view(g);
        }
        let mut z = unsafe { g.overwritten::<f32>(n)? };
        status(
            unsafe {
                ampweave_inkling_state_attention(
                    g.raw(),
                    &states,
                    g.read(query.float()?).wrapping_byte_add(index * width * 4),
                    g.write(&mut z),
                    (n / width).try_into()?,
                    width.try_into()?,
                    (saved.len() + 1).try_into()?,
                )
            },
            "Inkling block attention",
        )?;
        Ok(z.into())
    }

    #[expect(clippy::too_many_arguments)]
    fn conv(
        &self,
        x: &Tensor,
        weight: &Tensor,
        dyn_weight: Option<(&Tensor, usize)>,
        cache: &mut Conv,
        output: &mut Bf,
        rows: Range<usize>,
        slot: usize,
        base: usize,
        position: Const,
    ) -> Result<()> {
        let g = self.0;
        let (width, kernel) = (cache.width, cache.kernel);
        let off = rows.start * width * 2;
        let (dy, heads) = match dyn_weight {
            Some((d, h)) => (
                g.read(d.bf()?)
                    .wrapping_byte_add(rows.start * h * kernel * 2),
                h,
            ),
            None => (std::ptr::null(), 0),
        };
        status(
            unsafe {
                ampweave_inkling_conv(
                    g.raw(),
                    g.read(x.bf()?).wrapping_byte_add(off),
                    weight.view(g),
                    dy,
                    g.write(&mut cache.state)
                        .wrapping_byte_add(slot * cache.words() * 2),
                    g.write(output).wrapping_byte_add(off),
                    rows.len().try_into()?,
                    width.try_into()?,
                    kernel.try_into()?,
                    base.try_into()?,
                    heads.try_into()?,
                    position,
                )
            },
            "Inkling convolution",
        )
    }

    pub fn convolve(
        &self,
        x: &Tensor,
        w: &Tensor,
        weights: Option<(&Tensor, usize)>,
        c: &mut Conv,
        items: impl Iterator<Item = (Range<usize>, usize, usize)>,
        position: Option<&CudaSlice<i32>>,
    ) -> Result<Tensor> {
        let mut y = self.0.zeros::<u16>(x.len())?;
        for (rows, slot, start) in items {
            let pointer = if let Some(pos) = position {
                ensure!(
                    rows.len() == 1 && rows.end <= pos.len(),
                    "invalid replay convolution rows"
                );
                self.0
                    .read(pos)
                    .wrapping_byte_add(rows.start * std::mem::size_of::<i32>())
            } else {
                std::ptr::null()
            };
            self.conv(x, w, weights, c, &mut y, rows, slot, start, pointer)?;
        }
        Ok(y.into())
    }

    pub fn route(
        &self,
        logit: &Tensor,
        bias: &Tensor,
        e: Experts,
        scale: f32,
    ) -> Result<(CudaSlice<i32>, Float)> {
        let g = self.0;
        let n = logit.len() / e.count;
        ensure!(
            bias.len() == e.count && logit.len() == n * e.count,
            "invalid Inkling route logits"
        );
        let mut ids = unsafe { g.overwritten::<i32>(n * e.top_k)? };
        let mut w = unsafe { g.overwritten::<f32>(n * e.top_k)? };
        status(
            unsafe {
                ampweave_inkling_route(
                    g.raw(),
                    g.read(logit.float()?),
                    g.read(bias.float()?),
                    g.write(&mut ids),
                    g.write(&mut w),
                    n.try_into()?,
                    e.count.try_into()?,
                    e.top_k.try_into()?,
                    scale,
                )
            },
            "Inkling routing",
        )?;
        Ok((ids, w))
    }
}

pub(super) fn join_planes(
    g: &Gpu,
    a: &Bf,
    b: &Bf,
    out: &mut Bf,
    rows: usize,
    width: usize,
) -> Result<()> {
    let count = rows.checked_mul(width).context("joined plane overflow")?;
    ensure!(
        count != 0
            && a.len() >= count
            && b.len() >= count
            && out.len() / 2 >= count
            && count <= i32::MAX as usize / 2,
        "invalid joined plane spans"
    );
    status(
        unsafe {
            ampweave_inkling_join(
                g.raw(),
                g.read(a),
                g.read(b),
                g.write(out),
                rows.try_into()?,
                width.try_into()?,
            )
        },
        "join two row-major planes",
    )
}

pub struct Conv {
    width: usize,
    kernel: usize,
    state: Bf,
}

impl Conv {
    pub fn new(gpu: &Gpu, width: usize, kernel: usize, slots: usize) -> Result<Self> {
        Ok(Self {
            width,
            kernel,
            state: gpu.zeros((width * (kernel - 1) * slots).max(1))?,
        })
    }

    fn words(&self) -> usize {
        self.width * (self.kernel - 1)
    }

    pub fn copy_slot(&mut self, gpu: &Gpu, from: usize, to: usize) -> Result<()> {
        let len = self.words();
        if len == 0 || from == to {
            return Ok(());
        }
        let (a, b) = (from * len, to * len);
        let (mut l, mut r) = self.state.split_at_mut(a.max(b));
        if from < to {
            gpu.stream
                .memcpy_dtod(&l.slice(a..a + len), &mut r.slice_mut(..len))?;
        } else {
            gpu.stream
                .memcpy_dtod(&r.slice(..len), &mut l.slice_mut(b..b + len))?;
        }
        Ok(())
    }
}
