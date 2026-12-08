//! Forward attention for the pinned image and conditioner arithmetic.
use super::{Const, Gpu, Ptr};
use anyhow::Result;
use cudarc::driver::CudaSlice;

#[cfg(any(ampweave_reference_flash, test))]
fn scale(width: usize) -> f32 {
    // The reference rounds once after taking the reciprocal in double precision.
    (1. / (width as f64).sqrt()) as f32
}

#[test]
fn reference_scale_rounds_once_for_vision_and_vae() {
    assert_eq!(scale(72).to_bits(), 0x3df15bef);
    assert_eq!(scale(384).to_bits(), 0x3d5105ec);
}

pub(super) fn workspace(g: &Gpu, rows: usize, heads: usize) -> Result<Option<CudaSlice<f32>>> {
    if g.reference_image_attention {
        Ok(Some(unsafe { g.overwritten(rows * heads)? }))
    } else {
        Ok(None)
    }
}

#[cfg(ampweave_reference_flash)]
unsafe extern "C" {
    fn ampweave_reference_flash(
        stream: Ptr,
        q: Const,
        k: Const,
        v: Const,
        out: Ptr,
        lse: Ptr,
        rows: i32,
        keys: i32,
        heads: i32,
        kv_heads: i32,
        width: i32,
        stride: i32,
        causal: i32,
        scale: f32,
        group: i32,
        splits: i32,
    ) -> i32;
}

#[cfg(ampweave_reference_efficient)]
unsafe extern "C" {
    fn ampweave_reference_causal_bias(
        stream: Ptr,
        bias: Ptr,
        rows: i32,
        keys: i32,
        pitch: i32,
    ) -> i32;
    fn ampweave_reference_efficient(
        stream: Ptr,
        q: Const,
        k: Const,
        v: Const,
        out: Ptr,
        bias: Const,
        accum: Ptr,
        rows: i32,
        keys: i32,
        heads: i32,
        width: i32,
        stride: i32,
        bias_pitch: i32,
        scale: f32,
    ) -> i32;
    fn ampweave_reference_conditioner_f32(
        stream: Ptr,
        q: Const,
        k: Const,
        v: Const,
        out: Ptr,
        bias: Ptr,
        rows: i32,
        heads: i32,
        kv_heads: i32,
        bias_pitch: i32,
        scale: f32,
    ) -> i32;
}

pub(super) fn conditioner_f32_bias(g: &Gpu, rows: usize) -> Result<Option<CudaSlice<f32>>> {
    #[cfg(ampweave_reference_efficient)]
    {
        let words = rows * rows.next_multiple_of(8);
        if g.reference_image_attention && words <= 8 * 1024 * 1024 {
            return Ok(Some(unsafe { g.overwritten(words)? }));
        }
    }
    let _ = (g, rows);
    Ok(None)
}

pub(super) fn conditioner_f32(
    g: &Gpu,
    (q, k, v, out): (Const, Const, Const, Ptr),
    (rows, heads, kv_heads): (usize, usize, usize),
    bias: &mut CudaSlice<f32>,
) -> Result<()> {
    #[cfg(ampweave_reference_efficient)]
    {
        super::status(
            unsafe {
                ampweave_reference_conditioner_f32(
                    g.raw(),
                    q,
                    k,
                    v,
                    out,
                    g.write(bias),
                    rows.try_into()?,
                    heads.try_into()?,
                    kv_heads.try_into()?,
                    rows.next_multiple_of(8).try_into()?,
                    scale(128),
                )
            },
            "reference FP32 conditioner attention",
        )
    }
    #[cfg(not(ampweave_reference_efficient))]
    {
        let _ = (g, q, k, v, out, rows, heads, kv_heads, bias);
        anyhow::bail!("reference efficient attention was not built")
    }
}

/// The original eager denoiser feeds its text triangle as an additive bias.
pub(super) fn masked(
    g: &Gpu,
    (q, k, v, out): (Const, Const, Const, Ptr),
    (rows, keys, heads): (usize, usize, usize),
) -> Result<bool> {
    #[cfg(ampweave_reference_efficient)]
    {
        let pitch = keys.next_multiple_of(8);
        let words = rows * pitch;
        if !g.reference_image_attention || words > 8 * 1024 * 1024 {
            return Ok(false);
        }
        let mut bias = unsafe { g.overwritten::<u16>(words)? };
        super::status(
            unsafe {
                ampweave_reference_causal_bias(
                    g.raw(),
                    g.write(&mut bias),
                    rows.try_into()?,
                    keys.try_into()?,
                    pitch.try_into()?,
                )
            },
            "reference image attention bias",
        )?;
        super::status(
            unsafe {
                ampweave_reference_efficient(
                    g.raw(),
                    q,
                    k,
                    v,
                    out,
                    g.read(&bias),
                    std::ptr::null_mut(),
                    rows.try_into()?,
                    keys.try_into()?,
                    heads.try_into()?,
                    128,
                    (heads * 128).try_into()?,
                    pitch.try_into()?,
                    scale(128),
                )
            },
            "reference masked image attention",
        )?;
        Ok(true)
    }
    #[cfg(not(ampweave_reference_efficient))]
    {
        let _ = (g, q, k, v, out, rows, keys, heads);
        Ok(false)
    }
}

pub(super) fn vae(
    g: &Gpu,
    qkv: &CudaSlice<u16>,
    out: &mut CudaSlice<u16>,
    rows: usize,
    width: usize,
) -> Result<bool> {
    #[cfg(ampweave_reference_efficient)]
    {
        if !g.reference_image_attention || width != 384 || rows > 65536 {
            return Ok(false);
        }
        anyhow::ensure!(
            rows > 0 && qkv.len() == rows * 3 * width && out.len() == rows * width,
            "invalid reference VAE attention buffers"
        );
        let mut accumulator = unsafe { g.overwritten::<f32>(rows * width)? };
        let q = g.read(qkv);
        let delta = width * size_of::<u16>();
        super::status(
            unsafe {
                ampweave_reference_efficient(
                    g.raw(),
                    q,
                    q.wrapping_byte_add(delta),
                    q.wrapping_byte_add(2 * delta),
                    g.write(out),
                    std::ptr::null(),
                    g.write(&mut accumulator),
                    rows.try_into()?,
                    rows.try_into()?,
                    1,
                    width.try_into()?,
                    (3 * width).try_into()?,
                    0,
                    scale(width),
                )
            },
            "reference VAE attention",
        )?;
        Ok(true)
    }
    #[cfg(not(ampweave_reference_efficient))]
    {
        let _ = (g, qkv, out, rows, width);
        Ok(false)
    }
}

pub(super) fn forward(
    g: &Gpu,
    (q, k, v, out): (Const, Const, Const, Ptr),
    ((rows, keys), (heads, kv_heads), (width, stride)): (
        (usize, usize),
        (usize, usize),
        (usize, usize),
    ),
    causal: bool,
    lse: &mut CudaSlice<f32>,
) -> Result<()> {
    launch(
        g,
        (q, k, v, out),
        ((rows, keys), (heads, kv_heads), (width, stride)),
        causal,
        (heads, 1),
        lse,
    )
}

#[allow(clippy::type_complexity)]
fn launch(
    g: &Gpu,
    (q, k, v, out): (Const, Const, Const, Ptr),
    ((rows, keys), (heads, kv_heads), (width, stride)): (
        (usize, usize),
        (usize, usize),
        (usize, usize),
    ),
    causal: bool,
    (group, splits): (usize, usize),
    lse: &mut CudaSlice<f32>,
) -> Result<()> {
    #[cfg(ampweave_reference_flash)]
    {
        anyhow::ensure!(
            lse.len() >= scratch_words(rows, group, splits),
            "short reference attention workspace"
        );
        super::status(
            unsafe {
                ampweave_reference_flash(
                    g.raw(),
                    q,
                    k,
                    v,
                    out,
                    g.write(lse),
                    rows.try_into()?,
                    keys.try_into()?,
                    heads.try_into()?,
                    kv_heads.try_into()?,
                    width.try_into()?,
                    stride.try_into()?,
                    causal.into(),
                    scale(width),
                    group.try_into()?,
                    splits.try_into()?,
                )
            },
            "reference FlashAttention",
        )
    }
    #[cfg(not(ampweave_reference_flash))]
    {
        let _ = (
            g, q, k, v, out, rows, keys, heads, kv_heads, width, stride, causal, group, splits, lse,
        );
        anyhow::bail!("reference image attention was not built")
    }
}

fn scratch_words(rows: usize, group: usize, splits: usize) -> usize {
    let entries = rows * group;
    if splits > 1 {
        // The split epilogue writes four FP32 components at once.
        entries.next_multiple_of(4)
            + (entries * splits).next_multiple_of(4)
            + entries * splits * 128
    } else {
        entries
    }
}

/// Select the split count for the original full query length before row tiling.
/// The pinned PyTorch FlashAttention runner accepts 85% of the best occupancy.
fn splits_for_bidirectional_128(rows: usize, group: usize, sm_count: usize) -> usize {
    let blocks = rows.div_ceil(64) * group;
    let processors = sm_count * 2;
    if blocks as f32 >= 0.8 * processors as f32 {
        return 1;
    }
    let keys = rows.div_ceil(128);
    let options = (1..=keys.min(processors).min(128))
        .filter(|&s| s == 1 || keys.div_ceil(s) != keys.div_ceil(s - 1))
        .map(|s| {
            let waves = (blocks * s) as f32 / processors as f32;
            (s, waves / waves.ceil())
        });
    let best = options.clone().map(|(_, e)| e).fold(0f32, f32::max);
    options
        .filter(|&(_, e)| e >= 0.85 * best)
        .map(|(s, _)| s)
        .next()
        .unwrap_or(1)
}

pub(super) struct Grouped {
    heads: usize,
    group: usize,
    splits: usize,
    scratch: CudaSlice<f32>,
}

impl Grouped {
    pub(super) fn new(
        g: &Gpu,
        rows: usize,
        chunk: usize,
        heads: usize,
        group: usize,
    ) -> Result<Self> {
        anyhow::ensure!(
            group > 0 && heads.is_multiple_of(group) && g.sm_count > 0,
            "invalid grouped FlashAttention geometry"
        );
        let splits = splits_for_bidirectional_128(rows, group, g.sm_count);
        Ok(Self {
            heads,
            group,
            splits,
            scratch: unsafe { g.overwritten(scratch_words(chunk, group, splits))? },
        })
    }

    pub(super) fn forward(
        &mut self,
        g: &Gpu,
        buffers: (Const, Const, Const, Ptr),
        rows: usize,
        keys: usize,
    ) -> Result<()> {
        launch(
            g,
            buffers,
            ((rows, keys), (self.heads, self.heads), (128, 128)),
            false,
            (self.group, self.splits),
            &mut self.scratch,
        )
    }
}

#[test]
fn grouped_flash_split_matches_pika_shapes() {
    assert_eq!(splits_for_bidirectional_128(87, 7, 74), 1);
    assert_eq!(splits_for_bidirectional_128(273, 7, 74), 3);
    assert_eq!(splits_for_bidirectional_128(4096, 7, 74), 1);
}
