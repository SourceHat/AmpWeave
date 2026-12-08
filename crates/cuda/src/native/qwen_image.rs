//! BF16 denoising attention over compact text and image blocks.
use super::{Const, Gpu, Ptr, ampweave_gemm, reference_flash, spans, status};
use ampweave_core::qwen_image::{AttentionLayout, AttentionSpan};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;

mod block;
mod denoiser;
mod pipeline;
mod vae;
pub use block::DenoiserBlock;
pub use denoiser::{Denoiser, DenoiserInput, DenoiserPrefix, euler_step};
pub use pipeline::{
    GeneratedImage, ImageRequest, Noise, Pipeline, ReferenceImage, StageSample, seeded_noise,
};
pub use vae::{VaeDecoder, VaeEncoder};

fn project_rows(
    gpu: &Gpu,
    x: &CudaSlice<u16>,
    weight: &CudaSlice<u16>,
    (rows, k, n): (usize, usize, usize),
    split: usize,
) -> Result<CudaSlice<u16>> {
    ensure!(split <= rows, "invalid Qwen Image projection split");
    spans((rows, k, n), x.len(), weight.len(), rows.saturating_mul(n))?;
    let mut out = unsafe { gpu.overwritten(rows * n)? };
    let a = gpu.read(x);
    let w = gpu.read(weight);
    let output = gpu.write(&mut out);
    // Keep a target row's GEMM shape identical before and after prefix reuse.
    for range in [0..split, split..rows]
        .into_iter()
        .filter(|r| !r.is_empty())
    {
        status(
            unsafe {
                ampweave_gemm(
                    gpu.blas,
                    a.wrapping_byte_add(range.start * k * 2),
                    w,
                    output.wrapping_byte_add(range.start * n * 2),
                    range.len().try_into()?,
                    k.try_into()?,
                    n.try_into()?,
                    0,
                    1,
                    0,
                )
            },
            "Qwen Image BF16 projection",
        )?;
    }
    Ok(out)
}

unsafe extern "C" {
    fn ampweave_qwen_image_attention(
        stream: Ptr,
        queries: Const,
        keys: Const,
        values: Const,
        output: Ptr,
        rows: i32,
        key_rows: i32,
        heads: i32,
        causal: i32,
    ) -> i32;
}

pub struct DenoiserAttention {
    layout: AttentionLayout,
    heads: usize,
}

#[derive(Clone, Copy)]
pub enum Phase {
    Joint,
    TargetOnly,
}

impl DenoiserAttention {
    pub fn new(layout: AttentionLayout, heads: usize) -> Result<Self> {
        ensure!(
            (1..=64).contains(&heads) && (1..=65536).contains(&layout.rows().len()),
            "unsupported Qwen Image attention shape"
        );
        Ok(Self { layout, heads })
    }

    pub fn layout(&self) -> &AttentionLayout {
        &self.layout
    }

    /// Q, K and V use row, head, feature order. The target-only phase
    /// still receives the full key and value spans, including the cached prefix.
    pub fn forward(
        &self,
        gpu: &Gpu,
        queries: &CudaSlice<u16>,
        keys: &CudaSlice<u16>,
        values: &CudaSlice<u16>,
        output: &mut CudaSlice<u16>,
        phase: Phase,
    ) -> Result<()> {
        let width = self.heads * 128;
        let joint = self.layout.rows().len();
        let target = self.layout.target();
        let (rows, offset) = match phase {
            Phase::Joint => (joint, 0),
            Phase::TargetOnly => (target.len(), target.start),
        };
        ensure!(
            queries.len() == rows * width
                && output.len() == rows * width
                && keys.len() == joint * width
                && values.len() == joint * width,
            "invalid Qwen Image attention buffers"
        );
        let mut flash = reference_flash::workspace(gpu, rows, self.heads)?;
        let mut launch = |span: &AttentionSpan, out: Ptr| {
            let bytes = (span.rows.start - offset) * width * size_of::<u16>();
            let q = gpu.read(queries).wrapping_byte_add(bytes);
            let k = gpu.read(keys);
            let v = gpu.read(values);
            let out = out.wrapping_byte_add(bytes);
            if span.causal
                && reference_flash::masked(
                    gpu,
                    (q, k, v, out),
                    (span.rows.len(), span.rows.end, self.heads),
                )?
            {
                return Ok(());
            }
            if !span.causal
                && let Some(lse) = &mut flash
            {
                return reference_flash::forward(
                    gpu,
                    (q, k, v, out),
                    (
                        (span.rows.len(), span.rows.end),
                        (self.heads, self.heads),
                        (128, 128),
                    ),
                    false,
                    lse,
                );
            }
            status(
                unsafe {
                    ampweave_qwen_image_attention(
                        gpu.raw(),
                        q,
                        k,
                        v,
                        out,
                        span.rows.len().try_into()?,
                        span.rows.end.try_into()?,
                        self.heads.try_into()?,
                        span.causal.into(),
                    )
                },
                "Qwen Image block attention",
            )
        };
        let output = gpu.write(output);
        match phase {
            Phase::Joint => {
                for span in self.layout.spans() {
                    launch(span, output)?;
                }
                Ok(())
            }
            Phase::TargetOnly => launch(
                &AttentionSpan {
                    rows: target,
                    causal: false,
                },
                output,
            ),
        }
    }
}
