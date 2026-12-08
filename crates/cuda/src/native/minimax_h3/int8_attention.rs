//! Whole-sequence INT8 attention for the saved H3 Image checkpoint.
use crate::native::Gpu;
use anyhow::Result;
use cudarc::driver::CudaSlice;

#[cfg(ampweave_comfy_int8)]
use {
    crate::native::{Const, Ptr, status},
    ampweave_core::minimax_h3::DenoiserPack as P,
};

#[cfg(ampweave_comfy_int8)]
unsafe extern "C" {
    fn ampweave_h3_int8_attention(
        stream: Ptr,
        query_and_output: Ptr,
        key: Const,
        value: Const,
        qi: Ptr,
        ki: Ptr,
        vi: Ptr,
        qs: Ptr,
        ks: Ptr,
        vs: Ptr,
        anchors: Ptr,
        rows: i32,
        heads: i32,
    ) -> i32;
}

pub(super) fn require() -> Result<()> {
    anyhow::ensure!(
        cfg!(ampweave_comfy_int8),
        "rebuild AmpWeave with prepare-native --comfy-int8 for MiniMax H3 Image attention"
    );
    Ok(())
}

pub(super) struct Workspace {
    #[cfg(ampweave_comfy_int8)]
    codes: [CudaSlice<i8>; 3],
    #[cfg(ampweave_comfy_int8)]
    scale: [CudaSlice<f32>; 3],
    #[cfg(ampweave_comfy_int8)]
    anchors: CudaSlice<i32>,
}

impl Workspace {
    pub(super) fn new(g: &Gpu, rows: usize) -> Result<Self> {
        #[cfg(ampweave_comfy_int8)]
        {
            let cta = if rows > 1024 { 128 } else { 64 };
            let tokens = rows * P::HEADS * P::HEAD_WIDTH;
            Ok(unsafe {
                Self {
                    codes: [
                        g.overwritten(tokens)?,
                        g.overwritten(tokens)?,
                        g.overwritten(rows.next_multiple_of(cta) * P::HEADS * P::HEAD_WIDTH)?,
                    ],
                    scale: [
                        g.overwritten(rows.div_ceil(128) * 32 * P::HEADS)?,
                        g.overwritten(rows.div_ceil(cta) * 4 * P::HEADS)?,
                        g.overwritten(P::HEADS * P::HEAD_WIDTH)?,
                    ],
                    anchors: g.overwritten(P::HEADS)?,
                }
            })
        }
        #[cfg(not(ampweave_comfy_int8))]
        {
            let _ = (g, rows);
            require()?;
            unreachable!()
        }
    }

    pub(super) fn forward(
        &mut self,
        g: &Gpu,
        query_and_output: &mut CudaSlice<u16>,
        key: &CudaSlice<u16>,
        value: &CudaSlice<u16>,
        rows: usize,
    ) -> Result<()> {
        #[cfg(ampweave_comfy_int8)]
        {
            let [qi, ki, vi] = self.codes.each_mut().map(|a| g.write(a));
            let [qs, ks, vs] = self.scale.each_mut().map(|a| g.write(a));
            status(
                unsafe {
                    ampweave_h3_int8_attention(
                        g.raw(),
                        g.write(query_and_output),
                        g.read(key),
                        g.read(value),
                        qi,
                        ki,
                        vi,
                        qs,
                        ks,
                        vs,
                        g.write(&mut self.anchors),
                        rows.try_into()?,
                        P::HEADS as i32,
                    )
                },
                "MiniMax H3 INT8 attention",
            )
        }
        #[cfg(not(ampweave_comfy_int8))]
        {
            let _ = (g, query_and_output, key, value, rows);
            require()
        }
    }
}
