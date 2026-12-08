//! The DSpark context uses the mean of the completed target residual streams.
use super::{Gpu, ResidualBatch};
use crate::native::{Const, Ptr, status};
use ampweave_core::deepseek::ResidualLayout;
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;

unsafe extern "C" {
    fn ampweave_deepseek_aux_mean(
        stream: Ptr,
        source: Const,
        selected: Const,
        target: Ptr,
        rows: i32,
        width: i32,
        streams: i32,
        stride: i32,
    ) -> i32;
}

pub struct DraftFeatures {
    layout: ResidualLayout,
    source_rows: usize,
    layers: Vec<usize>,
    rows: CudaSlice<u32>,
    features: CudaSlice<u16>,
    next: usize,
}

impl DraftFeatures {
    pub fn new(
        g: &Gpu,
        layout: ResidualLayout,
        layers: &[usize],
        rows: &[u32],
        source_rows: usize,
    ) -> Result<Self> {
        ensure!(
            (1..=8).contains(&layers.len())
                && layers.last().is_some_and(|&last| last < layout.layers())
                && layers.windows(2).all(|w| w[0] < w[1])
                && rows
                    .last()
                    .is_some_and(|&last| (last as usize) < source_rows)
                && source_rows <= 4096
                && rows.windows(2).all(|w| w[0] < w[1]),
            "invalid DeepSeek draft feature selection"
        );
        Ok(Self {
            layout,
            source_rows,
            layers: layers.to_vec(),
            rows: g.upload(rows)?,
            features: unsafe { g.overwritten(rows.len() * layers.len() * layout.hidden())? },
            next: 0,
        })
    }

    pub fn observe(&mut self, g: &Gpu, layer: usize, batch: &ResidualBatch) -> Result<()> {
        let Some(&next) = self.layers.get(self.next) else {
            return Ok(());
        };
        if layer < next {
            return Ok(());
        }
        ensure!(
            layer == next && batch.layout() == self.layout && batch.rows() == self.source_rows,
            "DeepSeek draft feature stream missed a layer or changed shape"
        );
        let width = self.layout.hidden();
        status(
            unsafe {
                ampweave_deepseek_aux_mean(
                    g.raw(),
                    g.read(batch.parts().0),
                    g.read(&self.rows),
                    g.write(&mut self.features)
                        .wrapping_byte_add(self.next * width * size_of::<u16>()),
                    self.rows.len().try_into()?,
                    width.try_into()?,
                    self.layout.streams().try_into()?,
                    (width * self.layers.len()).try_into()?,
                )
            },
            "DeepSeek DSpark feature capture",
        )?;
        self.next += 1;
        Ok(())
    }

    pub fn finish(self) -> Result<CudaSlice<u16>> {
        ensure!(
            self.next == self.layers.len(),
            "incomplete DeepSeek DSpark features"
        );
        Ok(self.features)
    }
}
