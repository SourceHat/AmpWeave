//! Relay the DeepSeek residual and its optional mixer plane.
use super::{Gpu, ResidualBatch};
#[cfg(test)]
use crate::native::host_relay::CHUNK;
use crate::native::host_relay::HostRelay as Relay;
use anyhow::{Result, ensure};
#[cfg(test)]
use cudarc::driver::DriverError;
use cudarc::driver::{CudaSlice, DeviceRepr};

pub(super) type HostRelays = std::collections::BTreeMap<(usize, usize), HostRelay>;

pub(super) struct HostRelay(Relay);

impl HostRelay {
    pub(super) fn available(source: &Gpu, dest: &Gpu) -> Result<Option<Self>> {
        Ok(Relay::available(&source.stream, &dest.stream)?.map(Self))
    }

    pub(super) fn transfer(&mut self, g: &Gpu, batch: &ResidualBatch) -> Result<ResidualBatch> {
        let (streams, previous) = batch.parts();
        let (layout, rows) = (batch.layout(), batch.rows());
        g.ctx.bind_to_thread()?;
        let mut hidden = unsafe { g.overwritten::<u16>(rows * layout.stream_width())? };
        let mut mix = previous
            .map(|_| unsafe { g.overwritten::<f32>(rows * layout.streams()) })
            .transpose()?;
        self.0.copy_rows(
            (streams, &mut hidden, layout.stream_width()),
            previous
                .zip(mix.as_mut())
                .map(|(a, b)| (a, b, layout.streams())),
            rows,
        )?;
        ResidualBatch::new(layout, rows, hidden, mix)
    }

    pub(super) fn copy_slice<T: DeviceRepr>(
        &mut self,
        g: &Gpu,
        source: &CudaSlice<T>,
    ) -> Result<CudaSlice<T>> {
        ensure!(!source.is_empty(), "invalid DeepSeek payload relay size");
        g.ctx.bind_to_thread()?;
        let mut dest = unsafe { g.overwritten(source.len())? };
        self.0.copy_prefix(source, &mut dest, source.len())?;
        Ok(dest)
    }
}

#[cfg(test)]
mod tests;
