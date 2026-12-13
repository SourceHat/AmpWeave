//! Transfer just the FP8 cache rows produced by the current batch.
use super::{Gpu, host_relay::HostRelay};
use crate::native::glm5::peer;
use ampweave_core::{
    deepseek::{Fp8IndexPages, Fp8MlaPages},
    transport::Link,
};
use anyhow::{Result, ensure};
use cudarc::driver::{CudaSlice, DeviceRepr};
use std::ops::Range;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Geometry {
    rows: usize,
    slots: usize,
    page: usize,
    value: usize,
    scale: usize,
}

pub(super) struct Rows {
    geometry: Geometry,
    bytes: Option<Payload<u8>>,
}

pub(super) enum Payload<T: DeviceRepr> {
    Host(Vec<T>),
    Device(CudaSlice<T>),
}

pub(super) enum Receive<'a> {
    Device,
    Host(Option<&'a mut HostRelay>),
    Routed(&'a Link, Option<&'a mut HostRelay>),
}

impl<T: DeviceRepr> Payload<T> {
    pub fn capture(g: &Gpu, value: &CudaSlice<T>, direct: bool) -> Result<Self> {
        if direct {
            Ok(Self::Device(copy_device(g, value, value.len())?))
        } else {
            Ok(Self::Host(g.download(value)?))
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Host(x) => x.len(),
            Self::Device(x) => x.len(),
        }
    }

    pub fn import(&self, g: &Gpu, receive: &mut Receive<'_>) -> Result<CudaSlice<T>> {
        match (self, receive) {
            (Self::Device(x), Receive::Routed(link, host)) => {
                let copy = if link.route().is_peer() {
                    copy_device(g, x, x.len())?
                } else if let Some(relay) = host {
                    relay.copy_slice(g, x)?
                } else {
                    g.upload(&x.stream().clone_dtoh(x)?)?
                };
                link.record(x.len() * size_of::<T>());
                Ok(copy)
            }
            (Self::Host(_), Receive::Routed(..)) => {
                anyhow::bail!("routed DeepSeek payload must originate on its producer GPU")
            }
            (Self::Host(x), _) => g.upload(x),
            (Self::Device(x), Receive::Device) => copy_device(g, x, x.len()),
            (Self::Device(x), Receive::Host(Some(relay))) => relay.copy_slice(g, x),
            (Self::Device(x), Receive::Host(None)) => g.upload(&x.stream().clone_dtoh(x)?),
        }
    }
}

pub(super) fn copy_device<T: DeviceRepr>(
    g: &Gpu,
    x: &CudaSlice<T>,
    n: usize,
) -> Result<CudaSlice<T>> {
    ensure!(n > 0 && n <= x.len(), "invalid DeepSeek relay length");
    g.ctx.bind_to_thread()?;
    let mut dst = unsafe { g.overwritten(n)? };
    if g.ctx.cu_ctx() == x.context().cu_ctx() {
        if g.stream.cu_stream() != x.stream().cu_stream() {
            x.stream().synchronize()?;
        }
        g.stream.memcpy_dtod(&x.slice(..n), &mut dst)?;
    } else {
        // The destination's stream-ordered allocation must finish before
        // the copy kernel on the source device can write into it.
        g.synchronize()?;
        peer::copy(g, x, &mut dst, n)?;
    }
    Ok(dst)
}

impl Geometry {
    pub fn latent(pages: Fp8MlaPages) -> Self {
        Self {
            rows: pages.rows_per_page(),
            slots: pages.slots(),
            page: pages.page_bytes(),
            value: Fp8MlaPages::VALUES,
            scale: Fp8MlaPages::SCALES,
        }
    }

    pub fn index(pages: Fp8IndexPages) -> Self {
        Self {
            rows: pages.rows_per_page(),
            slots: pages.slots(),
            page: pages.page_bytes(),
            value: Fp8IndexPages::HEAD,
            scale: size_of::<f32>(),
        }
    }

    fn runs(self, slots: &[usize]) -> Result<Vec<Range<usize>>> {
        ensure!(
            slots.last().is_none_or(|&n| n < self.slots) && slots.windows(2).all(|p| p[0] < p[1]),
            "invalid DeepSeek cache mirror slots"
        );
        let mut runs = Vec::new();
        let mut i = 0;
        while let Some(&first) = slots.get(i) {
            let mut last = first;
            let page = first / self.rows;
            i += 1;
            while slots
                .get(i)
                .is_some_and(|&n| n == last + 1 && n / self.rows == page)
            {
                last += 1;
                i += 1;
            }
            let at = page * self.page;
            let start = first % self.rows;
            let end = last % self.rows + 1;
            let scale = at + self.rows * self.value;
            runs.push(at + start * self.value..at + end * self.value);
            runs.push(scale + start * self.scale..scale + end * self.scale);
        }
        Ok(runs)
    }

    pub fn export(
        self,
        gpu: &Gpu,
        data: &CudaSlice<u8>,
        slots: &[usize],
        direct: bool,
    ) -> Result<Rows> {
        let runs = self.runs(slots)?;
        let count = slots.len() * (self.value + self.scale);
        let bytes = if count == 0 {
            None
        } else {
            let mut packed = unsafe { gpu.overwritten(count)? };
            let mut offset = 0;
            for span in runs {
                let end = offset + span.len();
                gpu.stream
                    .memcpy_dtod(&data.slice(span), &mut packed.slice_mut(offset..end))?;
                offset = end;
            }
            Some(if direct {
                Payload::Device(packed)
            } else {
                Payload::Host(gpu.download(&packed)?)
            })
        };
        Ok(Rows {
            geometry: self,
            bytes,
        })
    }

    pub fn import(
        self,
        gpu: &Gpu,
        data: &mut CudaSlice<u8>,
        slots: &[usize],
        rows: &Rows,
        receive: &mut Receive<'_>,
    ) -> Result<()> {
        ensure!(
            self == rows.geometry
                && rows.bytes.as_ref().map_or(0, Payload::len)
                    == slots.len() * (self.value + self.scale),
            "DeepSeek cache mirror geometry changed"
        );
        let runs = self.runs(slots)?;
        if runs.is_empty() {
            return Ok(());
        }
        let packed = rows
            .bytes
            .as_ref()
            .expect("nonempty DeepSeek mirror payload")
            .import(gpu, receive)?;
        let mut offset = 0;
        for span in runs {
            let end = offset + span.len();
            gpu.stream
                .memcpy_dtod(&packed.slice(offset..end), &mut data.slice_mut(span))?;
            offset = end;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesces_value_and_scale_rows_without_copying_page_padding() -> Result<()> {
        let layout = Fp8MlaPages::new(3, 4)?;
        let expected = |a, b| {
            let (first_value, first_scale) = layout.offsets(a).unwrap();
            let (last_value, last_scale) = layout.offsets(b).unwrap();
            [
                first_value..last_value + Fp8MlaPages::VALUES,
                first_scale..last_scale + Fp8MlaPages::SCALES,
            ]
        };
        let g = Geometry::latent(layout);
        assert_eq!(
            g.runs(&[1, 2, 3, 4, 7, 10, 11])?,
            [
                expected(1, 3),
                expected(4, 4),
                expected(7, 7),
                expected(10, 11),
            ]
            .concat()
        );
        assert!(g.runs(&[2, 2]).is_err());
        assert!(g.runs(&[12]).is_err());
        Ok(())
    }
}
