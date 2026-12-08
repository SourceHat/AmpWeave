//! Apply split-half rotary embedding from a compact table of coordinate axes.
use super::{Const, Gpu, Ptr, status};
use ampweave_core::ltx::{AvRope, SplitLayout, SplitRope};
use anyhow::{Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtrMut};

unsafe extern "C" {
    fn ampweave_split_rope_axes(
        stream: Ptr,
        values: Ptr,
        table: Const,
        layout: SplitLayout,
        first: u32,
        rows: u32,
    ) -> i32;
}

pub struct DeviceSplitRope {
    layout: SplitLayout,
    table: CudaSlice<u32>,
}

impl DeviceSplitRope {
    pub fn upload(g: &Gpu, rope: &SplitRope) -> Result<Self> {
        Ok(Self {
            layout: rope.layout(),
            table: g.upload(rope.pairs())?,
        })
    }

    /// Rotate a span of contiguous token rows in place.
    pub fn apply(&self, g: &Gpu, first: u32, values: &mut impl DevicePtrMut<u16>) -> Result<()> {
        let width = self.layout.half_width as usize * 2;
        ensure!(
            width > 0 && !values.is_empty() && values.len().is_multiple_of(width),
            "invalid split rotary rows"
        );
        let rows = (values.len() / width).try_into()?;
        ensure!(
            first <= self.layout.rows && rows <= self.layout.rows - first,
            "split rotary span exceeds its grid"
        );
        status(
            unsafe {
                ampweave_split_rope_axes(
                    g.raw(),
                    g.write(values),
                    g.read(&self.table),
                    self.layout,
                    first,
                    rows,
                )
            },
            "split rotary embedding",
        )
    }
}

pub struct DeviceAvRope {
    pub video: DeviceSplitRope,
    pub audio: DeviceSplitRope,
    pub video_cross: DeviceSplitRope,
    audio_cross: Option<DeviceSplitRope>,
}

impl DeviceAvRope {
    pub fn upload(g: &Gpu, source: &AvRope) -> Result<Self> {
        Ok(Self {
            video: DeviceSplitRope::upload(g, &source.video)?,
            audio: DeviceSplitRope::upload(g, &source.audio)?,
            video_cross: DeviceSplitRope::upload(g, &source.video_cross)?,
            audio_cross: if std::ptr::eq(&source.audio, source.audio_cross()) {
                None
            } else {
                Some(DeviceSplitRope::upload(g, source.audio_cross())?)
            },
        })
    }

    pub fn audio_cross(&self) -> &DeviceSplitRope {
        self.audio_cross.as_ref().unwrap_or(&self.audio)
    }
}
