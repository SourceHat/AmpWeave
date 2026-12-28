//! Queue activation copies through portable pinned memory.
use anyhow::{Result, ensure};
use cudarc::driver::{
    CudaEvent, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr, DriverError,
    PinnedHostSlice, sys,
};
use std::sync::Arc;

pub(super) const CHUNK: usize = 2 << 20;

struct Slot {
    _storage: PinnedHostSlice<u8>,
    ptr: *mut u8,
    downloaded: CudaEvent,
    consumed: CudaEvent,
    busy: bool,
}

#[derive(Clone, Copy)]
struct Plane {
    from: sys::CUdeviceptr,
    to: sys::CUdeviceptr,
    row_bytes: usize,
}

impl Plane {
    fn new<T: DeviceRepr>(
        source: &CudaSlice<T>,
        dest: &mut CudaSlice<T>,
        row_words: usize,
        from: &CudaStream,
        to: &CudaStream,
    ) -> Self {
        // Both arrays use their owner streams. The slot events order the
        // raw copies independently of cudarc's disabled event tracking.
        Self {
            from: source.device_ptr(from).0,
            to: dest.device_ptr_mut(to).0,
            row_bytes: row_words * size_of::<T>(),
        }
    }
}

pub(super) struct HostRelay {
    source: Arc<CudaStream>,
    dest: Arc<CudaStream>,
    slots: [Slot; 2],
    next: usize,
    failed: bool,
}

impl HostRelay {
    pub(super) fn available(
        source: &Arc<CudaStream>,
        dest: &Arc<CudaStream>,
    ) -> Result<Option<Self>> {
        let make = || -> Result<Self> {
            let slot = || -> Result<_> {
                let mut storage = unsafe {
                    source
                        .context()
                        .alloc_pinned_with_flags::<u8>(CHUNK, sys::CU_MEMHOSTALLOC_PORTABLE)?
                };
                let ptr = storage.as_mut_ptr()?;
                Ok(Slot {
                    _storage: storage,
                    ptr,
                    downloaded: source.context().new_event(None)?,
                    consumed: dest.context().new_event(None)?,
                    busy: false,
                })
            };
            Ok(Self {
                source: source.clone(),
                dest: dest.clone(),
                slots: [slot()?, slot()?],
                next: 0,
                failed: false,
            })
        };
        match make() {
            Ok(relay) => Ok(Some(relay)),
            Err(err)
                if err.downcast_ref::<DriverError>().is_some_and(|e| {
                    matches!(
                        e.0,
                        sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY
                            | sys::CUresult::CUDA_ERROR_NOT_SUPPORTED
                            | sys::CUresult::CUDA_ERROR_NOT_PERMITTED
                    )
                }) =>
            {
                Ok(None)
            }
            Err(err) => Err(err),
        }
    }

    pub(super) fn copy_prefix<T: DeviceRepr>(
        &mut self,
        source: &CudaSlice<T>,
        dest: &mut CudaSlice<T>,
        words: usize,
    ) -> Result<()> {
        self.copy_rows::<T, u8>((source, dest, 1), None, words)
    }

    pub(super) fn copy_activation<T: DeviceRepr>(
        &mut self,
        source: &CudaSlice<T>,
        dest: &mut CudaSlice<T>,
        words: usize,
    ) -> Result<()> {
        ensure!(!self.failed, "host relay is unavailable");
        let plane = self.plane(source, dest, 1, words)?;
        self.transfer_planes(&[plane], words, true)
    }

    pub(super) fn copy_rows<T: DeviceRepr, U: DeviceRepr>(
        &mut self,
        (source, dest, width): (&CudaSlice<T>, &mut CudaSlice<T>, usize),
        second: Option<(&CudaSlice<U>, &mut CudaSlice<U>, usize)>,
        rows: usize,
    ) -> Result<()> {
        ensure!(!self.failed, "host relay is unavailable");
        let main = self.plane(source, dest, width, rows)?;
        if let Some((source, dest, width)) = second {
            let extra = self.plane(source, dest, width, rows)?;
            self.transfer_planes(&[main, extra], rows, false)
        } else {
            self.transfer_planes(&[main], rows, false)
        }
    }

    fn plane<T: DeviceRepr>(
        &self,
        source: &CudaSlice<T>,
        dest: &mut CudaSlice<T>,
        width: usize,
        rows: usize,
    ) -> Result<Plane> {
        ensure!(
            width
                .checked_mul(rows)
                .is_some_and(|n| n <= source.len().min(dest.len()))
                && width <= CHUNK / size_of::<T>().max(1)
                && Arc::ptr_eq(source.stream(), &self.source)
                && Arc::ptr_eq(dest.stream(), &self.dest),
            "invalid host relay plane",
        );
        Ok(Plane::new(source, dest, width, &self.source, &self.dest))
    }

    fn transfer_planes(&mut self, planes: &[Plane], rows: usize, split: bool) -> Result<()> {
        let stride = planes.iter().map(|p| p.row_bytes).sum::<usize>();
        ensure!((1..=CHUNK).contains(&stride), "invalid host relay row size");
        let mut max_rows = CHUNK / stride;
        if split {
            // Start the upload sooner without creating tiny DMA commands.
            let min_rows = ((128 << 10) / stride).max(1);
            let chunks = (rows / min_rows).clamp(1, 8);
            max_rows = max_rows.min(rows.div_ceil(chunks).max(1));
        }
        // Reads run on each input's allocation stream, so dropping the old
        // batch right after transfer queues its frees after the downloads.
        for start in (0..rows).step_by(max_rows) {
            let count = (rows - start).min(max_rows);
            let slot = &mut self.slots[self.next];
            let result = Self::queue(&self.source, &self.dest, slot, planes, start, count);
            if result.is_err() {
                // A partially submitted pair must drain before either the
                // typed destinations or the host slots can be released.
                self.failed = true;
                self.drain();
                let _ = self.dest.context().bind_to_thread();
                result?;
            }
            self.next ^= 1;
        }
        Ok(())
    }

    fn queue(
        source: &CudaStream,
        dest: &CudaStream,
        slot: &mut Slot,
        planes: &[Plane],
        row: usize,
        count: usize,
    ) -> Result<()> {
        if slot.busy {
            source.wait(&slot.consumed)?;
        } else {
            source.context().bind_to_thread()?;
        }
        let mut offset = 0;
        // The combined row count is bounded by CHUNK; each offset addresses
        // the portable pinned allocation owned by this slot.
        for p in planes {
            let bytes = count * p.row_bytes;
            unsafe {
                sys::cuMemcpyDtoHAsync_v2(
                    slot.ptr.add(offset).cast(),
                    p.from + (row * p.row_bytes) as u64,
                    bytes,
                    source.cu_stream(),
                )
                .result()?;
            }
            offset += bytes;
        }
        slot.downloaded.record(source)?;
        dest.wait(&slot.downloaded)?;
        offset = 0;
        for p in planes {
            let bytes = count * p.row_bytes;
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    p.to + (row * p.row_bytes) as u64,
                    slot.ptr.add(offset).cast(),
                    bytes,
                    dest.cu_stream(),
                )
                .result()?;
            }
            offset += bytes;
        }
        slot.consumed.record(dest)?;
        slot.busy = true;
        Ok(())
    }

    fn drain(&self) {
        let _ = self.source.synchronize();
        let _ = self.dest.synchronize();
    }
}

impl Drop for HostRelay {
    fn drop(&mut self) {
        if self.failed
            || self
                .slots
                .iter()
                .any(|s| s.busy && s.consumed.synchronize().is_err())
        {
            self.drain();
        }
    }
}
