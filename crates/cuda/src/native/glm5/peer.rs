//! Transfer activations from the source stream directly into the next GPU.
use super::super::{Const, Gpu, Ptr, status};
use ampweave_core::transport::Link;
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaEvent, CudaSlice, CudaStream, DevicePtr, DeviceRepr, sys};
use std::{ptr, sync::Arc};

const PROBE_FLOATS: usize = 16_384;

#[derive(Debug)]
pub(in crate::native) enum Unusable {
    Access,
    Bytes,
    Residual(usize),
}

impl std::fmt::Display for Unusable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Access => f.write_str("CUDA does not support writes to the adjacent GLM5 stage"),
            Self::Bytes => f.write_str("GLM5 peer write returned incorrect data"),
            Self::Residual(n) => write!(f, "GLM5 peer residual mismatch: {n} words"),
        }
    }
}

impl std::error::Error for Unusable {}

pub(in crate::native) fn access_unavailable(error: &anyhow::Error) -> bool {
    matches!(error.downcast_ref::<Unusable>(), Some(Unusable::Access))
}

fn enable(result: sys::CUresult) -> Result<()> {
    match result {
        sys::CUresult::CUDA_SUCCESS | sys::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED => {
            Ok(())
        }
        sys::CUresult::CUDA_ERROR_PEER_ACCESS_UNSUPPORTED
        | sys::CUresult::CUDA_ERROR_NOT_SUPPORTED
        | sys::CUresult::CUDA_ERROR_TOO_MANY_PEERS => Err(Unusable::Access.into()),
        other => Ok(other.result()?),
    }
}

unsafe extern "C" {
    fn ampweave_glm5_peer_copy(
        stream: Ptr,
        peer: Const,
        local: Ptr,
        count: usize,
        blocks: i32,
    ) -> i32;
}

fn pattern() -> Vec<f32> {
    (0..PROBE_FLOATS)
        .map(|i| ((i * 17) ^ (i >> 3)) as f32 + 0.25)
        .collect()
}

pub(in crate::native) fn sample(gpu: &Gpu) -> Result<CudaSlice<f32>> {
    let data = gpu.upload(&pattern())?;
    gpu.synchronize()?;
    Ok(data)
}

pub(in crate::native) fn verify(gpu: &Gpu, source: &CudaSlice<f32>) -> Result<()> {
    let local = source.context();
    let remote = &gpu.ctx;
    let mut available = 0;
    unsafe {
        sys::cuDeviceCanAccessPeer(&mut available, local.cu_device(), remote.cu_device())
            .result()?;
    }
    if available != 1 {
        return Err(Unusable::Access.into());
    }
    local.bind_to_thread()?;
    let enabled = (|| unsafe {
        enable(sys::cuCtxEnablePeerAccess(remote.cu_ctx(), 0))
            .context("enable GLM5 peer access")?;
        // Stream-ordered allocations need pool access in addition to context access.
        if remote.has_async_alloc() {
            let mut pool = ptr::null_mut();
            sys::cuDeviceGetMemPool(&mut pool, remote.cu_device()).result()?;
            let access = sys::CUmemAccessDesc {
                location: sys::CUmemLocation {
                    type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
                    id: local.cu_device(),
                },
                flags: sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            };
            enable(sys::cuMemPoolSetAccess(pool, &access, 1))
                .context("enable GLM5 peer pool access")?;
        }
        Ok(())
    })();
    let restored = gpu.ctx.bind_to_thread().map_err(anyhow::Error::from);
    enabled.and(restored)?;
    let mut dst = gpu.zeros(PROBE_FLOATS)?;
    copy(gpu, source, &mut dst, PROBE_FLOATS)?;
    if gpu.download(&dst)? != pattern() {
        return Err(Unusable::Bytes.into());
    }
    Ok(())
}

fn residual_word(i: usize, edge: u32) -> u32 {
    0x3800_0000 + i as u32 + edge * 131_071
}

pub(in crate::native) fn fill_residual(
    gpu: &Gpu,
    buffer: &mut CudaSlice<f32>,
    edge: u32,
) -> Result<()> {
    let values = (0..buffer.len())
        .map(|i| f32::from_bits(residual_word(i, edge)))
        .collect::<Vec<_>>();
    gpu.stream.memcpy_htod(&values, buffer)?;
    gpu.synchronize()
}

pub(in crate::native) fn verify_residual(
    gpu: &Gpu,
    source: &CudaSlice<f32>,
    destination: &mut CudaSlice<f32>,
    edge: u32,
) -> Result<()> {
    ensure!(
        source.len() == destination.len(),
        "GLM5 peer residual widths differ"
    );
    copy(gpu, source, destination, source.len())?;
    check_residual(gpu, destination, edge)
}

pub(in crate::native) fn check_residual(
    gpu: &Gpu,
    destination: &CudaSlice<f32>,
    edge: u32,
) -> Result<()> {
    let mismatches = gpu
        .download(destination)?
        .iter()
        .enumerate()
        .filter(|(i, value)| value.to_bits() != residual_word(*i, edge))
        .count();
    if mismatches != 0 {
        return Err(Unusable::Residual(mismatches).into());
    }
    Ok(())
}

pub(in crate::native) fn copy<T: DeviceRepr>(
    gpu: &Gpu,
    source: &CudaSlice<T>,
    dest: &mut CudaSlice<T>,
    count: usize,
) -> Result<()> {
    ensure!(
        Arc::ptr_eq(dest.stream(), &gpu.stream),
        "peer copy does not own the destination stream"
    );
    // The source kernel writes into another stream's allocation. Finish
    // destination allocation, initialization and prior reads before writing.
    gpu.synchronize()?;
    let result =
        enqueue_write(gpu, source, dest, count).and_then(|_| Ok(source.stream().synchronize()?));
    let restore = gpu.ctx.bind_to_thread().map_err(anyhow::Error::from);
    result.and(restore)
}

/// Queue a verified peer write between the owners' streams.
pub(in crate::native) struct Handoff {
    destination_ready: CudaEvent,
    source_done: CudaEvent,
}

impl Handoff {
    pub(in crate::native) fn new(source: &Gpu, dest: &Gpu) -> Result<Self> {
        Self::for_streams(&source.stream, dest)
    }

    pub(in crate::native) fn for_streams(source: &CudaStream, dest: &Gpu) -> Result<Self> {
        Ok(Self {
            source_done: source.context().new_event(None)?,
            destination_ready: dest.ctx.new_event(None)?,
        })
    }

    pub(in crate::native) fn copy<T: DeviceRepr>(
        &mut self,
        gpu: &Gpu,
        source: &CudaSlice<T>,
        dest: &mut CudaSlice<T>,
        count: usize,
    ) -> Result<()> {
        ensure!(
            Arc::ptr_eq(dest.stream(), &gpu.stream)
                && self.destination_ready.context() == dest.context()
                && self.source_done.context() == source.context(),
            "peer handoff does not own these streams"
        );
        let stream = source.stream();
        // The source may also be racing the previous reader or the first
        // allocation of the destination, so order both sides of the copy.
        self.destination_ready.record(&gpu.stream)?;
        stream.wait(&self.destination_ready)?;
        let result = (|| {
            enqueue_write(gpu, source, dest, count)?;
            self.source_done.record(stream)?;
            gpu.stream.wait(&self.source_done)?;
            Ok(())
        })();
        if result.is_err() {
            // A launch without a recorded handoff must drain before either
            // buffer can be dropped on a different stream.
            let _ = stream.synchronize();
            let _ = gpu.ctx.bind_to_thread();
        }
        result
    }
}

pub(in crate::native) enum Embeddings {
    Host(Vec<u16>),
    Peer(Arc<CudaSlice<u16>>, usize),
}

impl Embeddings {
    pub(in crate::native) fn len(&self) -> usize {
        match self {
            Self::Host(data) => data.len(),
            Self::Peer(_, words) => *words,
        }
    }
}

#[derive(Default)]
pub(in crate::native) struct DraftLink {
    pub(in crate::native) route: Option<Link>,
    handoff: Option<Handoff>,
}

impl DraftLink {
    pub(in crate::native) fn copy(
        &mut self,
        gpu: &Gpu,
        source: &Embeddings,
        destination: &mut CudaSlice<u16>,
        words: usize,
    ) -> Result<()> {
        ensure!(
            words <= source.len() && words <= destination.len(),
            "invalid draft embedding span"
        );
        match source {
            Embeddings::Host(data) => {
                ensure!(
                    !self
                        .route
                        .as_ref()
                        .is_some_and(|link| link.route().is_peer()),
                    "unexpected host draft payload"
                );
                gpu.stream
                    .memcpy_htod(&data[..words], &mut destination.slice_mut(..words))?;
            }
            Embeddings::Peer(data, _) => {
                ensure!(
                    self.route
                        .as_ref()
                        .is_some_and(|link| link.route().is_peer()),
                    "unexpected peer draft payload"
                );
                handoff(&mut self.handoff, data.stream(), gpu)?.copy(
                    gpu,
                    data,
                    destination,
                    words,
                )?;
            }
        }
        if let Some(link) = &self.route {
            link.record(words * size_of::<u16>());
        }
        Ok(())
    }
}

pub(in crate::native) fn handoff<'a>(
    handoff: &'a mut Option<Handoff>,
    source: &CudaStream,
    destination: &Gpu,
) -> Result<&'a mut Handoff> {
    if handoff.is_none() {
        *handoff = Some(Handoff::for_streams(source, destination)?);
    }
    Ok(handoff.as_mut().unwrap())
}

fn enqueue_write<T: DeviceRepr>(
    gpu: &Gpu,
    source: &CudaSlice<T>,
    dest: &mut CudaSlice<T>,
    count: usize,
) -> Result<()> {
    ensure!(
        source.context().cu_device() != gpu.ctx.cu_device()
            && count > 0
            && count <= source.len().min(dest.len()),
        "invalid GLM5 peer slice"
    );
    let bytes = count
        .checked_mul(core::mem::size_of::<T>())
        .context("peer byte count overflow")?;
    ensure!(bytes.is_multiple_of(4), "unaligned GPU peer transfer");
    let count = bytes / 4;
    let (source_ptr, _source) = source.device_ptr(source.stream());
    let destination = gpu.write(dest);
    source.context().bind_to_thread()?;
    let blocks = count.div_ceil(128).min(gpu.sm_count * 4).try_into()?;
    status(
        unsafe {
            ampweave_glm5_peer_copy(
                source.stream().cu_stream().cast(),
                source_ptr as Const,
                destination,
                count,
                blocks,
            )
        },
        "GLM5 direct peer write",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudarc::driver::ValidAsZeroBits;
    use serde_json::{Value, json};
    use std::{fs::OpenOptions, io::Write};

    fn exercise<T: DeviceRepr + ValidAsZeroBits + Eq>(
        source: &Gpu,
        destination: &Gpu,
        handoff: &mut Handoff,
        columns: usize,
        word: impl Fn(usize) -> T,
    ) -> Result<usize> {
        // Reuse both buffers before synchronizing. Every destination read
        // must finish before the following round overwrites the same storage.
        let counts = [1, 6, 18].repeat(12);
        let total = counts.iter().sum::<usize>() * columns;
        let expected = (0..total).map(word).collect::<Vec<_>>();
        let data = source.upload(&expected)?;
        let mut produced = source.zeros(18 * columns)?;
        let mut received = destination.zeros(18 * columns)?;
        let mut readback = destination.zeros(total)?;
        let mut start = 0;
        for rows in counts {
            let len = rows * columns;
            source.stream.memcpy_dtod(
                &data.slice(start..start + len),
                &mut produced.slice_mut(..len),
            )?;
            handoff.copy(destination, &produced, &mut received, len)?;
            destination.stream.memcpy_dtod(
                &received.slice(..len),
                &mut readback.slice_mut(start..start + len),
            )?;
            start += len;
        }
        ensure!(destination.download(&readback)? == expected);
        Ok(total)
    }

    fn run(site: &mut &'static str) -> Result<Value> {
        let visible = std::env::var("CUDA_VISIBLE_DEVICES")?;
        let (from, to) = visible.split_once(',').context("two admitted UUIDs")?;
        ensure!(from.starts_with("GPU-") && to.starts_with("GPU-") && !to.contains(','));
        let (source, destination) = (Gpu::open_ampweave(from)?, Gpu::open_ampweave(to)?);
        *site = "verify_peer";
        verify(&destination, &sample(&source)?)?;
        let mut handoff = Handoff::new(&source, &destination)?;
        let bits = |i: usize| (i as u32).wrapping_mul(0x85eb_ca6b) ^ (i as u32 >> 11);
        *site = "queued_residuals";
        let residual = exercise(&source, &destination, &mut handoff, 10_240, bits)?;
        *site = "queued_embeddings";
        let embeddings = exercise(&source, &destination, &mut handoff, 2560, |i| {
            bits(i) as u16
        })?;
        Ok(json!({
            "passed": true, "verified_peer": true, "rounds_per_type": 36,
            "residual_words": residual, "embedding_words": embeddings,
        }))
    }

    #[test]
    #[ignore = "requires two Meshify-admitted, peer-capable GPUs"]
    fn event_handoff_preserves_queued_reads_and_reused_buffers() -> Result<()> {
        let mut site = "open_devices";
        let report = run(&mut site).unwrap_or_else(|error| json!({
            "passed": false, "failure_site": site,
            "driver_status": error.downcast_ref::<cudarc::driver::DriverError>().map(|e| e.0 as u32),
            "native_status": error.chain().find_map(|cause| cause.to_string()
                .rsplit_once(" returned native status ")?.1.parse::<i32>().ok()),
        }));
        let path = std::env::var_os("AMPWEAVE_PEER_HANDOFF_REPORT").context("report")?;
        let mut out = OpenOptions::new().write(true).create_new(true).open(path)?;
        serde_json::to_writer_pretty(&mut out, &report)?;
        writeln!(out)?;
        ensure!(report["passed"] == true, "event handoff parity failed");
        Ok(())
    }
}
