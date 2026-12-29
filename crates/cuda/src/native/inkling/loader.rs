use super::{Checkpoint, ExpertLayer, Gpu, Tensor, stock::StockExpertLayer};
use ampweave_core::{
    ampweave::{check_expert_scales, check_layer_layout, expert_columns, expert_prefix},
    model::{Dtype, Tensor as TensorMeta},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{
    CudaEvent, CudaSlice, CudaStream, CudaViewMut, DevicePtrMut, DeviceRepr, PinnedHostSlice,
    result,
};
use half::{bf16, f16};
use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    io::{self, Read},
    mem::size_of,
};

pub(in crate::native) const BLOCK: usize = 16 << 20;

/// Convert exactly one output block at a time, without buffering the full tensor.
pub(in crate::native) struct HalfWords<'a> {
    input: &'a mut dyn Read,
    dtype: Dtype,
    add_zero: bool,
    scratch: Vec<u8>,
}

impl<'a> HalfWords<'a> {
    pub(in crate::native) fn new(input: &'a mut dyn Read, dtype: Dtype, add_zero: bool) -> Self {
        Self {
            input,
            dtype,
            add_zero,
            scratch: Vec::new(),
        }
    }
}

impl Read for HalfWords<'_> {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if !dst.len().is_multiple_of(2) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "unaligned FP16 read",
            ));
        }
        let convert = |value: f32| {
            let value = if self.add_zero { value + 0.0 } else { value };
            f16::from_f32(value).to_bits().to_le_bytes()
        };
        match self.dtype {
            Dtype::F16 => self.input.read_exact(dst)?,
            Dtype::Bf16 => {
                self.input.read_exact(dst)?;
                for word in dst.chunks_exact_mut(2) {
                    let value = bf16::from_bits(u16::from_le_bytes(word.try_into().unwrap()));
                    word.copy_from_slice(&convert(value.to_f32()));
                }
            }
            Dtype::F32 => {
                self.scratch.resize(dst.len() * 2, 0);
                self.input.read_exact(&mut self.scratch)?;
                for (word, src) in dst.chunks_exact_mut(2).zip(self.scratch.chunks_exact(4)) {
                    word.copy_from_slice(&convert(f32::from_le_bytes(src.try_into().unwrap())));
                }
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid FP16 source dtype",
                ));
            }
        }
        Ok(dst.len())
    }
}

struct Buffer {
    host: PinnedHostSlice<u8>,
    uploaded: CudaEvent,
}

struct Pair {
    buffers: [Buffer; 2],
    next: usize,
}

#[derive(Default)]
pub(in crate::native) struct StagingCache {
    scopes: Cell<usize>,
    idle: RefCell<Option<Pair>>,
    #[cfg(test)]
    drains: Cell<usize>,
}

impl StagingCache {
    pub(in crate::native) fn is_active(&self) -> bool {
        self.scopes.get() != 0
    }

    fn drain(&self, gpu: &Gpu) -> Result<()> {
        #[cfg(test)]
        self.drains.set(self.drains.get() + 1);
        gpu.synchronize()
    }
}

impl Gpu {
    pub(in crate::native) fn staging_scope(&self) -> StagingScope<'_> {
        self.staging.scopes.set(self.staging.scopes.get() + 1);
        StagingScope(Some(self))
    }
}

pub(in crate::native) struct StagingScope<'a>(Option<&'a Gpu>);

impl StagingScope<'_> {
    fn close(&mut self) -> Result<()> {
        let Some(gpu) = self.0.take() else {
            return Ok(());
        };
        let cache = &gpu.staging;
        cache.scopes.set(cache.scopes.get() - 1);
        if !cache.is_active()
            && let Some(pair) = cache.idle.replace(None)
        {
            let drained = cache.drain(gpu);
            drop(pair);
            drained?;
        }
        Ok(())
    }

    pub(in crate::native) fn finish(mut self) -> Result<()> {
        self.close()
    }
}

impl Drop for StagingScope<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

pub(in crate::native) struct Stager<'a> {
    gpu: &'a Gpu,
    pair: Option<Pair>,
    untracked: bool,
}

pub(in crate::native) struct StagedBlock<'a> {
    input: &'a [u8],
    stream: &'a CudaStream,
    queued: &'a mut bool,
}

impl StagedBlock<'_> {
    pub(in crate::native) fn input(&self) -> &[u8] {
        self.input
    }

    pub(in crate::native) fn copy<T: DeviceRepr>(
        &mut self,
        offset: usize,
        out: &mut CudaViewMut<'_, T>,
    ) -> Result<()> {
        let bytes = out.len() * size_of::<T>();
        let end = offset
            .checked_add(bytes)
            .context("weight offset overflow")?;
        let source = self
            .input
            .get(offset..end)
            .context("weight outside staged block")?;
        let mut dest = unsafe { out.transmute_mut::<u8>(bytes) }.context("invalid weight view")?;
        let (ptr, _record_write) = dest.device_ptr_mut(self.stream);
        *self.queued = true;
        unsafe { result::memcpy_htod_async(ptr, source, self.stream.cu_stream())? };
        Ok(())
    }
}

impl Drop for Stager<'_> {
    fn drop(&mut self) {
        let cache = &self.gpu.staging;
        if !self.untracked && cache.is_active() {
            let mut idle = cache.idle.borrow_mut();
            if idle.is_none() {
                // The next stager waits only on the event for the buffer it writes.
                *idle = self.pair.take();
                return;
            }
        }
        // A transfer without a recorded event cannot be reused.
        let _ = cache.drain(self.gpu);
    }
}

impl<'a> Stager<'a> {
    pub(in crate::native) fn new(gpu: &'a Gpu) -> Result<Self> {
        let reuse = gpu.staging.idle.borrow_mut().take();
        let buffer = || -> Result<_> {
            // The hash reads these pages, so use cached pinned memory, not write-combined.
            let mut buffer = unsafe { gpu.ctx.alloc_pinned_with_flags::<u8>(BLOCK, 0)? };
            unsafe { buffer.as_mut_ptr()?.write_bytes(0, BLOCK) };
            Ok(Buffer {
                host: buffer,
                uploaded: gpu.ctx.new_event(None)?,
            })
        };
        Ok(Self {
            gpu,
            pair: Some(match reuse {
                Some(pair) => pair,
                None => Pair {
                    buffers: [buffer()?, buffer()?],
                    next: 0,
                },
            }),
            untracked: false,
        })
    }

    pub(in crate::native) fn upload<T: DeviceRepr>(
        &mut self,
        source: &mut dyn Read,
        bytes: usize,
        check: impl Fn(&[u8]) -> Result<()>,
    ) -> Result<CudaSlice<T>> {
        ensure!(
            bytes > 0 && bytes.is_multiple_of(size_of::<T>()),
            "incorrect weight size"
        );
        let stream = &self.gpu.stream;
        let mut out = unsafe { stream.alloc::<T>(bytes / size_of::<T>())? };
        self.fill(&mut out.slice_mut(..), source, check)?;
        Ok(out)
    }

    pub(in crate::native) fn fill<T: DeviceRepr>(
        &mut self,
        out: &mut CudaViewMut<'_, T>,
        source: &mut dyn Read,
        check: impl Fn(&[u8]) -> Result<()>,
    ) -> Result<()> {
        let bytes = out.len() * size_of::<T>();
        let mut dest = unsafe { out.transmute_mut::<u8>(bytes) }.context("invalid weight view")?;
        for start in (0..bytes).step_by(BLOCK) {
            let len = BLOCK.min(bytes - start);
            self.read_block(source, len, |block| {
                check(block.input)?;
                block.copy(0, &mut dest.slice_mut(start..start + len))
            })?;
        }
        Ok(())
    }

    /// Read once, scatter into the final tensors, and track the whole block with one event.
    pub(in crate::native) fn read_block(
        &mut self,
        source: &mut dyn Read,
        len: usize,
        upload: impl FnOnce(&mut StagedBlock<'_>) -> Result<()>,
    ) -> Result<()> {
        ensure!(len <= BLOCK, "weight run exceeds its staging buffer");
        if self.untracked {
            self.gpu.staging.drain(self.gpu)?;
            self.untracked = false;
        }
        let stream = &self.gpu.stream;
        let pair = self.pair.as_mut().expect("live stager");
        let slot = &mut pair.buffers[pair.next];
        if let Err(error) = slot.uploaded.synchronize() {
            self.untracked = true;
            return Err(error.into());
        }
        let input = &mut slot.host.as_mut_slice()?[..len];
        source.read_exact(input)?;
        upload(&mut StagedBlock {
            input,
            stream,
            queued: &mut self.untracked,
        })?;
        if self.untracked {
            slot.uploaded.record(stream)?;
            self.untracked = false;
            pair.next ^= 1;
        }
        Ok(())
    }

    fn dense(&mut self, name: &str, tensor: &TensorMeta, source: &mut dyn Read) -> Result<Tensor> {
        let bytes = tensor.byte_len().try_into()?;
        let unchecked = |_: &[u8]| Ok(());
        match tensor.dtype {
            Dtype::Bf16 => Ok(Tensor::from(self.upload::<u16>(source, bytes, unchecked)?)),
            Dtype::F32 => Ok(Tensor::from(self.upload::<f32>(source, bytes, unchecked)?)),
            _ => anyhow::bail!("unexpected nonexpert dtype: {name}"),
        }
    }
}

pub(super) fn load(
    gpu: &Gpu,
    ckpt: &Checkpoint,
) -> Result<(Vec<ExpertLayer>, BTreeMap<String, Tensor>)> {
    ensure!(
        cfg!(target_endian = "little"),
        "AmpWeave weight streaming requires little endian"
    );
    let t = &ckpt.config.text_config;
    let e = t.experts();
    for layer in 0..t.num_hidden_layers {
        check_layer_layout(&ckpt.archive, layer, e)?;
    }
    let mut stager = Stager::new(gpu)?;
    let mut packed = BTreeMap::new();
    let mut columns = BTreeMap::new();
    let mut dense = BTreeMap::new();
    ckpt.stream_weights(|name, tensor, source| {
        if ckpt.host_tensor(name) {
            std::io::copy(source, &mut std::io::sink())?;
            return Ok(());
        }
        let bytes = tensor.byte_len().try_into()?;
        let unchecked = |_: &[u8]| Ok(());
        if let Some((_, kind)) = name.split_once(".mlp.experts.") {
            let weight = match kind {
                "gate_up.columns" => {
                    ensure!(bytes == e.hidden * 4, "wrong expert column count");
                    let mut values = vec![0; bytes];
                    source.read_exact(&mut values)?;
                    columns.insert(
                        name.to_owned(),
                        gpu.upload(&expert_columns(&values, e.hidden)?)?,
                    );
                    return Ok(());
                }
                "gate_up.scale" | "down.scale" => {
                    stager.upload(source, bytes, check_expert_scales)?
                }
                "gate_up.q" | "gate_up.kept" | "down.q" => {
                    stager.upload(source, bytes, unchecked)?
                }
                _ => anyhow::bail!("unexpected expert tensor {name}"),
            };
            packed.insert(name.to_owned(), weight);
        } else {
            dense.insert(name.to_owned(), stager.dense(name, tensor, source)?);
        }
        Ok(())
    })?;
    gpu.synchronize()?;
    let experts = (0..t.num_hidden_layers)
        .map(|layer| {
            let prefix = expert_prefix(layer);
            let columns = columns
                .remove(&format!("{prefix}.gate_up.columns"))
                .context("missing expert columns")?;
            ExpertLayer::from_parts(e, columns, |suffix| {
                packed
                    .remove(&format!("{prefix}.{suffix}"))
                    .context("missing packed expert weight")
            })
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        packed.is_empty() && columns.is_empty(),
        "unused expert tensors"
    );
    Ok((experts, dense))
}

pub(super) fn load_stock(
    gpu: &Gpu,
    ckpt: &Checkpoint,
) -> Result<(Vec<StockExpertLayer>, BTreeMap<String, Tensor>)> {
    ensure!(
        cfg!(target_endian = "little"),
        "Inkling EXL3 requires little endian"
    );
    let t = &ckpt.config.text_config;
    let mut banks: Vec<Option<StockExpertLayer>> = (0..t.num_hidden_layers).map(|_| None).collect();
    let mut dense = BTreeMap::new();
    let mut stager = Stager::new(gpu)?;
    let load = |name: &str, tensor: &TensorMeta, source: &mut dyn Read| -> Result<()> {
        if ckpt.host_tensor(name) {
            std::io::copy(source, &mut std::io::sink())?;
            return Ok(());
        }
        if let Some((layer, expert)) = name.split_once(".mlp.experts.") {
            let layer = layer
                .strip_prefix("model.llm.layers.")
                .context("invalid EXL3 layer")?;
            let (expert, suffix) = expert.split_once('.').context("invalid EXL3 expert name")?;
            let bank = banks
                .get_mut(layer.parse::<usize>()?)
                .context("EXL3 layer out of range")?;
            if bank.is_none() {
                *bank = Some(StockExpertLayer::new(gpu, t.experts())?);
            }
            bank.as_mut()
                .unwrap()
                .load(&mut stager, expert.parse()?, suffix, source)
                .with_context(|| format!("load {name}"))?;
        } else {
            dense.insert(name.to_owned(), stager.dense(name, tensor, source)?);
        }
        Ok(())
    };
    if ckpt.is_streaming() {
        ckpt.stream_weights(load)?;
    } else {
        ckpt.archive.visit_in_file_order(load)?;
    }
    gpu.synchronize()?;
    let experts = banks
        .into_iter()
        .map(|bank| bank.context("missing Inkling EXL3 expert bank"))
        .collect::<Result<Vec<_>>>()?;
    Ok((experts, dense))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires one admitted CUDA GPU and a dense tensor fixture"]
    fn cancelled_weight_read_drains_staging() -> Result<()> {
        use ampweave_core::model::{LoadCancel, WeightArchive};
        use std::{fs::OpenOptions, io::Write, path::PathBuf};

        let run = || -> Result<_> {
            let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
            ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
            let root =
                PathBuf::from(std::env::var_os("AMPWEAVE_CANCEL_LOAD_FIXTURE").context("fixture")?);
            let cancel = LoadCancel::default();
            let archive = WeightArchive::open(&root)?.with_load_cancel(cancel.clone());
            let mut source = archive.open_tensor("first.weight")?;
            let bytes = archive.tensor("first.weight")?.byte_len().try_into()?;
            ensure!(bytes > BLOCK);
            let gpu = Gpu::open_ampweave(&uuid)?;
            let chunks = Cell::new(0);
            let attempt = (|| {
                let _stage = gpu.staging_scope();
                let mut stager = Stager::new(&gpu)?;
                stager.upload::<u16>(&mut source, bytes, |_| {
                    chunks.set(chunks.get() + 1);
                    cancel.cancel();
                    Ok(())
                })
            })();
            let Err(error) = attempt else {
                anyhow::bail!("cancelled checkpoint upload completed");
            };
            ensure!(cancel.caused(&error));
            ensure!(chunks.get() == 1 && gpu.staging.drains.get() == 1);
            ensure!(gpu.staging.idle.borrow().is_none() && !gpu.staging.is_active());
            let proof = [91u16; 512];
            ensure!(gpu.download(&gpu.upload(&proof)?)? == proof);
            Ok(serde_json::json!({
                "passed":true, "chunks_staged":chunks.get(),
                "bytes_staged":BLOCK, "drains":gpu.staging.drains.get(),
                "post_cancel_words":proof.len(),
            }))
        };
        let result = run().unwrap_or_else(|error| {
            let driver = error
                .downcast_ref::<cudarc::driver::DriverError>()
                .map(|e| e.0 as u32);
            serde_json::json!({"passed":false,"failure_site":"cancel_read","driver_status":driver})
        });
        let report = std::env::var_os("AMPWEAVE_CANCEL_LOAD_REPORT").context("report path")?;
        let mut out = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(report)?;
        serde_json::to_writer_pretty(&mut out, &result)?;
        writeln!(out)?;
        ensure!(
            result["passed"] == true,
            "cancelled load did not release staging"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires one admitted CUDA GPU"]
    fn weight_staging_overlaps_transfers_across_loaders() -> Result<()> {
        let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
        ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
        let gpu = Gpu::open_ampweave(&uuid)?;
        // Bank loading interleaves large trellis spans and very small scales.
        let large = 1 << 20;
        let small = 4608;
        let count = 96;
        let bytes = count * (large + 2 * small);
        let mut output = gpu.zeros::<u8>(bytes)?;
        let mut want = Vec::with_capacity(bytes);
        ensure!(gpu.staging.idle.borrow().is_none());
        let scope = gpu.staging_scope();
        let mut first = None;
        let mut start_entry = 0;
        for (group, end_entry) in [23, 48, 71, 96].into_iter().enumerate() {
            let inner = gpu.staging_scope();
            let mut stager = Stager::new(&gpu)?;
            assert_eq!(stager.pair.as_ref().unwrap().next, group % 2);
            let pins = stager
                .pair
                .as_mut()
                .unwrap()
                .buffers
                .each_mut()
                .map(|buffer| buffer.host.as_mut_ptr().map(|ptr| ptr as usize));
            let [lo, hi] = pins;
            let current = (lo?, hi?);
            ensure!(
                *first.get_or_insert(current) == current,
                "staging buffers were replaced"
            );
            for entry in start_entry..end_entry {
                for (part, size) in [small, small, large].into_iter().enumerate() {
                    let value = ((entry * 29 + part * 83) % 256) as u8;
                    let start = want.len();
                    want.resize(start + size, value);
                    stager.fill(
                        &mut output.slice_mut(start..start + size),
                        &mut &want[start..],
                        |_| Ok(()),
                    )?;
                }
            }
            start_entry = end_entry;
            drop(stager);
            ensure!(gpu.staging.idle.borrow().is_some());
            inner.finish()?;
            assert_eq!(gpu.staging.drains.get(), 0);
        }
        scope.finish()?;
        assert_eq!(gpu.staging.drains.get(), 1);
        ensure!(!gpu.staging.is_active() && gpu.staging.idle.borrow().is_none());
        let got = gpu.download(&output)?;
        ensure!(got == want, "a DMA read a reused staging buffer");
        Ok(())
    }
}
