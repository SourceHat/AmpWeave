use super::{Const, Gpu, Ptr, status};
use anyhow::{Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtr};

unsafe extern "C" {
    fn ampweave_i8_head_pack(
        stream: Ptr,
        weight: Const,
        codes: Ptr,
        scales: Ptr,
        k: i32,
        n: i32,
    ) -> i32;
    fn ampweave_i8_head_project(
        stream: Ptr,
        codes: Const,
        scales: Const,
        input: Const,
        input_codes: Ptr,
        input_scales: Ptr,
        output: Ptr,
        rows: i32,
        k: i32,
        n: i32,
    ) -> i32;
    fn ampweave_i8_head_pick(
        stream: Ptr,
        codes: Const,
        scales: Const,
        input: Const,
        input_codes: Ptr,
        input_scales: Ptr,
        scratch: Ptr,
        winners: Ptr,
        rows: i32,
        k: i32,
        n: i32,
    ) -> i32;
}

pub(super) struct Int8Head {
    pub(super) fused_pick: bool,
    codes: CudaSlice<u32>,
    scales: CudaSlice<f32>,
    input: CudaSlice<u32>,
    input_scales: CudaSlice<f32>,
    hidden: usize,
    vocabulary: usize,
}

fn code_words(hidden: usize, vocab: usize, rows: usize) -> Result<usize> {
    ensure!(
        (32..=16384).contains(&hidden)
            && hidden.is_multiple_of(32)
            && (2..=262144).contains(&vocab)
            && (1..=Int8Head::MAX_ROWS).contains(&rows),
        "unsupported INT8 proposal head geometry"
    );
    Ok(vocab.next_multiple_of(8) * (hidden / 4))
}

impl Int8Head {
    pub(super) const MAX_ROWS: usize = 32;

    pub(super) fn bytes(hidden: usize, vocab: usize, rows: usize) -> Result<u64> {
        let words = code_words(hidden, vocab, rows)?;
        Ok(4 * (words + vocab + rows * (hidden / 4 + 1)) as u64)
    }

    pub(super) fn make(
        gpu: &Gpu,
        weight: &CudaSlice<u16>,
        hidden: usize,
        vocabulary: usize,
        rows: usize,
    ) -> Result<Self> {
        let words = code_words(hidden, vocabulary, rows)?;
        ensure!(
            weight.len() == hidden * vocabulary,
            "invalid proposal head weight span"
        );
        let mut codes = gpu.zeros(words)?;
        let mut scales = gpu.zeros(vocabulary)?;
        status(
            unsafe {
                ampweave_i8_head_pack(
                    gpu.raw(),
                    gpu.read(weight),
                    gpu.write(&mut codes),
                    gpu.write(&mut scales),
                    hidden as i32,
                    vocabulary as i32,
                )
            },
            "pack Qwen4 INT8 proposal head",
        )?;
        Ok(Self {
            fused_pick: gpu.compute_capability().is_ok_and(|cc| cc == (8, 0)),
            codes,
            scales,
            input: gpu.zeros(rows * hidden / 4)?,
            input_scales: gpu.zeros(rows)?,
            hidden,
            vocabulary,
        })
    }

    pub(super) fn pick(
        &mut self,
        gpu: &Gpu,
        input: &impl DevicePtr<u16>,
        scratch: &mut CudaSlice<f32>,
        winners: &mut CudaSlice<i32>,
        rows: usize,
    ) -> Result<Vec<Option<u32>>> {
        ensure!(
            rows > 0
                && rows <= self.input_scales.len()
                && rows * self.hidden <= input.len()
                && rows * self.vocabulary <= scratch.len()
                && rows <= winners.len(),
            "invalid INT8 proposal head batch"
        );
        // The existing FP32 arena also fits the much smaller tile-rank array.
        status(
            unsafe {
                ampweave_i8_head_pick(
                    gpu.raw(),
                    gpu.read(&self.codes),
                    gpu.read(&self.scales),
                    gpu.read_view(input),
                    gpu.write(&mut self.input),
                    gpu.write(&mut self.input_scales),
                    gpu.write(scratch),
                    gpu.write(winners),
                    rows as i32,
                    self.hidden as i32,
                    self.vocabulary as i32,
                )
            },
            "pick Qwen4 INT8 proposals",
        )?;
        gpu.download_argmax(winners, rows, self.vocabulary)
    }

    pub(super) fn project(
        &mut self,
        gpu: &Gpu,
        input: &impl DevicePtr<u16>,
        output: &mut CudaSlice<f32>,
        rows: usize,
    ) -> Result<()> {
        ensure!(
            rows > 0
                && rows <= self.input_scales.len()
                && rows * self.hidden <= input.len()
                && rows * self.vocabulary <= output.len(),
            "invalid INT8 proposal head batch"
        );
        status(
            unsafe {
                ampweave_i8_head_project(
                    gpu.raw(),
                    gpu.read(&self.codes),
                    gpu.read(&self.scales),
                    gpu.read_view(input),
                    gpu.write(&mut self.input),
                    gpu.write(&mut self.input_scales),
                    gpu.write(output),
                    rows as i32,
                    self.hidden as i32,
                    self.vocabulary as i32,
                )
            },
            "score Qwen4 INT8 proposals",
        )
    }
}
