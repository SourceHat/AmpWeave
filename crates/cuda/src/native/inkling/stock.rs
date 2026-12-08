use super::loader::Stager;
use crate::native::{Const, Gpu, Ptr, status};
use ampweave_core::ampweave::{Experts, stock};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;
use std::io::Read;

#[repr(C)]
struct DeviceBank {
    packed: Const,
    suh: Const,
    svh: Const,
}

unsafe extern "C" {
    fn ampweave_stock_expert_workspace(rows: i32, e: i32, h: i32, i: i32, top: i32) -> usize;
    fn ampweave_stock_experts(
        stream: Ptr,
        gate_up: *const DeviceBank,
        down: *const DeviceBank,
        input: Const,
        ids: Const,
        route: Const,
        output: Ptr,
        workspace: Ptr,
        bytes: usize,
        rows: i32,
        e: i32,
        h: i32,
        i: i32,
        top: i32,
        gate_cap: f32,
        up_cap: f32,
    ) -> i32;
}

struct Bank {
    packed: CudaSlice<u16>,
    suh: CudaSlice<u16>,
    svh: CudaSlice<u16>,
    words: usize,
    input: usize,
    output: usize,
}

impl Bank {
    fn new(gpu: &Gpu, experts: usize, input: usize, output: usize) -> Result<Self> {
        let words = (input / 16) * (output / 16) * stock::WORDS_PER_TILE;
        Ok(Self {
            packed: gpu.zeros(experts * words)?,
            suh: gpu.zeros(experts * input)?,
            svh: gpu.zeros(experts * output)?,
            words,
            input,
            output,
        })
    }

    fn load(
        &mut self,
        stager: &mut Stager<'_>,
        expert: usize,
        part: &str,
        mut source: &mut dyn Read,
    ) -> Result<()> {
        let (buffer, len) = match part {
            "trellis" => (&mut self.packed, self.words),
            "suh" => (&mut self.suh, self.input),
            "svh" => (&mut self.svh, self.output),
            "mul1" => {
                let mut word = [0u8; 4];
                source.read_exact(&mut word)?;
                ensure!(
                    u32::from_le_bytes(word) == stock::MUL1,
                    "unknown Inkling EXL3 Mul1 marker"
                );
                return Ok(());
            }
            _ => anyhow::bail!("unexpected Inkling EXL3 expert member"),
        };
        stager.fill(
            &mut buffer.slice_mut(expert * len..(expert + 1) * len),
            &mut source,
            |_| Ok(()),
        )
    }

    fn view(&self, gpu: &Gpu) -> DeviceBank {
        DeviceBank {
            packed: gpu.read(&self.packed),
            suh: gpu.read(&self.suh),
            svh: gpu.read(&self.svh),
        }
    }
}

pub(super) struct StockExpertLayer {
    shape: Experts,
    gate_up: Bank,
    down: Bank,
}

impl StockExpertLayer {
    pub(super) fn new(gpu: &Gpu, shape: Experts) -> Result<Self> {
        let e = shape.validate()?;
        Ok(Self {
            shape: e,
            gate_up: Bank::new(gpu, e.count, e.hidden, 2 * e.intermediate)?,
            down: Bank::new(gpu, e.count, e.intermediate, e.hidden)?,
        })
    }

    pub(super) fn load(
        &mut self,
        stager: &mut Stager<'_>,
        expert: usize,
        suffix: &str,
        source: &mut dyn Read,
    ) -> Result<()> {
        ensure!(expert < self.shape.count, "EXL3 expert outside its bank");
        let (projection, part) = suffix
            .split_once('.')
            .ok_or_else(|| anyhow::anyhow!("missing Inkling EXL3 tensor member"))?;
        match projection {
            "gate_up_proj" => &mut self.gate_up,
            "down_proj" => &mut self.down,
            _ => anyhow::bail!("unexpected Inkling EXL3 projection"),
        }
        .load(stager, expert, part, source)
    }

    pub(super) fn workspace_bytes(rows: usize, e: Experts) -> Result<usize> {
        let e = e.validate()?;
        let bytes = unsafe {
            ampweave_stock_expert_workspace(
                rows.try_into()?,
                e.count.try_into()?,
                e.hidden.try_into()?,
                e.intermediate.try_into()?,
                e.top_k.try_into()?,
            )
        };
        ensure!(bytes != 0, "unsupported Inkling EXL3 expert geometry");
        Ok(bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &self,
        gpu: &Gpu,
        input: &CudaSlice<u16>,
        ids: &CudaSlice<i32>,
        route: &CudaSlice<f32>,
        output: &mut CudaSlice<u16>,
        workspace: &mut CudaSlice<u8>,
        rows: usize,
        gate_cap: f32,
        up_cap: f32,
    ) -> Result<()> {
        let e = self.shape;
        let bytes = Self::workspace_bytes(rows, e)?;
        ensure!(
            input.len() >= rows * e.hidden
                && output.len() >= rows * e.hidden
                && ids.len() >= rows * e.top_k
                && route.len() >= rows * e.top_k
                && workspace.len() >= bytes
                && gate_cap.is_finite()
                && gate_cap > 0.0
                && up_cap.is_finite()
                && up_cap > 0.0,
            "invalid Inkling EXL3 expert input or workspace"
        );
        let gate_up = self.gate_up.view(gpu);
        let down = self.down.view(gpu);
        status(
            unsafe {
                ampweave_stock_experts(
                    gpu.raw(),
                    &gate_up,
                    &down,
                    gpu.read(input),
                    gpu.read(ids),
                    gpu.read(route),
                    gpu.write(output),
                    gpu.write(workspace),
                    bytes,
                    rows.try_into()?,
                    e.count.try_into()?,
                    e.hidden.try_into()?,
                    e.intermediate.try_into()?,
                    e.top_k.try_into()?,
                    gate_cap,
                    up_cap,
                )
            },
            "Inkling EXL3 routed experts",
        )
    }
}
