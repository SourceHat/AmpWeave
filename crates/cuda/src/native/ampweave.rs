use super::{Const, Gpu, Ptr, status};
use ampweave_core::{
    ampweave::{Experts, check_layer, expert_prefix},
    model::WeightArchive,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;

#[repr(C)]
struct DeviceWeights {
    gate_up: Const,
    gate_up_scale: Const,
    kept_bf16: Const,
    columns: Const,
    down: Const,
    down_scale: Const,
}

unsafe extern "C" {
    fn ampweave_expert_workspace(
        rows: i32,
        experts: i32,
        hidden: i32,
        intermediate: i32,
        top_k: i32,
    ) -> usize;
    fn ampweave_experts(
        stream: Ptr,
        weights: *const DeviceWeights,
        input: Const,
        ids: Const,
        routes: Const,
        output: Ptr,
        workspace: Ptr,
        workspace_bytes: usize,
        rows: i32,
        experts: i32,
        hidden: i32,
        intermediate: i32,
        top_k: i32,
        gate_cap: f32,
        up_cap: f32,
        path: i32,
    ) -> i32;
}

#[derive(Clone, Copy)]
pub enum ExpertPath {
    Auto = 0,
    Direct = 1,
    Tensor = 2,
    Integer = 3,
}

pub struct ExpertLayer {
    shape: Experts,
    gate_up: CudaSlice<u8>,
    gate_up_scale: CudaSlice<u8>,
    kept_bf16: CudaSlice<u8>,
    columns: CudaSlice<u32>,
    down: CudaSlice<u8>,
    down_scale: CudaSlice<u8>,
}

impl ExpertLayer {
    pub fn load(gpu: &Gpu, archive: &WeightArchive, layer: usize, shape: Experts) -> Result<Self> {
        let columns = check_layer(archive, layer, shape)?;
        let prefix = expert_prefix(layer);
        Self::from_parts(shape, gpu.upload(&columns)?, |name| {
            gpu.upload(&archive.read(&format!("{prefix}.{name}"))?)
        })
    }

    pub(super) fn from_parts(
        shape: Experts,
        columns: CudaSlice<u32>,
        mut load: impl FnMut(&str) -> Result<CudaSlice<u8>>,
    ) -> Result<Self> {
        Ok(Self {
            shape,
            gate_up: load("gate_up.q")?,
            gate_up_scale: load("gate_up.scale")?,
            kept_bf16: load("gate_up.kept")?,
            columns,
            down: load("down.q")?,
            down_scale: load("down.scale")?,
        })
    }

    pub fn workspace_bytes(rows: usize, shape: Experts) -> Result<usize> {
        let e = shape.validate()?;
        let bytes = unsafe {
            ampweave_expert_workspace(
                rows.try_into()?,
                e.count.try_into()?,
                e.hidden.try_into()?,
                e.intermediate.try_into()?,
                e.top_k.try_into()?,
            )
        };
        ensure!(bytes != 0, "unsupported AmpWeave batch size");
        Ok(bytes)
    }

    /// IDs come from the model router, with distinct experts for each row.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        gpu: &Gpu,
        input: &CudaSlice<u16>,
        ids: &CudaSlice<i32>,
        routes: &CudaSlice<f32>,
        output: &mut CudaSlice<u16>,
        workspace: &mut CudaSlice<u8>,
        rows: usize,
        gate_cap: f32,
        up_cap: f32,
        path: ExpertPath,
    ) -> Result<()> {
        let e = self.shape;
        let bytes = Self::workspace_bytes(rows, e)?;
        let width = rows
            .checked_mul(e.hidden)
            .context("AmpWeave width overflow")?;
        ensure!(
            input.len() >= width
                && output.len() >= width
                && ids.len() >= rows * e.top_k
                && routes.len() >= rows * e.top_k
                && workspace.len() >= bytes
                && gate_cap.is_finite()
                && gate_cap > 0.0
                && up_cap.is_finite()
                && up_cap > 0.0,
            "AmpWeave expert inputs or workspace are too small"
        );
        let weights = DeviceWeights {
            gate_up: gpu.read(&self.gate_up),
            gate_up_scale: gpu.read(&self.gate_up_scale),
            kept_bf16: gpu.read(&self.kept_bf16),
            columns: gpu.read(&self.columns),
            down: gpu.read(&self.down),
            down_scale: gpu.read(&self.down_scale),
        };
        status(
            unsafe {
                ampweave_experts(
                    gpu.raw(),
                    &weights,
                    gpu.read(input),
                    gpu.read(ids),
                    gpu.read(routes),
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
                    path as i32,
                )
            },
            "AmpWeave routed experts",
        )
    }
}
