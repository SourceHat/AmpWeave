use super::*;

#[repr(C)]
struct RawInt8 {
    gate_up: Const,
    down: Const,
    gate_up_scales: Const,
    down_scales: Const,
}

unsafe extern "C" {
    fn ampweave_i8_head_pack(
        stream: Ptr,
        weight: Const,
        codes: Ptr,
        scales: Ptr,
        k: i32,
        n: i32,
    ) -> i32;
    fn ampweave_int8_moe_workspace(shape: *const Shape) -> usize;
    fn ampweave_int8_moe(
        stream: Ptr,
        bank: *const RawInt8,
        shape: *const Shape,
        x: Const,
        ids: Const,
        weights: Const,
        shared_gate: Const,
        out: Ptr,
        workspace: Ptr,
        bytes: usize,
    ) -> i32;
}

struct Matrix {
    codes: CudaSlice<u32>,
    scale: CudaSlice<f32>,
}

pub(super) struct Bank {
    gate_up: Matrix,
    down: Matrix,
}

fn matrices(prefix: &str, (e, h, i): (usize, usize, usize)) -> [(String, [usize; 3]); 2] {
    [
        (format!("{prefix}.experts.gate_up_proj"), [e, 2 * i, h]),
        (format!("{prefix}.experts.down_proj"), [e, h, i]),
    ]
}

impl DraftExpertPrecision {
    pub(in crate::native) fn bank_budget(
        self,
        archive: &WeightArchive,
        spec: ExpertLayout,
    ) -> Result<(u64, u64)> {
        if self == Self::Original {
            return Ok((0, 0));
        }
        let mut original = 0;
        let mut quantized = 0;
        for (name, shape @ [experts, n, k]) in
            matrices("mtp.layers.0.mlp", (spec.experts, spec.hidden, spec.width))
        {
            archive.require(&name, Dtype::Bf16, &shape)?;
            original += (experts * n * k * 2) as u64;
            quantized += (experts * n * (k + 4)) as u64;
        }
        // Streaming conversion holds at most one dense block on the device.
        Ok((
            if self == Self::Int8 { original } else { 0 },
            quantized + BLOCK as u64,
        ))
    }
}

impl Matrix {
    fn load(
        gpu: &Gpu,
        stager: &mut Stager<'_>,
        archive: &WeightArchive,
        name: &str,
        shape @ [experts, columns, k]: [usize; 3],
    ) -> Result<Self> {
        archive.require(name, Dtype::Bf16, &shape)?;
        let n = experts * columns;
        ensure!(
            k.is_multiple_of(32) && n.is_multiple_of(8),
            "unaligned INT8 expert bank"
        );
        let batch = n.min((BLOCK / (2 * k)).min(262144) / 8 * 8);
        ensure!(batch > 0, "invalid INT8 conversion block");
        let mut codes = gpu.zeros(n * k / 4)?;
        let mut scale = gpu.zeros(n)?;
        let mut staging = unsafe { gpu.stream.alloc::<u16>(batch * k)? };
        let mut raw = archive.open_tensor(name)?;
        let mut source = HalfWords::new(&mut raw, Dtype::Bf16, false);
        for start in (0..n).step_by(batch) {
            let end = n.min(start + batch);
            let elements = (end - start) * k;
            stager.fill(&mut staging.slice_mut(..elements), &mut source, |_| Ok(()))?;
            status(
                unsafe {
                    ampweave_i8_head_pack(
                        gpu.raw(),
                        gpu.read(&staging),
                        gpu.write(&mut codes.slice_mut(start * k / 4..end * k / 4)),
                        gpu.write(&mut scale.slice_mut(start..end)),
                        k.try_into()?,
                        (end - start).try_into()?,
                    )
                },
                "pack INT8 Qwen4 draft experts",
            )?;
        }
        Ok(Self { codes, scale })
    }

    fn bytes(&self) -> usize {
        4 * (self.codes.len() + self.scale.len())
    }
}

impl Bank {
    pub(super) fn load(
        gpu: &Gpu,
        archive: &WeightArchive,
        prefix: &str,
        dims: (usize, usize, usize),
    ) -> Result<Self> {
        let mut stager = Stager::new(gpu)?;
        let [(gate_up, a), (down, b)] = matrices(prefix, dims);
        Ok(Self {
            gate_up: Matrix::load(gpu, &mut stager, archive, &gate_up, a)?,
            down: Matrix::load(gpu, &mut stager, archive, &down, b)?,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        self.gate_up.bytes() + self.down.bytes()
    }

    pub(super) fn workspace(shape: Shape) -> usize {
        unsafe { ampweave_int8_moe_workspace(&shape) }
    }

    #[expect(clippy::too_many_arguments)]
    pub(super) fn forward(
        &self,
        gpu: &Gpu,
        shape: &Shape,
        input: Const,
        ids: Const,
        route: Const,
        shared: Const,
        out: Ptr,
        workspace: Ptr,
        bytes: usize,
    ) -> i32 {
        let view = RawInt8 {
            gate_up: gpu.read(&self.gate_up.codes),
            down: gpu.read(&self.down.codes),
            gate_up_scales: gpu.read(&self.gate_up.scale),
            down_scales: gpu.read(&self.down.scale),
        };
        unsafe {
            ampweave_int8_moe(
                gpu.raw(),
                &view,
                shape,
                input,
                ids,
                route,
                shared,
                out,
                workspace,
                bytes,
            )
        }
    }
}
