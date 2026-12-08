//! Resident, mixed-bit EXL3 execution for HY4's fused latent projections.
use super::RoutedTokens;
use crate::native::{Const, Gpu, Ptr, inkling::loader::Stager, status};
use ampweave_core::{
    exl3::{Codebook, LinearSpec},
    hy4::{Checkpoint, experts::Layer},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::{collections::BTreeMap, io::Read};

#[repr(C)]
#[derive(Clone, Copy)]
struct Shape {
    rows: i32,
    experts: i32,
    latent: i32,
    intermediate: i32,
    top: i32,
    limit: f32,
}

#[repr(C)]
struct DeviceBank {
    packed: Const,
    input_scale: Const,
    output_scale: Const,
    offsets: Const,
    bits: Const,
}

unsafe extern "C" {
    fn ampweave_hy4_exl3_workspace(shape: *const Shape) -> usize;
    fn ampweave_hy4_exl3(
        stream: Ptr,
        banks: *const DeviceBank,
        shape: *const Shape,
        rates: u32,
        input: Const,
        ids: Const,
        weights: Const,
        output: Ptr,
        workspace: Ptr,
        bytes: usize,
    ) -> i32;
}

struct Bank {
    packed: CudaSlice<u16>,
    input_scale: CudaSlice<u16>,
    output_scale: CudaSlice<u16>,
    offsets: CudaSlice<u64>,
    spans: Vec<usize>,
    input: usize,
    output: usize,
}

#[derive(Clone, Copy)]
enum Field {
    Packed,
    InputScale,
    OutputScale,
}

impl Bank {
    fn reserve(g: &Gpu, experts: &[[LinearSpec; 2]], kind: usize, io: [usize; 2]) -> Result<Self> {
        let [input, output] = io;
        let mut spans = Vec::with_capacity(experts.len() + 1);
        spans.push(0usize);
        for pair in experts {
            let spec = pair[kind];
            ensure!(
                spec.input == input
                    && spec.output == output
                    && spec.codebook == Codebook::Mul1
                    && matches!(spec.tile_words, 64 | 80 | 128),
                "unsupported HY4 expert projection geometry"
            );
            let words = spec.words().context("HY4 expert length overflow")?;
            spans.push(
                spans
                    .last()
                    .unwrap()
                    .checked_add(words)
                    .context("HY4 packed bank overflow")?,
            );
        }
        let offsets = g.upload(
            &spans[..experts.len()]
                .iter()
                .map(|&x| x as u64)
                .collect::<Vec<_>>(),
        )?;
        Ok(Self {
            packed: unsafe { g.overwritten(*spans.last().unwrap())? },
            input_scale: unsafe {
                g.overwritten(
                    experts
                        .len()
                        .checked_mul(input)
                        .context("HY4 input scales overflow")?,
                )?
            },
            output_scale: unsafe {
                g.overwritten(
                    experts
                        .len()
                        .checked_mul(output)
                        .context("HY4 output scales overflow")?,
                )?
            },
            offsets,
            spans,
            input,
            output,
        })
    }

    fn fill(
        &mut self,
        stager: &mut Stager<'_>,
        e: usize,
        field: Field,
        source: &mut dyn Read,
    ) -> Result<()> {
        let (dest, start, end) = match field {
            Field::Packed => (&mut self.packed, self.spans[e], self.spans[e + 1]),
            Field::InputScale => (&mut self.input_scale, e * self.input, (e + 1) * self.input),
            Field::OutputScale => (
                &mut self.output_scale,
                e * self.output,
                (e + 1) * self.output,
            ),
        };
        stager.fill(&mut dest.slice_mut(start..end), source, |_| Ok(()))
    }

    fn view(&self, g: &Gpu, bits: &CudaSlice<u8>) -> DeviceBank {
        DeviceBank {
            packed: g.read(&self.packed),
            input_scale: g.read(&self.input_scale),
            output_scale: g.read(&self.output_scale),
            offsets: g.read(&self.offsets),
            bits: g.read(bits),
        }
    }
}

pub struct Experts {
    shape: Shape,
    bits: CudaSlice<u8>,
    rates: u32,
    banks: [Bank; 2],
}

pub struct ExpertWorkspace {
    rows: usize,
    scratch: CudaSlice<u8>,
}

impl Experts {
    pub fn load(g: &Gpu, checkpoint: &Checkpoint, layer: usize) -> Result<Self> {
        let text = &checkpoint.text;
        let layer = checkpoint
            .experts
            .layers
            .get(&layer)
            .context("missing HY4 expert layer")?;
        Self::load_layer(
            g,
            layer,
            text.n_routed_experts,
            text.routed_expert_hidden_size,
            text.moe_intermediate_size,
            text.num_experts_per_tok,
            text.swiglu_limit,
        )
    }

    fn load_layer(
        g: &Gpu,
        layer: &Layer,
        count: usize,
        latent: usize,
        intermediate: usize,
        top: usize,
        limit: f32,
    ) -> Result<Self> {
        ensure!(
            cfg!(target_endian = "little"),
            "HY4 weight streaming requires little endian"
        );
        let shape = Shape {
            rows: 1,
            experts: count.try_into()?,
            latent: latent.try_into()?,
            intermediate: intermediate.try_into()?,
            top: top.try_into()?,
            limit,
        };
        ensure!(
            unsafe { ampweave_hy4_exl3_workspace(&shape) } > 0,
            "unsupported HY4 expert geometry"
        );
        let mut specs = Vec::with_capacity(count);
        for group in &layer.groups {
            ensure!(specs.len() == group.start, "out-of-order HY4 expert group");
            specs.extend_from_slice(&group.sizes);
        }
        ensure!(
            specs.len() == count && specs.iter().all(|[a, b]| a.tile_words == b.tile_words),
            "HY4 experts do not match the layer's bitrate map"
        );
        let mut banks = [
            Bank::reserve(g, &specs, 0, [latent, 2 * intermediate])?,
            Bank::reserve(g, &specs, 1, [intermediate, latent])?,
        ];
        let bits = specs
            .iter()
            .map(|s| (s[0].tile_words / 16) as u8)
            .collect::<Vec<_>>();
        let rates = bits.iter().fold(0u32, |acc, &bits| acc | 1u32 << bits);
        let mut stager = Stager::new(g)?;
        for group in &layer.groups {
            let mut destinations = BTreeMap::new();
            for expert in group.start..group.start + group.sizes.len() {
                for (bank, name) in ["gate_up", "down"].into_iter().enumerate() {
                    for (suffix, field) in [
                        ("trellis", Field::Packed),
                        ("suh", Field::InputScale),
                        ("svh", Field::OutputScale),
                    ] {
                        destinations
                            .insert(format!("{expert}.{name}.{suffix}"), (bank, expert, field));
                    }
                }
            }
            group.weights.visit_tensors(
                destinations.keys().map(String::as_str),
                |name, source| {
                    let (index, expert, field) = destinations[name];
                    banks[index].fill(&mut stager, expert, field, source)
                },
            )?;
        }
        drop(stager);
        Ok(Self {
            shape,
            bits: g.upload(&bits)?,
            rates,
            banks,
        })
    }

    pub fn workspace(&self, g: &Gpu, rows: usize) -> Result<ExpertWorkspace> {
        let shape = Shape {
            rows: rows.try_into()?,
            ..self.shape
        };
        let bytes = unsafe { ampweave_hy4_exl3_workspace(&shape) };
        ensure!(bytes > 0, "invalid HY4 expert workspace");
        Ok(ExpertWorkspace {
            rows,
            scratch: unsafe { g.overwritten(bytes)? },
        })
    }

    pub fn forward(
        &self,
        g: &Gpu,
        work: &mut ExpertWorkspace,
        route: RoutedTokens<'_>,
        output: &mut CudaSlice<u16>,
    ) -> Result<()> {
        let p = Shape {
            rows: route.rows.try_into()?,
            ..self.shape
        };
        let bytes = unsafe { ampweave_hy4_exl3_workspace(&p) };
        let latent = p.latent as usize;
        ensure!(
            (1..=work.rows).contains(&route.rows)
                && route.top == p.top as usize
                && route.rows <= route.input.len().min(output.len()) / latent
                && route.rows <= route.indices.len().min(route.scores.len()) / route.top
                && bytes > 0
                && bytes <= work.scratch.len(),
            "HY4 expert batch exceeds workspace"
        );
        let banks = self.banks.each_ref().map(|b| b.view(g, &self.bits));
        let available = work.scratch.len();
        status(
            unsafe {
                ampweave_hy4_exl3(
                    g.raw(),
                    banks.as_ptr(),
                    &p,
                    self.rates,
                    g.read(route.input),
                    g.read(route.indices),
                    g.read(route.scores),
                    g.write(output),
                    g.write(&mut work.scratch),
                    available,
                )
            },
            "HY4 mixed-bit EXL3 latent experts",
        )
    }
}
