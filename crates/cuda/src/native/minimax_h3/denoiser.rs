use super::int8_attention;
use crate::native::{
    Const, Gpu, Ptr, ampweave_gemm, convrot, inkling::loader::Stager, reference_flash, status,
};
use ampweave_core::{
    minimax_h3::{DenoiseLayout, DenoiserPack as P, Mode, TimePlan},
    model::{Dtype, WeightArchive},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, CudaView, CudaViewMut, DevicePtr, DevicePtrMut, DeviceRepr};
use half::{bf16, f16};
use std::ptr;

type Words = CudaSlice<u16>;
const H: usize = P::HIDDEN;
const HEAD: usize = P::HEAD_WIDTH;
const INNER: usize = P::HEADS * HEAD;
const MLP: usize = P::BRANCHES;
const ROT: usize = 96;
const MOD: usize = 3 * 6 * H;
const PIKA_HEAD_GROUP: usize = 7;

unsafe extern "C" {
    fn ampweave_h3_fp32_linear(
        stream: Ptr,
        blas: Ptr,
        x: Const,
        w: Const,
        bias: Const,
        y: Ptr,
        work: Ptr,
        work_size: usize,
        rows: i32,
        width: i32,
        columns: i32,
    ) -> i32;
    fn ampweave_h3_adaptive(
        stream: Ptr,
        time: Const,
        w: Const,
        bias: Const,
        out: Ptr,
        states: i32,
        half_bias: bool,
        final_layer: bool,
    ) -> i32;
    fn ampweave_h3_rotary(
        stream: Ptr,
        positions: Const,
        frequency: Const,
        out: Ptr,
        rows: i32,
    ) -> i32;
    fn ampweave_h3_normalize(
        stream: Ptr,
        x: Const,
        gamma: Const,
        modulate: Const,
        map: Const,
        out: Ptr,
        rows: i32,
        stage: i32,
    ) -> i32;
    fn ampweave_h3_add(
        stream: Ptr,
        x: Ptr,
        update: Const,
        modulate: Const,
        map: Const,
        rows: i32,
        width: i32,
        stage: i32,
    ) -> i32;
    fn ampweave_h3_pack(
        stream: Ptr,
        qkv: Const,
        qw: Const,
        kw: Const,
        rotary: Const,
        q: Ptr,
        k: Ptr,
        v: Ptr,
        rows: i32,
    ) -> i32;
    fn ampweave_h3_swiglu(stream: Ptr, input: Const, out: Ptr, rows: i32) -> i32;
    fn ampweave_dense_bf16_attention_128(
        stream: Ptr,
        q: Const,
        k: Const,
        v: Const,
        out: Ptr,
        rows: i32,
        keys: i32,
        heads: i32,
    ) -> i32;
}

pub struct DenoiseGeometry {
    table: Vec<f32>,
    frequency: CudaSlice<f32>,
}

pub struct DenoiseCondition {
    pub(super) time: CudaSlice<f32>,
    rotary: Words,
    pub(super) map: CudaSlice<i32>,
}

/// One resident copy of the base and any adapter. Workspace is owned by
/// the request and shared across layers.
pub struct DenoiserBody {
    geometry: DenoiseGeometry,
    blocks: Vec<DenoiserBlock>,
    refiner: Vec<DenoiserBlock>,
    refiner_norm: Words,
    adapter_rank: usize,
}

impl DenoiserBody {
    pub fn load(g: &Gpu, pack: &P, adapter: Option<&WeightArchive>) -> Result<Self> {
        if let Some(a) = adapter {
            ensure!(
                matches!(pack.mode, Mode::Video)
                    && a.tensors.len() == 8 * (P::LAYERS + P::REFINERS),
                "unsupported MiniMax H3 adapter archive"
            );
        }
        let mut stage = Stager::new(g)?;
        let mut load = |kind| DenoiserBlock::stage(g, pack, kind, adapter, &mut stage);
        let mut blocks = Vec::with_capacity(P::LAYERS);
        let mut refiner = Vec::with_capacity(P::REFINERS);
        for i in 0..P::LAYERS {
            blocks.push(load(BlockKind::Denoise(i))?);
        }
        for i in 0..P::REFINERS {
            refiner.push(load(BlockKind::Refine(i))?);
        }
        let adapter_rank = blocks
            .iter()
            .chain(&refiner)
            .flat_map(|block| [&block.qkv, &block.o, &block.up, &block.down])
            .filter_map(|m| m.adapter.as_ref().map(|a| a.rank))
            .max()
            .unwrap_or(0);
        Ok(Self {
            geometry: DenoiseGeometry::load(g, pack)?,
            blocks,
            refiner,
            refiner_norm: tensor(&pack.weights, "token_refiner.final_norm.weight", &mut stage)?,
            adapter_rank,
        })
    }

    pub fn prepare(
        &self,
        g: &Gpu,
        layout: &DenoiseLayout,
        time: &TimePlan,
        chunk: usize,
    ) -> Result<(DenoiseCondition, DenoiserWorkspace)> {
        let position = layout.positions();
        let mut work = DenoiserWorkspace::new(
            g,
            position.len(),
            chunk,
            time.times.len(),
            self.adapter_rank,
        )?;
        if self.blocks.iter().any(|block| block.int8_attention) {
            work.int8_attention = Some(int8_attention::Workspace::new(g, position.len())?);
        }
        Ok((
            self.geometry
                .prepare(g, position, &time.times, &time.rows)?,
            work,
        ))
    }

    pub fn refine_hidden(&self, g: &Gpu, text: &mut Words, chunk: usize) -> Result<()> {
        ensure!(
            !text.is_empty() && text.len().is_multiple_of(H),
            "invalid MiniMax H3 text state"
        );
        let mut work = DenoiserWorkspace::new(g, text.len() / H, chunk, 0, self.adapter_rank)?;
        for block in &self.refiner {
            block.forward(g, text, None, &mut work)?;
        }
        *text = finish_refiner(g, text, &self.refiner_norm)?;
        Ok(())
    }

    pub(super) fn update_time(
        &self,
        g: &Gpu,
        plan: &TimePlan,
        condition: &mut DenoiseCondition,
        work: &mut DenoiserWorkspace,
    ) -> Result<()> {
        self.geometry
            .update_time(g, &plan.times, &plan.rows, condition)?;
        let size = plan.times.len() * MOD;
        if work.modulation.len() < size {
            work.modulation = unsafe { g.overwritten(size)? };
        }
        Ok(())
    }

    pub fn forward(
        &self,
        g: &Gpu,
        state: &mut Words,
        condition: &DenoiseCondition,
        work: &mut DenoiserWorkspace,
    ) -> Result<()> {
        self.observe(g, state, condition, work, |_, _| Ok(()))
    }

    #[doc(hidden)]
    pub fn observe(
        &self,
        g: &Gpu,
        state: &mut Words,
        condition: &DenoiseCondition,
        work: &mut DenoiserWorkspace,
        mut observe: impl FnMut(usize, &Words) -> Result<()>,
    ) -> Result<()> {
        for (i, block) in self.blocks.iter().enumerate() {
            block.forward(g, state, Some(condition), work)?;
            observe(i, state)?;
        }
        Ok(())
    }
}

fn finish_refiner(g: &Gpu, text: &Words, gamma: &Words) -> Result<Words> {
    let mut result = unsafe { g.overwritten(text.len())? };
    normalize(
        g,
        g.read(text),
        gamma,
        (ptr::null(), ptr::null()),
        g.write(&mut result),
        text.len() / H,
        0,
    )?;
    Ok(result)
}

/// Check the final text normalization independently of upstream rounding.
#[doc(hidden)]
pub fn finish_text(g: &Gpu, pack: &P, text: &Words) -> Result<Words> {
    ensure!(
        !text.is_empty() && text.len().is_multiple_of(H),
        "invalid H3 refiner output span"
    );
    let gamma = tensor(
        &pack.weights,
        "token_refiner.final_norm.weight",
        &mut Stager::new(g)?,
    )?;
    finish_refiner(g, text, &gamma)
}

impl DenoiseGeometry {
    pub fn load(g: &Gpu, pack: &P) -> Result<Self> {
        let floats = |key: &str| -> Result<Vec<f32>> {
            let data = pack.weights.read(key)?;
            let values = data
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
                .collect::<Vec<_>>();
            ensure!(
                values.iter().all(|x| x.is_finite()),
                "invalid MiniMax H3 curve or frequency"
            );
            Ok(values)
        };
        Ok(Self {
            table: floats("adaln_t_table")?,
            frequency: g.upload(&floats("rope.inv_freq")?)?,
        })
    }

    /// Modulation indices select `3 * timestep_index + modality_tag`. Tags
    /// are visual = 0, text = 1, audio = 2, including vision rows in text.
    pub fn prepare(
        &self,
        g: &Gpu,
        positions: &[[f32; 3]],
        times: &[f32],
        modulation: &[i32],
    ) -> Result<DenoiseCondition> {
        let rows = positions.len();
        ensure!(
            valid_rows(rows)
                && rows == modulation.len()
                && positions.as_flattened().iter().all(|v| v.is_finite()),
            "invalid MiniMax H3 positions"
        );
        let time = self.time_vectors(times, modulation)?;
        let coords = g.upload(positions.as_flattened())?;
        let mut rotary = unsafe { g.overwritten(rows * ROT)? };
        status(
            unsafe {
                ampweave_h3_rotary(
                    g.raw(),
                    g.read_view(&coords),
                    g.read_view(&self.frequency),
                    g.write(&mut rotary),
                    rows.try_into()?,
                )
            },
            "MiniMax H3 rotary table",
        )?;
        Ok(DenoiseCondition {
            time: g.upload(&time)?,
            rotary,
            map: g.upload(modulation)?,
        })
    }

    fn time_vectors(&self, times: &[f32], rows: &[i32]) -> Result<Vec<f32>> {
        ensure!(
            !times.is_empty()
                && times.len() <= u16::MAX as usize
                && times.iter().all(|v| v.is_finite())
                && rows
                    .iter()
                    .all(|&i| i >= 0 && (i as usize) < times.len() * 3),
            "invalid MiniMax H3 time map"
        );
        Ok(times
            .iter()
            .flat_map(|&v| {
                let p = v.clamp(0., 1.) * 1024.;
                let i = (p as usize).min(1023);
                let w = p - i as f32;
                (0..P::TIME_DIM).map(move |k| {
                    let a = self.table[i * P::TIME_DIM + k];
                    let b = self.table[(i + 1) * P::TIME_DIM + k];
                    // Match lerp's numerically stable change of origin at 0.5.
                    if w < 0.5 {
                        w.mul_add(b - a, a)
                    } else {
                        (w - 1.).mul_add(b - a, b)
                    }
                })
            })
            .collect())
    }

    fn update_time(
        &self,
        g: &Gpu,
        times: &[f32],
        rows: &[i32],
        condition: &mut DenoiseCondition,
    ) -> Result<()> {
        ensure!(
            rows.len() == condition.map.len(),
            "MiniMax H3 timestep update changes layout"
        );
        let time = self.time_vectors(times, rows)?;
        if condition.time.len() == time.len() {
            g.upload_view(&time, &mut condition.time)?;
        } else {
            condition.time = g.upload(&time)?;
        }
        g.upload_view(rows, &mut condition.map)
    }
}

fn valid_rows(rows: usize) -> bool {
    rows > 0 && rows <= i32::MAX as usize / INNER
}

struct Adapter {
    a: Words,
    b: Words,
    rank: usize,
}

struct Projection {
    base: Base,
    adapter: Option<Adapter>,
    k: usize,
    n: usize,
}

#[expect(clippy::large_enum_variant)]
enum Base {
    Packed(convrot::Matrix),
    Dense(Words),
}

pub(super) fn tensor<T: DeviceRepr>(
    w: &WeightArchive,
    name: &str,
    stage: &mut Stager<'_>,
) -> Result<CudaSlice<T>> {
    let bytes = w.tensor(name)?.byte_len().try_into()?;
    stage.upload(&mut w.open_tensor(name)?, bytes, |_| Ok(()))
}

impl Projection {
    #[allow(clippy::too_many_arguments)]
    fn load(
        g: &Gpu,
        w: &WeightArchive,
        adapter: Option<&WeightArchive>,
        name: &str,
        shape: (usize, usize),
        packed: bool,
        stage: &mut Stager<'_>,
    ) -> Result<Self> {
        let (k, n) = shape;
        let key = format!("{name}.weight");
        let base = if packed {
            w.require(&key, Dtype::I8, &[n, k])?;
            Base::Packed(convrot::Matrix::load_staged(g, w, name, stage)?)
        } else {
            w.require(&key, Dtype::Bf16, &[n, k])?;
            Base::Dense(tensor(w, &key, stage)?)
        };
        let adapter = adapter
            .map(|a| -> Result<_> {
                let ak = format!("diffusion_model.{name}.lora_A.weight");
                let bk = format!("diffusion_model.{name}.lora_B.weight");
                let rank = a
                    .tensor(&ak)?
                    .shape
                    .first()
                    .copied()
                    .context("missing MiniMax adapter rank")?;
                ensure!((1..=4096).contains(&rank), "invalid MiniMax adapter rank");
                a.require(&ak, Dtype::Bf16, &[rank, k])?;
                a.require(&bk, Dtype::Bf16, &[n, rank])?;
                Ok(Adapter {
                    a: tensor(a, &ak, stage)?,
                    b: tensor(a, &bk, stage)?,
                    rank,
                })
            })
            .transpose()?;
        Ok(Self {
            base,
            adapter,
            k,
            n,
        })
    }

    fn forward(
        &self,
        g: &Gpu,
        input: &impl DevicePtr<u16>,
        out: &mut impl DevicePtrMut<u16>,
        rows: usize,
        scratch: &mut ProjectionScratch,
    ) -> Result<()> {
        ensure!(
            input.len() == rows * self.k && out.len() == rows * self.n,
            "invalid MiniMax projection span"
        );
        match &self.base {
            Base::Packed(m) => {
                convrot::Matrix::forward_into(g, input, rows, [m], [out], &mut scratch.convrot)?
            }
            Base::Dense(w) => dense(g, g.default_blas()?, input, w, out, (rows, self.k, self.n))?,
        };
        if let Some(a) = &self.adapter {
            let (h, d) = scratch
                .adapter
                .as_mut()
                .context("missing MiniMax adapter workspace")?;
            ensure!(
                h.len() >= rows * a.rank && d.len() >= rows * self.n,
                "short MiniMax adapter workspace"
            );
            let mut h = h.slice_mut(..rows * a.rank);
            let mut d = d.slice_mut(..rows * self.n);
            // The saved adapter uses PyTorch's default BF16 reduction.
            let blas = g.default_blas()?;
            dense(g, blas, input, &a.a, &mut h, (rows, self.k, a.rank))?;
            dense(g, blas, &h, &a.b, &mut d, (rows, a.rank, self.n))?;
            add(
                g,
                g.write(out),
                g.read_view(&d),
                (ptr::null(), ptr::null()),
                rows,
                self.n,
                0,
            )?;
        }
        Ok(())
    }
}

fn dense(
    g: &Gpu,
    blas: Ptr,
    a: &impl DevicePtr<u16>,
    w: &Words,
    out: &mut impl DevicePtrMut<u16>,
    (m, k, n): (usize, usize, usize),
) -> Result<()> {
    crate::native::spans((m, k, n), a.len(), w.len(), out.len())?;
    status(
        unsafe {
            ampweave_gemm(
                blas,
                g.read_view(a),
                g.read_view(w),
                g.write(out),
                m.try_into()?,
                k.try_into()?,
                n.try_into()?,
                0,
                1,
                0,
            )
        },
        "MiniMax H3 BF16 projection",
    )
}

pub(super) fn fused_linear_f32(
    g: &Gpu,
    (input, weights, bias, out): (Const, Const, Const, Ptr),
    workspace: &mut CudaSlice<u8>,
    (rows, width, columns): (usize, usize, usize),
) -> Result<()> {
    status(
        unsafe {
            ampweave_h3_fp32_linear(
                g.raw(),
                g.default_blas()?,
                input,
                weights,
                bias,
                out,
                g.write(workspace),
                workspace.len(),
                rows.try_into()?,
                width.try_into()?,
                columns.try_into()?,
            )
        },
        "MiniMax H3 FP32 linear with fused bias",
    )
}

enum AdaptiveWeights {
    Image(CudaSlice<f32>, CudaSlice<f32>),
    Video(Words, Words),
}

pub(super) struct Adaptive {
    weights: AdaptiveWeights,
    final_layer: bool,
}

impl Adaptive {
    pub(super) fn stage(
        g: &Gpu,
        pack: &P,
        root: &str,
        final_layer: bool,
        stage: &mut Stager<'_>,
    ) -> Result<Self> {
        let weight = format!("{root}.adaln_proj.linear.weight");
        let bias = format!("{root}.adaln_proj.linear.bias");
        let w = &pack.weights;
        let weights = match pack.mode {
            Mode::Image => {
                let widen = |name: &str| -> Result<CudaSlice<f32>> {
                    let words = w.read_u16(name)?;
                    let convert: fn(u16) -> f32 = match w.tensor(name)?.dtype {
                        Dtype::F16 => |x| bf16::from_f32(f16::from_bits(x).to_f32()).to_f32(),
                        Dtype::Bf16 => |x| bf16::from_bits(x).to_f32(),
                        _ => anyhow::bail!("invalid MiniMax H3 modulation precision"),
                    };
                    g.upload(&words.into_iter().map(convert).collect::<Vec<_>>())
                };
                AdaptiveWeights::Image(widen(&weight)?, widen(&bias)?)
            }
            Mode::Video => {
                AdaptiveWeights::Video(tensor(w, &weight, stage)?, tensor(w, &bias, stage)?)
            }
        };
        Ok(Self {
            weights,
            final_layer,
        })
    }

    pub(super) fn project(
        &self,
        g: &Gpu,
        time: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        workspace: &mut Option<CudaSlice<u8>>,
    ) -> Result<()> {
        let states = time.len() / P::TIME_DIM;
        let width = if self.final_layer { 2 * H } else { MOD };
        ensure!(
            out.len() >= states * width,
            "short MiniMax modulation workspace"
        );
        match &self.weights {
            AdaptiveWeights::Image(w, bias) => {
                if workspace.is_none() {
                    *workspace = Some(unsafe { g.overwritten(1 << 20)? });
                }
                fused_linear_f32(
                    g,
                    (g.read(time), g.read(w), g.read(bias), g.write(out)),
                    workspace
                        .as_mut()
                        .expect("modulation workspace initialized"),
                    (states, P::TIME_DIM, width),
                )
            }
            AdaptiveWeights::Video(w, bias) => status(
                unsafe {
                    ampweave_h3_adaptive(
                        g.raw(),
                        g.read(time),
                        g.read(w),
                        g.read(bias),
                        g.write(out),
                        states.try_into()?,
                        true,
                        self.final_layer,
                    )
                },
                "MiniMax H3 adaptive weights",
            ),
        }
    }
}

#[derive(Clone, Copy)]
pub enum BlockKind {
    Denoise(usize),
    Refine(usize),
}

pub struct DenoiserBlock {
    norm1: Words,
    norm2: Words,
    q_norm: Words,
    k_norm: Words,
    qkv: Projection,
    o: Projection,
    up: Projection,
    down: Projection,
    adaptive: Option<Adaptive>,
    int8_attention: bool,
    fused_swiglu: bool,
}

struct ProjectionScratch {
    convrot: convrot::Workspace,
    adapter: Option<(Words, Words)>,
}

pub struct DenoiserWorkspace {
    rows: usize,
    chunk: usize,
    q: Words,
    k: Words,
    v: Words,
    norm: Words,
    proj: Words,
    attention: Words,
    gate: Words,
    update: Words,
    modulation: CudaSlice<f32>,
    adaptive_work: Option<CudaSlice<u8>>,
    projection: ProjectionScratch,
    flash: Option<Flash>,
    int8_attention: Option<int8_attention::Workspace>,
}

enum Flash {
    Plain(CudaSlice<f32>),
    Pika(reference_flash::Grouped),
}

impl DenoiserWorkspace {
    /// Large buffers hold only Q, K and V; the other stages reuse row tiles.
    pub fn new(
        g: &Gpu,
        rows: usize,
        projection_rows: usize,
        time_states: usize,
        adapter_rank: usize,
    ) -> Result<Self> {
        let chunk = rows.min(projection_rows);
        let columns = (INNER * 3).max(MLP * 2);
        ensure!(
            valid_rows(rows)
                && chunk > 0
                && chunk <= i32::MAX as usize / columns
                && time_states <= u16::MAX as usize
                && adapter_rank <= 4096,
            "invalid MiniMax H3 workspace dimensions"
        );
        unsafe {
            Ok(Self {
                rows,
                chunk,
                q: g.overwritten(rows * INNER)?,
                k: g.overwritten(rows * INNER)?,
                v: g.overwritten(rows * INNER)?,
                norm: g.overwritten(chunk * H)?,
                proj: g.overwritten(chunk * columns)?,
                attention: g.overwritten(chunk * INNER)?,
                gate: g.overwritten(chunk * MLP)?,
                update: g.overwritten(chunk * H)?,
                modulation: g.overwritten(time_states.max(1) * MOD)?,
                adaptive_work: None,
                projection: ProjectionScratch {
                    convrot: convrot::Workspace::new::<u16>(g, chunk, MLP, columns)?,
                    adapter: if adapter_rank > 0 {
                        Some((
                            g.overwritten(chunk * adapter_rank)?,
                            g.overwritten(chunk * columns)?,
                        ))
                    } else {
                        None
                    },
                },
                flash: if rows <= 65536 && g.reference_image_attention {
                    if adapter_rank > 0 {
                        Some(Flash::Pika(reference_flash::Grouped::new(
                            g,
                            rows,
                            chunk,
                            P::HEADS,
                            PIKA_HEAD_GROUP,
                        )?))
                    } else {
                        reference_flash::workspace(g, chunk, P::HEADS)?.map(Flash::Plain)
                    }
                } else {
                    None
                },
                int8_attention: None,
            })
        }
    }
}

fn normalize(
    g: &Gpu,
    input: Const,
    gamma: &Words,
    (m, map): (Const, Const),
    output: Ptr,
    rows: usize,
    stage: i32,
) -> Result<()> {
    status(
        unsafe {
            ampweave_h3_normalize(
                g.raw(),
                input,
                g.read_view(gamma),
                m,
                map,
                output,
                rows.try_into()?,
                stage,
            )
        },
        "MiniMax H3 normalization and modulation",
    )
}

fn add(
    g: &Gpu,
    state: Ptr,
    update: Const,
    (m, map): (Const, Const),
    rows: usize,
    width: usize,
    stage: i32,
) -> Result<()> {
    status(
        unsafe {
            ampweave_h3_add(
                g.raw(),
                state,
                update,
                m,
                map,
                rows.try_into()?,
                width.try_into()?,
                stage,
            )
        },
        "MiniMax H3 residual",
    )
}

impl DenoiserBlock {
    pub fn load(
        g: &Gpu,
        pack: &P,
        kind: BlockKind,
        adapter: Option<&WeightArchive>,
    ) -> Result<Self> {
        Self::stage(g, pack, kind, adapter, &mut Stager::new(g)?)
    }

    fn stage(
        g: &Gpu,
        pack: &P,
        kind: BlockKind,
        adapter: Option<&WeightArchive>,
        stage: &mut Stager<'_>,
    ) -> Result<Self> {
        let (root, packed) = match kind {
            BlockKind::Denoise(i) if i < P::LAYERS => (format!("blocks.{i}"), true),
            BlockKind::Refine(i) if i < P::REFINERS => (format!("token_refiner.blocks.{i}"), false),
            _ => anyhow::bail!("invalid MiniMax H3 block index"),
        };
        let w = &pack.weights;
        let key = format!("{root}.attn.comfy_attention.config");
        let int8_attention = if let Some(t) = w.tensors.get(&key) {
            ensure!(
                packed && t.dtype == Dtype::U8 && t.byte_len() <= 4096,
                "invalid MiniMax H3 attention descriptor"
            );
            let config: serde_json::Value = serde_json::from_slice(&w.read(&key)?)?;
            ensure!(
                config == serde_json::json!([{"attention": "comfy_kitchen_int8"}]),
                "unsupported MiniMax H3 attention descriptor"
            );
            int8_attention::require()?;
            true
        } else {
            false
        };
        let norm1 = tensor(w, &format!("{root}.norm1.weight"), stage)?;
        let norm2 = tensor(w, &format!("{root}.norm2.weight"), stage)?;
        let q_norm = tensor(w, &format!("{root}.attn.q_norm.weight"), stage)?;
        let k_norm = tensor(w, &format!("{root}.attn.k_norm.weight"), stage)?;
        let adaptive = if packed {
            Some(Adaptive::stage(g, pack, &root, false, stage)?)
        } else {
            None
        };
        let mut matrix = |name: &str, k, n| {
            Projection::load(
                g,
                w,
                adapter,
                &format!("{root}.{name}"),
                (k, n),
                packed,
                stage,
            )
        };
        Ok(Self {
            norm1,
            norm2,
            q_norm,
            k_norm,
            adaptive,
            qkv: matrix("attn.qkv_proj", H, 3 * INNER)?,
            o: matrix("attn.out_proj", INNER, H)?,
            up: matrix("mlp.fc1", H, 2 * MLP)?,
            down: matrix("mlp.fc2", MLP, H)?,
            int8_attention,
            fused_swiglu: packed && adapter.is_none(),
        })
    }

    pub fn forward(
        &self,
        g: &Gpu,
        state: &mut Words,
        condition: Option<&DenoiseCondition>,
        w: &mut DenoiserWorkspace,
    ) -> Result<()> {
        self.observe(g, state, condition, w, |_, _, _| Ok(()))
    }

    #[doc(hidden)]
    pub fn observe(
        &self,
        g: &Gpu,
        state: &mut Words,
        condition: Option<&DenoiseCondition>,
        w: &mut DenoiserWorkspace,
        mut observe: impl FnMut(&'static str, usize, CudaView<'_, u16>) -> Result<()>,
    ) -> Result<()> {
        self.replay(g, state, condition, w, |stage, row, view| {
            observe(stage, row, view.as_view())
        })
    }

    /// Numeric parity harness: observe and optionally restore an intermediate.
    #[doc(hidden)]
    pub fn replay(
        &self,
        g: &Gpu,
        state: &mut Words,
        condition: Option<&DenoiseCondition>,
        w: &mut DenoiserWorkspace,
        mut observe: impl FnMut(&'static str, usize, CudaViewMut<'_, u16>) -> Result<()>,
    ) -> Result<()> {
        let rows = w.rows;
        ensure!(
            state.len() == rows * H,
            "wrong MiniMax H3 hidden-state span"
        );
        let (rotary, map, modulate) = match (&self.adaptive, condition) {
            (Some(a), Some(c)) if c.map.len() == rows => {
                a.project(g, &c.time, &mut w.modulation, &mut w.adaptive_work)?;
                (
                    g.read_view(&c.rotary),
                    g.read_view(&c.map),
                    g.read_view(&w.modulation),
                )
            }
            (None, None) => (ptr::null(), ptr::null(), ptr::null()),
            _ => anyhow::bail!("wrong MiniMax H3 block conditioning"),
        };
        let stream = g.raw();
        let map_at = |first: usize| map.wrapping_byte_add(first * size_of::<i32>());
        let rot_at = |first: usize| {
            if rotary.is_null() {
                rotary
            } else {
                rotary.wrapping_byte_add(first * ROT * 2)
            }
        };
        let chunk = w.chunk;
        // Every key and value sees the unmodified state before any query chunk
        // updates its residual. The second pass needs only per-row scratch.
        for start in (0..rows).step_by(chunk) {
            let stop = rows.min(start + chunk);
            let count = stop - start;
            let input = state.slice(start * H..stop * H);
            let mut norm = w.norm.slice_mut(..count * H);
            normalize(
                g,
                g.read_view(&input),
                &self.norm1,
                (modulate, map_at(start)),
                g.write(&mut norm),
                count,
                0,
            )?;
            observe("attn_norm", start, w.norm.slice_mut(..count * H))?;
            let mut proj = w.proj.slice_mut(..count * 3 * INNER);
            self.qkv.forward(
                g,
                &w.norm.slice(..count * H),
                &mut proj,
                count,
                &mut w.projection,
            )?;
            observe("qkv", start, w.proj.slice_mut(..count * 3 * INNER))?;
            let offset = start * INNER * 2;
            status(
                unsafe {
                    ampweave_h3_pack(
                        stream,
                        g.read_view(&w.proj),
                        g.read_view(&self.q_norm),
                        g.read_view(&self.k_norm),
                        rot_at(start),
                        g.write(&mut w.q).wrapping_byte_add(offset),
                        g.write(&mut w.k).wrapping_byte_add(offset),
                        g.write(&mut w.v).wrapping_byte_add(offset),
                        count.try_into()?,
                    )
                },
                "MiniMax H3 attention heads",
            )?;
            observe("query", start, w.q.slice_mut(start * INNER..stop * INNER))?;
            observe("key", start, w.k.slice_mut(start * INNER..stop * INNER))?;
            observe("value", start, w.v.slice_mut(start * INNER..stop * INNER))?;
        }
        if self.int8_attention {
            if w.int8_attention.is_none() {
                w.int8_attention = Some(int8_attention::Workspace::new(g, rows)?);
            }
            w.int8_attention
                .as_mut()
                .unwrap()
                .forward(g, &mut w.q, &w.k, &w.v, rows)?;
        }
        for start in (0..rows).step_by(chunk) {
            let stop = rows.min(start + chunk);
            let count = stop - start;
            let mut attended = if self.int8_attention {
                w.q.slice_mut(start * INNER..stop * INNER)
            } else {
                let q = g.read_view(&w.q.slice(start * INNER..stop * INNER));
                let k = g.read_view(&w.k);
                let v = g.read_view(&w.v);
                let out = g.write(&mut w.attention);
                match &mut w.flash {
                    Some(Flash::Pika(flash)) => flash.forward(g, (q, k, v, out), count, rows)?,
                    Some(Flash::Plain(lse)) => reference_flash::forward(
                        g,
                        (q, k, v, out),
                        ((count, rows), (P::HEADS, P::HEADS), (HEAD, HEAD)),
                        false,
                        lse,
                    )?,
                    None => status(
                        unsafe {
                            ampweave_dense_bf16_attention_128(
                                stream,
                                q,
                                k,
                                v,
                                out,
                                count.try_into()?,
                                rows.try_into()?,
                                P::HEADS as i32,
                            )
                        },
                        "MiniMax H3 bidirectional attention",
                    )?,
                }
                w.attention.slice_mut(..count * INNER)
            };
            observe("attended", start, attended.slice_mut(..))?;
            let mut branch = w.update.slice_mut(..count * H);
            self.o.forward(
                g,
                &attended.as_view(),
                &mut branch,
                count,
                &mut w.projection,
            )?;
            observe("attn_output", start, w.update.slice_mut(..count * H))?;
            let mut x = state.slice_mut(start * H..stop * H);
            let m = (modulate, map_at(start));
            add(g, g.write(&mut x), g.read_view(&w.update), m, count, H, 0)?;
            observe("residual", start, x.slice_mut(..))?;
            let mut norm = w.norm.slice_mut(..count * H);
            normalize(
                g,
                g.read_view(&x),
                &self.norm2,
                m,
                g.write(&mut norm),
                count,
                1,
            )?;
            observe("mlp_norm", start, w.norm.slice_mut(..count * H))?;
            let mut proj = w.proj.slice_mut(..count * 2 * MLP);
            self.up.forward(
                g,
                &w.norm.slice(..count * H),
                &mut proj,
                count,
                &mut w.projection,
            )?;
            observe("mlp_up", start, w.proj.slice_mut(..count * 2 * MLP))?;
            let mut branch = w.update.slice_mut(..count * H);
            if self.fused_swiglu {
                let Base::Packed(m) = &self.down.base else {
                    anyhow::bail!("MiniMax H3 fused SwiGLU requires a ConvRot projection");
                };
                // Quantize from FP32 rotation, before rounding the activated row.
                m.forward_swiglu_into(
                    g,
                    &w.proj.slice(..count * 2 * MLP),
                    count,
                    &mut branch,
                    &mut w.projection.convrot,
                )?;
            } else {
                status(
                    unsafe {
                        ampweave_h3_swiglu(
                            stream,
                            g.read_view(&w.proj),
                            g.write(&mut w.gate),
                            count.try_into()?,
                        )
                    },
                    "MiniMax H3 SwiGLU",
                )?;
                observe("gate", start, w.gate.slice_mut(..count * MLP))?;
                self.down.forward(
                    g,
                    &w.gate.slice(..count * MLP),
                    &mut branch,
                    count,
                    &mut w.projection,
                )?;
            }
            observe("mlp_output", start, w.update.slice_mut(..count * H))?;
            add(g, g.write(&mut x), g.read_view(&w.update), m, count, H, 1)?;
            observe("state", start, x.slice_mut(..))?;
        }
        Ok(())
    }
}
