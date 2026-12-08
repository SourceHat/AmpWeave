use super::{DenoiserAttention, Phase, project_rows};
use crate::native::{Const, Gpu, Ptr, inkling::loader::Stager, status};
use ampweave_core::{
    model::{Dtype, WeightArchive},
    qwen_image::Transformer,
};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;

type Words = CudaSlice<u16>;

unsafe extern "C" {
    fn ampweave_qwen_image_layer_scale(
        stream: Ptr,
        x: Const,
        modulation: Const,
        out: Ptr,
        rows: i32,
        width: i32,
        prefix: i32,
        stage: i32,
        eps: f32,
    ) -> i32;
    fn ampweave_qwen_image_norm_rotate(
        stream: Ptr,
        x: Ptr,
        weights: Const,
        rotary: Const,
        rows: i32,
        heads: i32,
        eps: f32,
    ) -> i32;
    fn ampweave_qwen_image_residual(
        stream: Ptr,
        x: Ptr,
        update: Const,
        modulation: Const,
        rows: i32,
        width: i32,
        prefix: i32,
        stage: i32,
    ) -> i32;
    fn ampweave_qwen_image_swiglu(stream: Ptr, gate: Const, value: Ptr, count: i32) -> i32;
}

pub struct DenoiserBlock {
    width: usize,
    heads: usize,
    mlp: usize,
    eps: f32,
    q: Words,
    k: Words,
    v: Words,
    o: Words,
    q_norm: Words,
    k_norm: Words,
    gate: Words,
    up: Words,
    down: Words,
}

pub(super) struct PrefixKv {
    key: Words,
    value: Words,
}

pub(super) enum CacheAction<'a> {
    None,
    Save(&'a mut Option<PrefixKv>),
    Reuse(Option<&'a PrefixKv>),
}

fn copy_prefix(gpu: &Gpu, source: &Words, words: usize) -> Result<Words> {
    let mut saved = unsafe { gpu.overwritten(words)? };
    gpu.stream.memcpy_dtod(&source.slice(..words), &mut saved)?;
    Ok(saved)
}

fn join_prefix(gpu: &Gpu, prefix: &Words, tail: &Words) -> Result<Words> {
    let at = prefix.len();
    let mut out = unsafe { gpu.overwritten(at + tail.len())? };
    gpu.stream.memcpy_dtod(prefix, &mut out.slice_mut(..at))?;
    gpu.stream.memcpy_dtod(tail, &mut out.slice_mut(at..))?;
    Ok(out)
}

impl DenoiserBlock {
    pub fn load(
        gpu: &Gpu,
        archive: &WeightArchive,
        config: &Transformer,
        layer: usize,
    ) -> Result<Self> {
        let heads = config.num_attention_heads;
        let dim = config.attention_head_dim;
        ensure!(
            cfg!(target_endian = "little")
                && layer < config.num_layers
                && dim == 128
                && (1..=64).contains(&heads)
                && (1..=16).contains(&config.mlp_ratio)
                && config.eps.is_finite()
                && config.eps > 0.
                && config.causal_condition,
            "unsupported Qwen Image block geometry"
        );
        let width = heads * dim;
        let mlp = width * config.mlp_ratio;
        let mut stager = Stager::new(gpu)?;
        let mut upload = |suffix: &str, shape: &[usize]| {
            let name = format!("transformer_blocks.{layer}.{suffix}");
            archive.require(&name, Dtype::Bf16, shape)?;
            let mut reader = archive.open_tensor(&name)?;
            stager.upload(&mut reader, shape.iter().product::<usize>() * 2, |_| Ok(()))
        };
        let matrix = [width, width];
        Ok(Self {
            width,
            heads,
            mlp,
            eps: config.eps,
            q: upload("attn.to_q.weight", &matrix)?,
            k: upload("attn.to_k.weight", &matrix)?,
            v: upload("attn.to_v.weight", &matrix)?,
            o: upload("attn.to_out.0.weight", &matrix)?,
            q_norm: upload("attn.norm_q.weight", &[dim])?,
            k_norm: upload("attn.norm_k.weight", &[dim])?,
            gate: upload("img_mlp.gate_layer.weight", &[mlp, width])?,
            up: upload("img_mlp.proj.weight", &[mlp, width])?,
            down: upload("img_mlp.out.weight", &[width, mlp])?,
        })
    }

    /// Run the first diffusion step in place. Modulation contains the sampled
    /// timestep row and the timestep-zero row, in that order; each has four
    /// contiguous vectors (attention scale/gate, MLP scale/gate).
    pub fn forward_joint(
        &self,
        gpu: &Gpu,
        plan: &DenoiserAttention,
        hidden: &mut Words,
        modulation: &Words,
        rotary: &CudaSlice<f32>,
    ) -> Result<()> {
        self.observe_joint(gpu, plan, hidden, modulation, rotary, |_, _| Ok(()))
    }

    #[doc(hidden)]
    pub fn observe_joint(
        &self,
        gpu: &Gpu,
        plan: &DenoiserAttention,
        hidden: &mut Words,
        modulation: &Words,
        rotary: &CudaSlice<f32>,
        observe: impl FnMut(&'static str, &Words) -> Result<()>,
    ) -> Result<()> {
        self.run(
            gpu,
            plan,
            hidden,
            modulation,
            rotary,
            CacheAction::None,
            observe,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run(
        &self,
        gpu: &Gpu,
        plan: &DenoiserAttention,
        hidden: &mut Words,
        modulation: &Words,
        rotary: &CudaSlice<f32>,
        cache: CacheAction<'_>,
        mut observe: impl FnMut(&'static str, &Words) -> Result<()>,
    ) -> Result<()> {
        let target = plan.layout().target();
        let joint = plan.layout().rows().len();
        let from_cache = matches!(&cache, CacheAction::Reuse(_));
        let rows = if from_cache { target.len() } else { joint };
        let prefix = if from_cache { 0 } else { target.start as i32 };
        let offset = if from_cache {
            target.start * 128 * size_of::<f32>()
        } else {
            0
        };
        let width = self.width;
        ensure!(
            plan.heads == self.heads
                && hidden.len() == rows * width
                && modulation.len() == (if from_cache { 4 } else { 8 }) * width
                && rotary.len() == joint * 128,
            "invalid Qwen Image block input"
        );
        let scaled = |input: &Words, stage| -> Result<Words> {
            let mut out = unsafe { gpu.overwritten(input.len())? };
            status(
                unsafe {
                    ampweave_qwen_image_layer_scale(
                        gpu.raw(),
                        gpu.read(input),
                        gpu.read(modulation),
                        gpu.write(&mut out),
                        rows as i32,
                        width as i32,
                        prefix,
                        stage,
                        self.eps,
                    )
                },
                "Qwen Image adaptive norm",
            )?;
            Ok(out)
        };
        // Match the reference GEMM shape for the joint denoising pass.
        // The cached pass has only target rows in either implementation.
        let split = if gpu.reference_image_attention {
            0
        } else {
            prefix as usize
        };
        let project = |input: &Words, weight: &Words, k, n| {
            project_rows(gpu, input, weight, (rows, k, n), split)
        };
        let residual = |input: &mut Words, update: &Words, stage| {
            status(
                unsafe {
                    ampweave_qwen_image_residual(
                        gpu.raw(),
                        gpu.write(input),
                        gpu.read(update),
                        gpu.read(modulation),
                        rows as i32,
                        width as i32,
                        prefix,
                        stage,
                    )
                },
                "Qwen Image gated residual",
            )
        };

        {
            let norm = scaled(hidden, 0)?;
            let mut q = project(&norm, &self.q, width, width)?;
            let mut k = project(&norm, &self.k, width, width)?;
            let v = project(&norm, &self.v, width, width)?;
            observe("attn_norm", &norm)?;
            observe("q_linear", &q)?;
            observe("k_linear", &k)?;
            observe("v_linear", &v)?;
            for (x, weight) in [(&mut q, &self.q_norm), (&mut k, &self.k_norm)] {
                status(
                    unsafe {
                        ampweave_qwen_image_norm_rotate(
                            gpu.raw(),
                            gpu.write(x),
                            gpu.read(weight),
                            gpu.read(rotary).wrapping_byte_add(offset),
                            rows as i32,
                            self.heads as i32,
                            self.eps,
                        )
                    },
                    "Qwen Image Q/K norm and rotary",
                )?;
            }
            let prefix_words = target.start * width;
            let merged = match cache {
                CacheAction::Save(to) if prefix_words != 0 => {
                    *to = Some(PrefixKv {
                        key: copy_prefix(gpu, &k, prefix_words)?,
                        value: copy_prefix(gpu, &v, prefix_words)?,
                    });
                    None
                }
                CacheAction::Reuse(Some(saved)) => {
                    ensure!(
                        saved.key.len() == prefix_words && saved.value.len() == prefix_words,
                        "Qwen Image cached prefix does not match the layout"
                    );
                    Some((
                        join_prefix(gpu, &saved.key, &k)?,
                        join_prefix(gpu, &saved.value, &v)?,
                    ))
                }
                CacheAction::Reuse(None) => {
                    ensure!(prefix_words == 0, "Qwen Image cached prefix is missing");
                    None
                }
                _ => None,
            };
            let (keys, values) = merged
                .as_ref()
                .map_or((&k, &v), |(key, value)| (key, value));
            let mut out = unsafe { gpu.overwritten(rows * width)? };
            plan.forward(
                gpu,
                &q,
                keys,
                values,
                &mut out,
                if from_cache {
                    Phase::TargetOnly
                } else {
                    Phase::Joint
                },
            )?;
            observe("q", &q)?;
            observe("k", &k)?;
            observe("attention", &out)?;
            let update = project(&out, &self.o, width, width)?;
            observe("attn_update", &update)?;
            residual(hidden, &update, 0)?;
            observe("attention_residual", hidden)?;
        }

        let norm = scaled(hidden, 1)?;
        let gate = project(&norm, &self.gate, width, self.mlp)?;
        let mut up = project(&norm, &self.up, width, self.mlp)?;
        observe("mlp_norm", &norm)?;
        observe("gate", &gate)?;
        observe("up", &up)?;
        status(
            unsafe {
                ampweave_qwen_image_swiglu(
                    gpu.raw(),
                    gpu.read(&gate),
                    gpu.write(&mut up),
                    up.len().try_into()?,
                )
            },
            "Qwen Image SwiGLU",
        )?;
        observe("activated", &up)?;
        residual(hidden, &project(&up, &self.down, self.mlp, width)?, 1)
    }
}
