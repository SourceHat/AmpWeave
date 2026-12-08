//! Qwen3-VL conditioning with BF16 or original ConvRot projections.
use super::{Const, Gpu, Ptr, convrot, inkling::loader::Stager, reference_flash, status};
use ampweave_core::{
    model::{Dtype, WeightArchive},
    qwen3vl::TextLayout,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use serde::Deserialize;
use std::path::Path;

mod vision;
pub use vision::{VisionEncoder, VisionOutput};

type Plane<T = u16> = CudaSlice<T>;
const HEAD: usize = TextLayout::HEAD;

unsafe extern "C" {
    fn ampweave_qwen3vl_norm_rope(
        stream: Ptr,
        hidden: Ptr,
        gamma: Const,
        positions: Const,
        rows: i32,
        heads: i32,
        epsilon: f32,
        theta: f32,
        h_sections: i32,
        w_sections: i32,
    ) -> i32;
    fn ampweave_qwen3vl_attention(
        stream: Ptr,
        query: Const,
        key: Const,
        value: Const,
        out: Ptr,
        rows: i32,
        heads: i32,
        kv_heads: i32,
    ) -> i32;
    fn ampweave_qwen3vl_precise_attention(
        stream: Ptr,
        query: Const,
        key: Const,
        value: Const,
        out: Ptr,
        rows: i32,
        heads: i32,
        kv_heads: i32,
        head_width: i32,
        causal: i32,
    ) -> i32;
    fn ampweave_qwen3vl_insert(
        stream: Ptr,
        state: Ptr,
        source: Const,
        row_ids: Const,
        count: i32,
        width: i32,
        add: i32,
    ) -> i32;
    fn ampweave_h3_gather_int8_embedding(
        stream: Ptr,
        ids: Const,
        weights: Const,
        out: Ptr,
        rows: i32,
        width: i32,
        scale: f32,
        fp32: bool,
    ) -> i32;
    fn ampweave_qwen3vl_gather_f32(
        stream: Ptr,
        ids: Const,
        weights: Const,
        out: Ptr,
        rows: i32,
        width: i32,
    ) -> i32;
    fn ampweave_qwen3vl_norm_f32(
        stream: Ptr,
        x: Const,
        weight: Const,
        out: Ptr,
        rows: i32,
        width: i32,
        eps: f32,
    ) -> i32;
    fn ampweave_qwen3vl_norm_rope_f32(
        stream: Ptr,
        hidden: Ptr,
        gamma: Const,
        positions: Const,
        rows: i32,
        heads: i32,
        epsilon: f32,
        theta: f32,
        h_sections: i32,
        w_sections: i32,
    ) -> i32;
    fn ampweave_qwen3vl_precise_attention_f32(
        stream: Ptr,
        query: Const,
        key: Const,
        value: Const,
        out: Ptr,
        rows: i32,
        heads: i32,
        kv_heads: i32,
        head_width: i32,
        causal: i32,
    ) -> i32;
    fn ampweave_qwen3vl_insert_f32(
        stream: Ptr,
        state: Ptr,
        source: Const,
        row_ids: Const,
        count: i32,
        width: i32,
        add: i32,
    ) -> i32;
    fn ampweave_qwen3vl_elementwise_f32(
        stream: Ptr,
        a: Ptr,
        b: Const,
        count: usize,
        silu: i32,
    ) -> i32;
}

enum Projections<const N: usize> {
    Bf16([Plane; N]),
    ConvRot([convrot::Matrix; N]),
}

impl<const N: usize> Projections<N> {
    fn load(
        gpu: &Gpu,
        archive: &WeightArchive,
        stager: &mut Stager<'_>,
        root: &str,
        layout: [(&str, usize, usize); N],
        packed: bool,
    ) -> Result<Self> {
        if packed {
            let values = layout.map(|(key, n, k)| {
                let name = format!("{root}.{key}");
                archive.require(&format!("{name}.weight"), Dtype::I8, &[n, k])?;
                convrot::Matrix::load_staged(gpu, archive, &name, stager)
            });
            Ok(Self::ConvRot(try_array(values)?))
        } else {
            let values = layout
                .map(|(key, n, k)| load(archive, stager, &format!("{root}.{key}.weight"), &[n, k]));
            Ok(Self::Bf16(try_array(values)?))
        }
    }

    fn forward<T: convrot::Activation>(
        &self,
        gpu: &Gpu,
        input: &Plane<T>,
        outputs: [&mut Plane<T>; N],
        rows: usize,
        work: Option<&mut convrot::Workspace>,
    ) -> Result<()> {
        match self {
            Self::Bf16(weights) => {
                ensure!(
                    !T::FP32,
                    "FP32 Qwen3-VL currently requires packed projections"
                );
                for (weight, out) in weights.iter().zip(outputs) {
                    let (k, n) = (input.len() / rows, out.len() / rows);
                    super::spans((rows, k, n), input.len(), weight.len(), out.len())?;
                    status(
                        unsafe {
                            super::ampweave_gemm(
                                gpu.blas,
                                gpu.read(input),
                                gpu.read(weight),
                                gpu.write(out),
                                rows.try_into()?,
                                k.try_into()?,
                                n.try_into()?,
                                0,
                                1,
                                0,
                            )
                        },
                        "Qwen3-VL BF16 projection",
                    )?;
                }
                Ok(())
            }
            Self::ConvRot(weights) => convrot::Matrix::forward_into(
                gpu,
                input,
                rows,
                weights.each_ref(),
                outputs,
                work.context("missing ConvRot encoder workspace")?,
            ),
        }
    }
}

fn try_array<T, const N: usize>(values: [Result<T>; N]) -> Result<[T; N]> {
    values
        .into_iter()
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .ok()
        .context("incorrect projection count")
}

enum Embeddings {
    Bf16(Plane),
    Int8 { weights: CudaSlice<i8>, scale: f32 },
}

impl Embeddings {
    fn load(
        archive: &WeightArchive,
        stager: &mut Stager<'_>,
        layout: &TextLayout,
        root: &str,
        packed: bool,
    ) -> Result<Self> {
        let name = format!("{root}.embed_tokens");
        let key = format!("{name}.weight");
        let dims = [layout.vocab, layout.hidden];
        if archive.tensor(&key)?.dtype == Dtype::Bf16 {
            return Ok(Self::Bf16(load(archive, stager, &key, &dims)?));
        }
        ensure!(packed, "unexpected packed Qwen3-VL token embedding");
        archive.require(&key, Dtype::I8, &dims)?;
        #[derive(Deserialize)]
        struct Tag {
            format: String,
            #[serde(default)]
            convrot: bool,
        }
        let tag = format!("{name}.comfy_quant");
        let tensor = archive.tensor(&tag)?;
        ensure!(
            tensor.dtype == Dtype::U8 && tensor.byte_len() <= 4096,
            "invalid INT8 embedding tag"
        );
        let tag: Tag = serde_json::from_slice(&archive.read(&tag)?)?;
        ensure!(
            tag.format == "int8_tensorwise" && !tag.convrot,
            "unsupported INT8 embedding layout"
        );
        let scale = format!("{name}.weight_scale");
        archive.require(&scale, Dtype::F32, &[])?;
        let scale = f32::from_le_bytes(
            archive
                .read(&scale)?
                .try_into()
                .ok()
                .context("invalid INT8 embedding scale")?,
        );
        ensure!(
            scale.is_finite() && scale > 0.,
            "invalid INT8 embedding scale"
        );
        let weights = stager.upload(&mut archive.open_tensor(&key)?, dims[0] * dims[1], |_| {
            Ok(())
        })?;
        Ok(Self::Int8 { weights, scale })
    }

    fn gather<T: convrot::Activation>(
        &self,
        g: &Gpu,
        ids: &[i32],
        out: &mut Plane<T>,
        layout: &TextLayout,
    ) -> Result<()> {
        ensure!(
            ids.iter()
                .all(|&id| id >= 0 && (id as usize) < layout.vocab)
                && ids.len().checked_mul(layout.hidden) == Some(out.len()),
            "invalid Qwen3-VL embedding indices or output"
        );
        let device_ids = g.upload(ids)?;
        let (rows, width) = (ids.len().try_into()?, layout.hidden.try_into()?);
        status(
            unsafe {
                match self {
                    Self::Bf16(weights) if T::FP32 => ampweave_qwen3vl_gather_f32(
                        g.raw(),
                        g.read(&device_ids),
                        g.read(weights),
                        g.write(out),
                        rows,
                        width,
                    ),
                    Self::Bf16(weights) => super::ampweave_gather(
                        g.raw(),
                        g.read(&device_ids).cast(),
                        g.read(weights).cast(),
                        g.write(out).cast(),
                        rows,
                        width,
                    ),
                    Self::Int8 { weights, scale } => ampweave_h3_gather_int8_embedding(
                        g.raw(),
                        g.read(&device_ids),
                        g.read(weights),
                        g.write(out),
                        rows,
                        width,
                        *scale,
                        T::FP32,
                    ),
                }
            },
            "Qwen3-VL token embedding",
        )
    }
}

struct Layer {
    input_norm: Plane,
    q_norm: Plane,
    k_norm: Plane,
    qkv: Projections<3>,
    o: Projections<1>,
    post_norm: Plane,
    gate_up: Projections<2>,
    down: Projections<1>,
}

struct Scratch<T> {
    norm: Plane<T>,
    q: Plane<T>,
    k: Plane<T>,
    v: Plane<T>,
    attention: Plane<T>,
    branch: Plane<T>,
    gate: Plane<T>,
    up: Plane<T>,
}

pub struct TextEncoder {
    layout: TextLayout,
    embeddings: Embeddings,
    layers: Vec<Layer>,
    packed: bool,
    precise_attention: bool,
    reference_f32_weights: bool,
}

/// Device-resident features from the vision tower, in prompt order.
pub struct VisualFeatures<'a, T = u16> {
    pub rows: &'a [i32],
    pub initial: &'a Plane<T>,
    pub deepstack: &'a [Plane<T>],
}

fn load(
    archive: &WeightArchive,
    stager: &mut Stager<'_>,
    key: &str,
    shape: &[usize],
) -> Result<Plane> {
    archive.require(key, Dtype::Bf16, shape)?;
    let mut file = archive.open_tensor(key)?;
    stager.upload(
        &mut file,
        archive.tensor(key)?.byte_len().try_into()?,
        |_| Ok(()),
    )
}

fn rms_norm<T: convrot::Activation>(
    g: &Gpu,
    input: &Plane<T>,
    weights: &Plane,
    out: &mut Plane<T>,
    rows: usize,
    eps: f32,
) -> Result<()> {
    let (x, w, y) = (g.read(input), g.read(weights), g.write(out));
    let (rows, width) = (rows.try_into()?, weights.len().try_into()?);
    status(
        unsafe {
            if T::FP32 {
                ampweave_qwen3vl_norm_f32(g.raw(), x, w, y, rows, width, eps)
            } else {
                super::ampweave_norm(g.raw(), x.cast(), w.cast(), y.cast(), rows, width, eps, 0)
            }
        },
        "Qwen3-VL RMSNorm",
    )
}

fn update<T: convrot::Activation>(
    g: &Gpu,
    x: &mut Plane<T>,
    branch: &Plane<T>,
    silu: bool,
) -> Result<()> {
    let count = x.len();
    let (x, branch) = (g.write(x), g.read(branch));
    status(
        unsafe {
            if T::FP32 {
                ampweave_qwen3vl_elementwise_f32(g.raw(), x, branch, count, silu.into())
            } else {
                super::ampweave_elementwise(g.raw(), x.cast(), branch.cast(), count, silu.into(), 0)
            }
        },
        "Qwen3-VL residual or gate",
    )
}

impl TextEncoder {
    pub fn load(gpu: &Gpu, model: &Path) -> Result<Self> {
        Self::from_archive(
            gpu,
            &WeightArchive::open(model)?,
            TextLayout::open(model)?,
            TextLayout::PREFIX,
            false,
        )
    }

    pub fn load_minimax_h3(gpu: &Gpu, archive: &WeightArchive) -> Result<Self> {
        Self::from_archive(gpu, archive, TextLayout::minimax_h3(), "model", true)
    }

    fn from_archive(
        gpu: &Gpu,
        a: &WeightArchive,
        l: TextLayout,
        root: &str,
        packed: bool,
    ) -> Result<Self> {
        ensure!(
            cfg!(target_endian = "little"),
            "Qwen3-VL loader requires little endian"
        );
        let mut stager = Stager::new(gpu)?;
        let embeddings = Embeddings::load(a, &mut stager, &l, root, packed)?;
        let (h, i) = (l.hidden, l.intermediate);
        let q = l.heads * HEAD;
        let kv = l.kv_heads * HEAD;
        let mut layers = Vec::with_capacity(l.layers);
        for n in 0..l.layers {
            let prefix = format!("{root}.layers.{n}");
            let mut get = |key: &str, shape: &[usize]| {
                load(a, &mut stager, &format!("{prefix}.{key}.weight"), shape)
            };
            let input_norm = get("input_layernorm", &[h])?;
            let q_norm = get("self_attn.q_norm", &[HEAD])?;
            let k_norm = get("self_attn.k_norm", &[HEAD])?;
            let post_norm = get("post_attention_layernorm", &[h])?;
            layers.push(Layer {
                input_norm,
                q_norm,
                k_norm,
                post_norm,
                qkv: Projections::load(
                    gpu,
                    a,
                    &mut stager,
                    &prefix,
                    [
                        ("self_attn.q_proj", q, h),
                        ("self_attn.k_proj", kv, h),
                        ("self_attn.v_proj", kv, h),
                    ],
                    packed,
                )?,
                o: Projections::load(
                    gpu,
                    a,
                    &mut stager,
                    &prefix,
                    [("self_attn.o_proj", h, q)],
                    packed,
                )?,
                gate_up: Projections::load(
                    gpu,
                    a,
                    &mut stager,
                    &prefix,
                    [("mlp.gate_proj", i, h), ("mlp.up_proj", i, h)],
                    packed,
                )?,
                down: Projections::load(
                    gpu,
                    a,
                    &mut stager,
                    &prefix,
                    [("mlp.down_proj", h, i)],
                    packed,
                )?,
            });
        }
        drop(stager);
        Ok(Self {
            layout: l,
            embeddings,
            layers,
            packed,
            precise_attention: false,
            reference_f32_weights: false,
        })
    }

    #[doc(hidden)]
    pub fn use_precise_attention(&mut self, enabled: bool) {
        self.precise_attention = enabled;
    }

    #[doc(hidden)]
    pub fn use_reference_f32_weights(&mut self, enabled: bool) {
        self.reference_f32_weights = enabled;
    }

    pub fn layout(&self) -> &TextLayout {
        &self.layout
    }

    /// Return the last residual before the transformer's final RMSNorm,
    /// which is the representation the image denoiser was trained to read.
    pub fn encode(&self, gpu: &Gpu, tokens: &[i32], coordinates: &[[i32; 3]]) -> Result<Plane> {
        self.encode_with_vision(gpu, tokens, coordinates, None)
    }

    pub fn encode_with_vision(
        &self,
        gpu: &Gpu,
        tokens: &[i32],
        coordinates: &[[i32; 3]],
        visual: Option<VisualFeatures<'_>>,
    ) -> Result<Plane> {
        self.encode_observed(gpu, tokens, coordinates, visual, |_, _, _, _| Ok(()))
    }

    #[doc(hidden)]
    pub fn encode_observed(
        &self,
        gpu: &Gpu,
        tokens: &[i32],
        coordinates: &[[i32; 3]],
        visual: Option<VisualFeatures<'_>>,
        observe: impl FnMut(usize, &str, &Plane, usize) -> Result<()>,
    ) -> Result<Plane> {
        self.run(gpu, tokens, coordinates, visual, observe)
    }

    /// Retain FP32 conditioning activations with the original MiniMax INT8 weights.
    pub fn encode_f32(
        &self,
        gpu: &Gpu,
        tokens: &[i32],
        coordinates: &[[i32; 3]],
        visual: Option<VisualFeatures<'_, f32>>,
    ) -> Result<Plane<f32>> {
        self.encode_f32_observed(gpu, tokens, coordinates, visual, |_, _, _, _| Ok(()))
    }

    #[doc(hidden)]
    pub fn encode_f32_observed(
        &self,
        gpu: &Gpu,
        tokens: &[i32],
        coordinates: &[[i32; 3]],
        visual: Option<VisualFeatures<'_, f32>>,
        observe: impl FnMut(usize, &str, &Plane<f32>, usize) -> Result<()>,
    ) -> Result<Plane<f32>> {
        ensure!(
            self.packed,
            "FP32 Qwen3-VL requires a MiniMax H3 checkpoint"
        );
        self.run(gpu, tokens, coordinates, visual, observe)
    }

    fn run<T: convrot::Activation>(
        &self,
        gpu: &Gpu,
        tokens: &[i32],
        coordinates: &[[i32; 3]],
        visual: Option<VisualFeatures<'_, T>>,
        mut observe: impl FnMut(usize, &str, &Plane<T>, usize) -> Result<()>,
    ) -> Result<Plane<T>> {
        let l = &self.layout;
        let rows = tokens.len();
        ensure!(
            (1..=l.context.min(65536)).contains(&rows)
                && coordinates.len() == rows
                && coordinates
                    .iter()
                    .flatten()
                    .all(|&p| p >= 0 && (p as usize) < l.context),
            "invalid Qwen3-VL conditioning sequence"
        );
        let (h, m, q, kv) = (l.hidden, l.intermediate, l.heads * HEAD, l.kv_heads * HEAD);
        // Use one transient set across all decoder layers.
        let mut x = unsafe { gpu.overwritten(rows * h)? };
        let mut w = unsafe {
            Scratch {
                norm: gpu.overwritten(rows * h)?,
                q: gpu.overwritten(rows * q)?,
                k: gpu.overwritten(rows * kv)?,
                v: gpu.overwritten(rows * kv)?,
                attention: gpu.overwritten(rows * q)?,
                branch: gpu.overwritten(rows * h)?,
                gate: gpu.overwritten(rows * m)?,
                up: gpu.overwritten(rows * m)?,
            }
        };
        let pos = gpu.upload(coordinates.as_flattened())?;
        self.embeddings.gather(gpu, tokens, &mut x, l)?;
        let mut conditioner_bias = if T::FP32 {
            reference_flash::conditioner_f32_bias(gpu, rows)?
        } else {
            None
        };
        let largest = h.max(q).max(m);
        let mut convrot_work = self
            .packed
            .then(|| {
                if T::FP32 && self.reference_f32_weights {
                    convrot::Workspace::reference_f32(gpu, rows, h, largest)
                } else {
                    convrot::Workspace::new::<T>(gpu, rows, largest, largest)
                }
            })
            .transpose()?;
        let visual_ids = visual
            .as_ref()
            .map(|features| {
                let ids = features.rows;
                let elements = ids.len().checked_mul(h);
                ensure!(
                    !ids.is_empty()
                        && ids[0] >= 0
                        && (ids[ids.len() - 1] as usize) < rows
                        && ids.windows(2).all(|pair| pair[0] < pair[1])
                        && Some(features.initial.len()) == elements
                        && features.deepstack.len() <= l.layers
                        && features.deepstack.iter().all(|v| Some(v.len()) == elements),
                    "invalid Qwen3-VL visual feature rows"
                );
                gpu.upload(ids)
            })
            .transpose()?;
        let insert =
            |x: &mut Plane<T>, src: &Plane<T>, ids: &CudaSlice<i32>, add: bool| -> Result<()> {
                let kernel = if T::FP32 {
                    ampweave_qwen3vl_insert_f32
                } else {
                    ampweave_qwen3vl_insert
                };
                status(
                    unsafe {
                        kernel(
                            gpu.raw(),
                            gpu.write(x),
                            gpu.read(src),
                            gpu.read(ids),
                            ids.len().try_into()?,
                            h.try_into()?,
                            i32::from(add),
                        )
                    },
                    "Qwen3-VL vision feature insertion",
                )
            };
        if let Some((features, ids)) = visual.as_ref().zip(visual_ids.as_ref()) {
            insert(&mut x, features.initial, ids, false)?;
        }
        let norm_rope = |x: &mut Plane<T>, norms: &Plane, heads: usize| {
            let kernel = if T::FP32 {
                ampweave_qwen3vl_norm_rope_f32
            } else {
                ampweave_qwen3vl_norm_rope
            };
            status(
                unsafe {
                    kernel(
                        gpu.raw(),
                        gpu.write(x),
                        gpu.read(norms),
                        gpu.read(&pos),
                        rows as i32,
                        heads as i32,
                        l.norm_epsilon,
                        l.rope_theta,
                        l.rotary_sections[1] as i32,
                        l.rotary_sections[2] as i32,
                    )
                },
                "Qwen3-VL Q/K normalization and spatial rotary",
            )
        };
        let mut flash = if T::FP32 {
            None
        } else {
            reference_flash::workspace(gpu, rows, l.heads)?
        };
        for (layer_index, layer) in self.layers.iter().enumerate() {
            if layer_index == 0 {
                observe(layer_index, "input", &x, h)?;
            }
            rms_norm(
                gpu,
                &x,
                &layer.input_norm,
                &mut w.norm,
                rows,
                l.norm_epsilon,
            )?;
            if layer_index == 0 {
                observe(layer_index, "norm", &w.norm, h)?;
            }
            layer.qkv.forward(
                gpu,
                &w.norm,
                [&mut w.q, &mut w.k, &mut w.v],
                rows,
                convrot_work.as_mut(),
            )?;
            norm_rope(&mut w.q, &layer.q_norm, l.heads)?;
            norm_rope(&mut w.k, &layer.k_norm, l.kv_heads)?;
            if layer_index == 0 {
                observe(layer_index, "query", &w.q, q)?;
                observe(layer_index, "key", &w.k, kv)?;
                observe(layer_index, "value", &w.v, kv)?;
            }
            let (q_ptr, k, v, o) = (
                gpu.read(&w.q),
                gpu.read(&w.k),
                gpu.read(&w.v),
                gpu.write(&mut w.attention),
            );
            if let Some(bias) = &mut conditioner_bias {
                reference_flash::conditioner_f32(
                    gpu,
                    (q_ptr, k, v, o),
                    (rows, l.heads, l.kv_heads),
                    bias,
                )?;
            } else if let Some(lse) = &mut flash {
                reference_flash::forward(
                    gpu,
                    (q_ptr, k, v, o),
                    ((rows, rows), (l.heads, l.kv_heads), (HEAD, HEAD)),
                    true,
                    lse,
                )?;
            } else {
                status(
                    unsafe {
                        let s = gpu.raw();
                        let (n, h, kv) = (rows as i32, l.heads as i32, l.kv_heads as i32);
                        if T::FP32 {
                            ampweave_qwen3vl_precise_attention_f32(
                                s,
                                q_ptr,
                                k,
                                v,
                                o,
                                n,
                                h,
                                kv,
                                HEAD as i32,
                                1,
                            )
                        } else if self.precise_attention {
                            ampweave_qwen3vl_precise_attention(
                                s,
                                q_ptr,
                                k,
                                v,
                                o,
                                n,
                                h,
                                kv,
                                HEAD as i32,
                                1,
                            )
                        } else {
                            ampweave_qwen3vl_attention(s, q_ptr, k, v, o, n, h, kv)
                        }
                    },
                    "Qwen3-VL grouped causal attention",
                )?;
            }
            if layer_index == 0 {
                observe(layer_index, "attention", &w.attention, q)?;
            }
            layer.o.forward(
                gpu,
                &w.attention,
                [&mut w.branch],
                rows,
                convrot_work.as_mut(),
            )?;
            update(gpu, &mut x, &w.branch, false)?;
            rms_norm(gpu, &x, &layer.post_norm, &mut w.norm, rows, l.norm_epsilon)?;
            layer.gate_up.forward(
                gpu,
                &w.norm,
                [&mut w.gate, &mut w.up],
                rows,
                convrot_work.as_mut(),
            )?;
            update(gpu, &mut w.gate, &w.up, true)?;
            layer
                .down
                .forward(gpu, &w.gate, [&mut w.branch], rows, convrot_work.as_mut())?;
            update(gpu, &mut x, &w.branch, false)?;
            observe(layer_index, "layer", &x, h)?;
            if let Some((features, ids)) = visual.as_ref().zip(visual_ids.as_ref())
                && let Some(src) = features.deepstack.get(layer_index)
            {
                insert(&mut x, src, ids, true)?;
            }
        }
        Ok(x)
    }
}
