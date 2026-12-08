//! Gemma4 text conditioning, keeping the residual stream in FP32.
use super::{Const, Gpu, Ptr, status};
use crate::native::{convrot, inkling::loader::Stager};
use ampweave_core::ltx::{TextCheckpoint, TextLayerKind, TextPositions, TextPrompt, TextTokenizer};
use anyhow::{Context, Result};
use cudarc::driver::{CudaSlice, DevicePtrMut};
use half::bf16;
use std::ptr;

unsafe extern "C" {
    fn ampweave_ltx_gemma_norm(
        s: Ptr,
        input: Const,
        weight: Const,
        output: Ptr,
        rotations: Const,
        pairs: i32,
        rows: i32,
        heads: i32,
        width: i32,
        epsilon: f32,
    ) -> i32;
    fn ampweave_ltx_gemma_attention(
        s: Ptr,
        query: Const,
        key: Const,
        value: Const,
        out: Ptr,
        spans: Const,
        rows: i32,
        heads: i32,
        kv_heads: i32,
        width: i32,
    ) -> i32;
    fn ampweave_ltx_gemma_gelu(s: Ptr, gate: Ptr, up: Const, count: usize) -> i32;
    fn ampweave_ltx_gemma_residual(s: Ptr, x: Ptr, branch: Const, count: usize, scale: f32) -> i32;
    fn ampweave_ltx_gemma_capture(s: Ptr, x: Const, out: Ptr, count: usize) -> i32;
}

type Fp32 = CudaSlice<f32>;
type Norm = CudaSlice<u16>;
type Matrix = convrot::Matrix;

struct DevicePositions {
    keys: CudaSlice<u32>,
    rotations: Option<Fp32>,
    pairs: i32,
}

impl DevicePositions {
    fn upload(g: &Gpu, plan: TextPositions) -> Result<Self> {
        Ok(Self {
            keys: g.upload(plan.keys.as_flattened())?,
            rotations: (plan.pairs > 0)
                .then(|| g.upload(plan.rotations.as_flattened()))
                .transpose()?,
            pairs: plan.pairs.try_into()?,
        })
    }
}

#[derive(Clone, Copy)]
struct Shape {
    rows: usize,
    heads: usize,
    width: usize,
    epsilon: f32,
}

impl Shape {
    fn normalize(
        self,
        g: &Gpu,
        input: Const,
        weight: Option<&Norm>,
        out: Ptr,
        positions: Option<&DevicePositions>,
    ) -> Result<()> {
        let gamma = weight.map_or(ptr::null(), |w| g.read(w));
        let (rotations, pairs) = positions
            .and_then(|p| p.rotations.as_ref().map(|rot| (g.read(rot), p.pairs)))
            .unwrap_or((ptr::null(), 0));
        status(
            unsafe {
                ampweave_ltx_gemma_norm(
                    g.raw(),
                    input,
                    gamma,
                    out,
                    rotations,
                    pairs,
                    self.rows.try_into()?,
                    self.heads.try_into()?,
                    self.width.try_into()?,
                    self.epsilon,
                )
            },
            "LTX Gemma4 RMS normalization",
        )
    }

    fn inplace(
        self,
        g: &Gpu,
        x: &mut impl DevicePtrMut<f32>,
        weight: Option<&Norm>,
        positions: Option<&DevicePositions>,
    ) -> Result<()> {
        let out = g.write(x);
        self.normalize(g, out, weight, out, positions)
    }
}

struct Layer {
    kind: TextLayerKind,
    head_dim: usize,
    kv_heads: usize,
    q: Matrix,
    k: Matrix,
    v: Option<Matrix>,
    o: Matrix,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    input_norm: Norm,
    q_norm: Norm,
    k_norm: Norm,
    attention_norm: Norm,
    mlp_in_norm: Norm,
    mlp_out_norm: Norm,
    scale: f32,
}

impl Layer {
    fn load(g: &Gpu, pack: &TextCheckpoint, i: usize, stage: &mut Stager<'_>) -> Result<Self> {
        let layer = pack.layers.get(i).context("missing Gemma4 layer")?;
        let a = &pack.weights;
        let root = format!("model.layers.{i}");
        let mut linear = |key| Matrix::load_staged(g, a, &format!("{root}.{key}"), stage);
        let norm = |key| g.upload(&a.read_u16(&format!("{root}.{key}.weight"))?);
        let scale = bf16::from_bits(a.read_u16(&format!("{root}.layer_scalar"))?[0]).to_f32();
        Ok(Self {
            kind: layer.kind,
            head_dim: layer.head_dim,
            kv_heads: layer.kv_heads,
            q: linear("self_attn.q_proj")?,
            k: linear("self_attn.k_proj")?,
            v: (!layer.shares_key_value_projection)
                .then(|| linear("self_attn.v_proj"))
                .transpose()?,
            o: linear("self_attn.o_proj")?,
            gate: linear("mlp.gate_proj")?,
            up: linear("mlp.up_proj")?,
            down: linear("mlp.down_proj")?,
            input_norm: norm("input_layernorm")?,
            q_norm: norm("self_attn.q_norm")?,
            k_norm: norm("self_attn.k_norm")?,
            attention_norm: norm("post_attention_layernorm")?,
            mlp_in_norm: norm("pre_feedforward_layernorm")?,
            mlp_out_norm: norm("post_feedforward_layernorm")?,
            scale,
        })
    }

    fn forward(&self, g: &Gpu, x: &mut Fp32, p: &DevicePositions, w: &mut Work) -> Result<()> {
        let h = w.hidden;
        let rows = h.rows;
        let heads = w.q_heads;
        let q_shape = Shape {
            heads,
            width: self.head_dim,
            ..h
        };
        let kv_shape = Shape {
            heads: self.kv_heads,
            ..q_shape
        };
        let q_words = rows * heads * self.head_dim;
        let kv_words = rows * self.kv_heads * self.head_dim;
        let mut q = w.q.slice_mut(..q_words);
        let mut k = w.k.slice_mut(..kv_words);
        let mut v = w.v.slice_mut(..kv_words);

        h.normalize(
            g,
            g.read(x),
            Some(&self.input_norm),
            g.write(&mut w.norm),
            None,
        )?;
        if let Some(v_proj) = &self.v {
            Matrix::forward_into(
                g,
                &w.norm,
                rows,
                [&self.q, &self.k, v_proj],
                [&mut q, &mut k, &mut v],
                &mut w.mm,
            )?;
            Shape {
                epsilon: 1e-6,
                ..kv_shape
            }
            .inplace(g, &mut v, None, None)?;
        } else {
            Matrix::forward_into(
                g,
                &w.norm,
                rows,
                [&self.q, &self.k],
                [&mut q, &mut k],
                &mut w.mm,
            )?;
            // Global layers normalize the raw K projection as V before modifying K.
            Shape {
                epsilon: 1e-6,
                ..kv_shape
            }
            .normalize(g, g.read_view(&k), None, g.write(&mut v), None)?;
        }
        q_shape.inplace(g, &mut q, Some(&self.q_norm), Some(p))?;
        kv_shape.inplace(g, &mut k, Some(&self.k_norm), Some(p))?;
        let mut attended = w.attended.slice_mut(..q_words);
        status(
            unsafe {
                ampweave_ltx_gemma_attention(
                    g.raw(),
                    g.read_view(&q),
                    g.read_view(&k),
                    g.read_view(&v),
                    g.write(&mut attended),
                    g.read(&p.keys),
                    rows.try_into()?,
                    heads.try_into()?,
                    self.kv_heads.try_into()?,
                    self.head_dim.try_into()?,
                )
            },
            "LTX Gemma4 causal attention",
        )?;
        Matrix::forward_into(g, &attended, rows, [&self.o], [&mut w.branch], &mut w.mm)?;
        h.inplace(g, &mut w.branch, Some(&self.attention_norm), None)?;
        add(g, x, &w.branch, 1.0)?;

        h.normalize(
            g,
            g.read(x),
            Some(&self.mlp_in_norm),
            g.write(&mut w.norm),
            None,
        )?;
        Matrix::forward_into(
            g,
            &w.norm,
            rows,
            [&self.gate, &self.up],
            [&mut w.gate, &mut w.up],
            &mut w.mm,
        )?;
        status(
            unsafe {
                ampweave_ltx_gemma_gelu(g.raw(), g.write(&mut w.gate), g.read(&w.up), w.up.len())
            },
            "LTX Gemma4 gated GELU",
        )?;
        Matrix::forward_into(g, &w.gate, rows, [&self.down], [&mut w.branch], &mut w.mm)?;
        h.inplace(g, &mut w.branch, Some(&self.mlp_out_norm), None)?;
        add(g, x, &w.branch, self.scale)
    }
}

fn add(g: &Gpu, x: &mut Fp32, branch: &Fp32, scale: f32) -> Result<()> {
    status(
        unsafe {
            ampweave_ltx_gemma_residual(g.raw(), g.write(x), g.read(branch), branch.len(), scale)
        },
        "LTX Gemma4 residual",
    )
}

struct Work {
    hidden: Shape,
    q_heads: usize,
    norm: Fp32,
    q: Fp32,
    k: Fp32,
    v: Fp32,
    attended: Fp32,
    branch: Fp32,
    gate: Fp32,
    up: Fp32,
    mm: convrot::Workspace,
}

impl Work {
    fn new(g: &Gpu, pack: &TextCheckpoint, rows: usize, layers: &[Layer]) -> Result<Self> {
        let c = &pack.text;
        let (h, f, q_heads) = (c.hidden_size, c.intermediate_size, c.num_attention_heads);
        let widest = |heads: fn(&Layer) -> usize| {
            layers
                .iter()
                .map(|l| l.head_dim * heads(l))
                .max()
                .context("empty LTX encoder")
        };
        let query = widest(|_| 1)? * q_heads;
        let kv = widest(|l| l.kv_heads)?;
        let buf = |width| -> Result<_> {
            let count = rows.checked_mul(width).context("LTX Gemma4 work size")?;
            // Each projection or norm writes its output before use.
            unsafe { g.overwritten(count) }
        };
        let largest = h.max(f).max(query).max(kv);
        Ok(Self {
            hidden: Shape {
                rows,
                heads: 1,
                width: h,
                epsilon: c.rms_norm_eps,
            },
            q_heads,
            norm: buf(h)?,
            branch: buf(h)?,
            q: buf(query)?,
            attended: buf(query)?,
            k: buf(kv)?,
            v: buf(kv)?,
            gate: buf(f)?,
            up: buf(f)?,
            mm: convrot::Workspace::new::<f32>(g, rows, largest, largest)?,
        })
    }
}

pub struct TextEncoder<'a> {
    pack: &'a TextCheckpoint,
    tokenizer: TextTokenizer,
    layers: Vec<Layer>,
    final_norm: Norm,
}

pub struct EncodedText {
    /// Retained BF16 rows in [plane, row, hidden] order, ready for the dual projection.
    pub states: CudaSlice<u16>,
    pub rows: usize,
}

impl<'a> TextEncoder<'a> {
    pub fn load(g: &Gpu, pack: &'a TextCheckpoint) -> Result<Self> {
        let tokenizer = pack.prompt_tokenizer()?;
        let mut stage = Stager::new(g)?;
        let layers = (0..pack.layers.len())
            .map(|i| Layer::load(g, pack, i, &mut stage))
            .collect::<Result<_>>()?;
        let final_norm = g.upload(&pack.weights.read_u16("model.norm.weight")?)?;
        Ok(Self {
            pack,
            tokenizer,
            layers,
            final_norm,
        })
    }

    pub fn encode(&self, g: &Gpu, prompt: &str) -> Result<EncodedText> {
        self.forward(g, &self.tokenizer.encode(prompt)?)
    }

    pub fn forward(&self, g: &Gpu, prompt: &TextPrompt) -> Result<EncodedText> {
        let c = &self.pack.text;
        let local =
            DevicePositions::upload(g, c.positions(prompt, TextLayerKind::SlidingAttention)?)?;
        let global =
            DevicePositions::upload(g, c.positions(prompt, TextLayerKind::FullAttention)?)?;
        let mut x = g.upload(&self.pack.embeddings(&prompt.ids)?)?;
        let mut w = Work::new(g, self.pack, prompt.ids.len(), &self.layers)?;
        let retain = prompt.retained();
        let words = retain
            .len()
            .checked_mul(c.hidden_size)
            .context("LTX retained states size")?;
        let total = words
            .checked_mul(self.layers.len() + 1)
            .context("LTX hidden stack size")?;
        let mut states = unsafe { g.overwritten(total)? };
        let capture = |i: usize, x: &Fp32, out: &mut CudaSlice<u16>| -> Result<()> {
            let offset = retain.start * c.hidden_size * size_of::<f32>();
            let mut dst = out.slice_mut(i * words..(i + 1) * words);
            status(
                unsafe {
                    ampweave_ltx_gemma_capture(
                        g.raw(),
                        g.read(x).wrapping_byte_add(offset),
                        g.write(&mut dst),
                        words,
                    )
                },
                "LTX Gemma4 hidden state capture",
            )
        };
        for (i, layer) in self.layers.iter().enumerate() {
            capture(i, &x, &mut states)?;
            let pos = if layer.kind == TextLayerKind::SlidingAttention {
                &local
            } else {
                &global
            };
            layer.forward(g, &mut x, pos, &mut w)?;
        }
        w.hidden.inplace(g, &mut x, Some(&self.final_norm), None)?;
        capture(self.layers.len(), &x, &mut states)?;
        Ok(EncodedText {
            states,
            rows: retain.len(),
        })
    }
}

/// Isolate one layer with the exact saved weights without loading the rest of the encoder.
#[doc(hidden)]
pub fn probe_text_layer(
    g: &Gpu,
    pack: &TextCheckpoint,
    i: usize,
    prompt: &TextPrompt,
) -> Result<Fp32> {
    let layer = Layer::load(g, pack, i, &mut Stager::new(g)?)?;
    let p = DevicePositions::upload(g, pack.text.positions(prompt, layer.kind)?)?;
    let mut x = g.upload(&pack.embeddings(&prompt.ids)?)?;
    let mut work = Work::new(g, pack, prompt.ids.len(), std::slice::from_ref(&layer))?;
    layer.forward(g, &mut x, &p, &mut work)?;
    Ok(x)
}
