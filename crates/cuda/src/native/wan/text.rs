use super::{Const, Gpu, Ptr, Words, ampweave_gemm, status};
use crate::native::inkling::loader::Stager;
use ampweave_core::{
    model::Dtype,
    wan::{Compute, PromptRows, Umt5Xxl, relative_bucket},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;

type F32 = CudaSlice<f32>;
const H: usize = Umt5Xxl::HIDDEN;
const FF: usize = Umt5Xxl::INTERMEDIATE;

unsafe extern "C" {
    fn ampweave_umt5_expand(s: Ptr, w: Const, out: Ptr, n: usize, bf16: bool) -> i32;
    fn ampweave_umt5_rms(s: Ptr, x: Const, w: Const, y: Ptr, rows: i32) -> i32;
    fn ampweave_umt5_attention(
        s: Ptr,
        h: Ptr,
        q: Const,
        k: Const,
        v: Const,
        bias: Const,
        bins: Const,
        out: Ptr,
        scratch: Ptr,
        rows: i32,
        tile: i32,
    ) -> i32;
    fn ampweave_umt5_join(s: Ptr, a: Ptr, b: Const, n: usize, gate: bool) -> i32;
    fn ampweave_umt5_emit(
        s: Ptr,
        x: Const,
        out: Ptr,
        active_words: usize,
        all_words: usize,
        bf16: bool,
    ) -> i32;
}

struct Matrix {
    weights: Words,
    input: usize,
    output: usize,
    bf16: bool,
}

impl Matrix {
    fn forward(&self, g: &Gpu, x: &F32, out: &mut F32, expanded: &mut F32) -> Result<()> {
        let rows: i32 = (x.len() / self.input).try_into()?;
        status(
            unsafe {
                ampweave_umt5_expand(
                    g.raw(),
                    g.read(&self.weights),
                    g.write(expanded),
                    self.weights.len(),
                    self.bf16,
                )
            },
            "expand UMT5 projection",
        )?;
        status(
            unsafe {
                ampweave_gemm(
                    g.blas,
                    g.read(x),
                    g.read(expanded),
                    g.write(out),
                    rows,
                    self.input.try_into()?,
                    self.output.try_into()?,
                    2,
                    1,
                    1,
                )
            },
            "UMT5 FP32 GEMM",
        )
    }
}

struct Layer {
    attn_norm: F32,
    relative_bias: F32,
    qkvo: [Matrix; 4],
    ff_norm: F32,
    gate_up_down: [Matrix; 3],
}

impl Layer {
    fn load(g: &Gpu, model: &Umt5Xxl, layer: usize, stage: &mut Stager<'_>) -> Result<Self> {
        let pre = format!("encoder.block.{layer}.layer");
        let norm = |suffix: &str| scalar_weights(g, model, &format!("{pre}.{suffix}.weight"));
        let mut mat = |suffix: &str, input, output| -> Result<Matrix> {
            let key = format!("{pre}.{suffix}.weight");
            let bytes = model.weights.tensor(&key)?.byte_len().try_into()?;
            Ok(Matrix {
                weights: stage.upload(&mut model.weights.open_tensor(&key)?, bytes, |_| Ok(()))?,
                input,
                output,
                bf16: model.dtype == Dtype::Bf16,
            })
        };
        Ok(Self {
            attn_norm: norm("0.layer_norm")?,
            relative_bias: norm("0.SelfAttention.relative_attention_bias")?,
            qkvo: [
                mat("0.SelfAttention.q", H, H)?,
                mat("0.SelfAttention.k", H, H)?,
                mat("0.SelfAttention.v", H, H)?,
                mat("0.SelfAttention.o", H, H)?,
            ],
            ff_norm: norm("1.layer_norm")?,
            gate_up_down: [
                mat("1.DenseReluDense.wi_0", H, FF)?,
                mat("1.DenseReluDense.wi_1", H, FF)?,
                mat("1.DenseReluDense.wo", FF, H)?,
            ],
        })
    }

    fn forward(
        &self,
        g: &Gpu,
        x: &mut F32,
        bins: &CudaSlice<u8>,
        work: &mut Workspace,
    ) -> Result<()> {
        let Workspace {
            norm,
            qkv,
            mix,
            result,
            wide,
            scores,
            expanded,
            rows,
            tile,
        } = work;
        normalize(g, x, &self.attn_norm, norm, *rows)?;
        for (proj, out) in self.qkvo[..3].iter().zip(qkv.iter_mut()) {
            proj.forward(g, norm, out, expanded)?;
        }
        let [q, k, v] = qkv;
        status(
            unsafe {
                ampweave_umt5_attention(
                    g.raw(),
                    g.blas,
                    g.read(q),
                    g.read(k),
                    g.read(v),
                    g.read(&self.relative_bias),
                    g.read(bins),
                    g.write(mix),
                    g.write(scores),
                    *rows,
                    *tile,
                )
            },
            "UMT5 bidirectional attention",
        )?;
        self.qkvo[3].forward(g, mix, result, expanded)?;
        combine(g, x, result, false)?;
        normalize(g, x, &self.ff_norm, norm, *rows)?;
        let [first, second] = wide;
        let [gate, up, down] = &self.gate_up_down;
        gate.forward(g, norm, first, expanded)?;
        up.forward(g, norm, second, expanded)?;
        combine(g, first, second, true)?;
        down.forward(g, first, result, expanded)?;
        combine(g, x, result, false)
    }
}

struct Workspace {
    norm: F32,
    qkv: [F32; 3],
    mix: F32,
    result: F32,
    wide: [F32; 2],
    scores: F32,
    expanded: F32,
    rows: i32,
    tile: i32,
}

impl Workspace {
    fn new(g: &Gpu, rows: usize) -> Result<Self> {
        let rows_i: i32 = rows.try_into()?;
        let count = rows.checked_mul(H).context("UMT5 activation overflow")?;
        let ff = rows.checked_mul(FF).context("UMT5 feed-forward overflow")?;
        let tile = rows.min(64);
        unsafe {
            Ok(Self {
                norm: g.overwritten(count)?,
                qkv: [
                    g.overwritten(count)?,
                    g.overwritten(count)?,
                    g.overwritten(count)?,
                ],
                mix: g.overwritten(count)?,
                result: g.overwritten(count)?,
                wide: [g.overwritten(ff)?, g.overwritten(ff)?],
                scores: g.overwritten(rows * tile * Umt5Xxl::HEADS)?,
                expanded: g.overwritten(H * FF)?,
                rows: rows_i,
                tile: tile as i32,
            })
        }
    }
}

fn scalar_weights(g: &Gpu, model: &Umt5Xxl, key: &str) -> Result<F32> {
    g.upload(
        &model
            .weights
            .read_u16(key)?
            .into_iter()
            .map(|w| model.word(w))
            .collect::<Vec<_>>(),
    )
}

fn normalize(g: &Gpu, x: &F32, w: &F32, out: &mut F32, rows: i32) -> Result<()> {
    status(
        unsafe { ampweave_umt5_rms(g.raw(), g.read(x), g.read(w), g.write(out), rows) },
        "UMT5 RMSNorm",
    )
}

fn combine(g: &Gpu, x: &mut F32, branch: &F32, gate: bool) -> Result<()> {
    let count = x.len();
    status(
        unsafe { ampweave_umt5_join(g.raw(), g.write(x), g.read(branch), count, gate) },
        "UMT5 gated activation or residual",
    )
}

/// Keep the original FP16 or BF16 weights resident, with FP32 encoding arithmetic.
pub struct TextEncoder {
    model: Umt5Xxl,
    layers: Vec<Layer>,
    final_norm: F32,
    buckets: CudaSlice<u8>,
}

impl TextEncoder {
    pub fn load(g: &Gpu, model: Umt5Xxl) -> Result<Self> {
        Self::load_prefix(g, model, Umt5Xxl::LAYERS)
    }

    #[doc(hidden)]
    pub fn load_prefix(g: &Gpu, model: Umt5Xxl, count: usize) -> Result<Self> {
        ensure!(
            (1..=Umt5Xxl::LAYERS).contains(&count),
            "invalid UMT5 layer count"
        );
        let mut stage = Stager::new(g)?;
        let layers = (0..count)
            .map(|i| {
                Layer::load(g, &model, i, &mut stage).with_context(|| format!("UMT5 layer {i}"))
            })
            .collect::<Result<_>>()?;
        let bins = (0..=128).map(|v| relative_bucket(-v)).collect::<Vec<_>>();
        let buckets = g.upload(&bins)?;
        let final_norm = scalar_weights(g, &model, "encoder.final_layer_norm.weight")?;
        Ok(Self {
            model,
            layers,
            final_norm,
            buckets,
        })
    }

    pub fn encode(&self, g: &Gpu, text: &str) -> Result<Words> {
        self.encode_as(g, text, Compute::Fp16)
    }

    pub fn encode_as(&self, g: &Gpu, text: &str, compute: Compute) -> Result<Words> {
        let prompt = self.model.tokenize(text)?;
        let hidden = self.encode_active(g, &prompt)?;
        let count = prompt
            .output_rows
            .checked_mul(H)
            .context("UMT5 prompt padding overflow")?;
        let mut out = unsafe { g.overwritten(count)? };
        status(
            unsafe {
                ampweave_umt5_emit(
                    g.raw(),
                    g.read(&hidden),
                    g.write(&mut out),
                    hidden.len(),
                    count,
                    compute.is_bf16(),
                )
            },
            "UMT5 masked padding and Wan context cast",
        )?;
        Ok(out)
    }

    #[doc(hidden)]
    pub fn encode_active(&self, g: &Gpu, prompt: &PromptRows) -> Result<F32> {
        let rows = prompt.ids.len();
        ensure!(
            rows > 0 && prompt.output_rows >= rows,
            "invalid UMT5 prompt rows"
        );
        let mut work = Workspace::new(g, rows)?;
        let mut hidden = g.upload(&self.model.embeddings(&prompt.ids)?)?;
        for layer in &self.layers {
            layer.forward(g, &mut hidden, &self.buckets, &mut work)?;
        }
        normalize(g, &hidden, &self.final_norm, &mut work.norm, work.rows)?;
        Ok(work.norm)
    }
}
