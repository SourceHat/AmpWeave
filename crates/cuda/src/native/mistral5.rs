//! Native Mistral 5 weight loading and execution building blocks.
//!
//! This module intentionally contains only AmpWeave code.  The GGUF contract
//! is described by `ampweave_core::gguf::mistral5`; model-specific deployment
//! policy belongs to callers, not this public engine.

use super::{Gpu, gguf::PackedLinear, mistral5_device::RequestState};
use ampweave_core::{
    chat::ChatTokenizer,
    gguf::{
        Archive, WeightType,
        mistral5::{CacheMode, Config},
    },
    scheduler::{Batch, RequestId, SnapshotKey},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use half::{bf16, f16};
use std::{cell::RefCell, collections::BTreeMap, sync::Arc};

/// A projection in the native Mistral graph.  Quantized matrices stay packed
/// on device; small dense matrices (norms, routers and control gates) are
/// converted to FP16/FP32 once while loading.
pub enum Matrix {
    Packed(PackedLinear),
    Dense(CudaSlice<u16>, usize, usize, Vec<f32>),
}

impl Matrix {
    pub fn input(&self) -> usize {
        match self {
            Self::Packed(w) => w.input_size(),
            Self::Dense(_, k, _, _) => *k,
        }
    }

    pub fn output(&self) -> usize {
        match self {
            Self::Packed(w) => w.output_size(),
            Self::Dense(_, _, n, _) => *n,
        }
    }

    /// Project FP16 rows into FP32.  The packed path uses the MXFP4/Q2_K/Q8_0
    /// CUDA primitive and the dense path uses AmpWeave's cuBLAS wrapper.
    pub fn apply(
        &self,
        gpu: &Gpu,
        input: &CudaSlice<u16>,
        output: &mut CudaSlice<f32>,
        rows: usize,
        dense_scratch: &mut CudaSlice<u16>,
    ) -> Result<()> {
        ensure!(rows > 0 && rows <= input.len() / self.input());
        ensure!(output.len() >= rows * self.output());
        match self {
            Self::Packed(weight) => weight.apply(gpu, input, output, rows, dense_scratch),
            Self::Dense(weight, k, n, _) => {
                ensure!(*k == self.input() && *n == self.output());
                gpu.gemm(input, weight, output, (rows, *k, *n), true, true)
            }
        }
    }

    pub(crate) fn dense_f32(&self, gpu: &Gpu) -> Result<Vec<f32>> {
        let Self::Dense(_, _, _, values) = self else {
            anyhow::bail!("expected dense Mistral control matrix")
        };
        let _ = gpu;
        Ok(values.clone())
    }
}

/// One Mistral hybrid block.  Optional fields are selected by the validated
/// hybrid pattern (`M` GDP, `*` attention, `-` dense FFN, `ME` routed FFN).
pub struct BlockWeights {
    pub index: usize,
    pub mixer: char,
    pub routed_ffn: bool,
    pub matrices: BTreeMap<String, Matrix>,
    // Control vectors are consumed by the CPU reference path. Keeping a host
    // copy avoids a synchronous device download on every token.
    pub vectors: BTreeMap<String, Vec<f32>>,
    /// Device copies used by the native graph. Host vectors remain for the
    /// reference/diagnostic path and serialization-free scheduler logic.
    pub device_vectors: BTreeMap<String, CudaSlice<f32>>,
    pub expert_up: Option<Vec<Matrix>>,
    pub expert_down: Option<Vec<Matrix>>,
    pub expert_up_ptrs: Option<CudaSlice<u64>>,
    pub expert_down_ptrs: Option<CudaSlice<u64>>,
}

impl BlockWeights {
    pub fn matrix(&self, suffix: &str) -> Result<&Matrix> {
        self.matrices
            .get(suffix)
            .with_context(|| format!("missing Mistral block {} matrix {suffix}", self.index))
    }

    pub fn vector(&self, suffix: &str) -> Result<&[f32]> {
        self.vectors
            .get(suffix)
            .with_context(|| format!("missing Mistral block {} vector {suffix}", self.index))
            .map(Vec::as_slice)
    }
}

/// All model weights needed by the native text path.  The loader validates the
/// public tensor contract before allocating any device memory.
pub struct Weights {
    pub config: Config,
    pub vocab_size: usize,
    pub embedding: Matrix,
    pub output: Matrix,
    pub output_wide_read: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub output_wide_read_device: CudaSlice<f32>,
    pub output_norm_device: CudaSlice<f32>,
    pub blocks: Vec<BlockWeights>,
    pub mtp: BTreeMap<String, Matrix>,
    pub mtp_vectors: BTreeMap<String, Vec<f32>>,
    pub digest: String,
}

fn float_values(archive: &Archive, name: &str, ty: WeightType, bytes: usize) -> Result<Vec<f32>> {
    let mut raw = vec![0u8; bytes];
    archive.read_range(name, 0, &mut raw)?;
    match ty {
        WeightType::F32 => Ok(raw
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect()),
        WeightType::F16 => Ok(raw
            .chunks_exact(2)
            .map(|x| f16::from_bits(u16::from_le_bytes(x.try_into().unwrap())).to_f32())
            .collect()),
        WeightType::Bf16 => Ok(raw
            .chunks_exact(2)
            .map(|x| bf16::from_bits(u16::from_le_bytes(x.try_into().unwrap())).to_f32())
            .collect()),
        _ => anyhow::bail!("{name} is not a dense floating tensor"),
    }
}

fn load_vector(archive: &Archive, name: &str) -> Result<Vec<f32>> {
    let t = archive.tensors().get(name).context("missing vector")?;
    ensure!(t.dimensions.len() == 1, "expected vector tensor {name}");
    let values = float_values(archive, name, t.ty, t.bytes.try_into()?)?;
    ensure!(
        values.len() == t.dimensions[0] as usize,
        "vector span mismatch: {name}"
    );
    Ok(values)
}

fn load_dense(gpu: &Gpu, archive: &Archive, name: &str) -> Result<Matrix> {
    let t = archive
        .tensors()
        .get(name)
        .context("missing dense matrix")?;
    ensure!(t.dimensions.len() >= 2, "expected matrix tensor {name}");
    let k = t.dimensions[0] as usize;
    let n = t.dimensions[1..]
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b as usize))
        .context("matrix shape overflow")?;
    let values = float_values(archive, name, t.ty, t.bytes.try_into()?)?;
    ensure!(values.len() == k * n, "matrix span mismatch: {name}");
    let words = values
        .iter()
        .map(|x| f16::from_f32(*x).to_bits())
        .collect::<Vec<_>>();
    Ok(Matrix::Dense(gpu.upload(&words)?, k, n, values))
}

fn load_matrix(gpu: &Gpu, archive: &Archive, name: &str) -> Result<Matrix> {
    let t = archive.tensors().get(name).context("missing matrix")?;
    ensure!(t.dimensions.len() >= 2, "expected matrix tensor {name}");
    let k = t.dimensions[0] as usize;
    let n = t.dimensions[1..]
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b as usize))
        .context("matrix shape overflow")?;
    if t.ty.projection_type().is_some() {
        let mut packed = vec![0u8; t.bytes.try_into()?];
        archive.read_range(name, 0, &mut packed)?;
        return Ok(Matrix::Packed(PackedLinear::upload(
            gpu, t.ty, k, n, &packed,
        )?));
    }
    load_dense(gpu, archive, name)
}

fn parse_pattern(pattern: &str, count: usize) -> Result<Vec<(usize, char, bool)>> {
    let chars = pattern.chars().collect::<Vec<_>>();
    let mut out = Vec::with_capacity(count);
    let mut pos = 0;
    while pos < chars.len() {
        let mixer = chars[pos];
        ensure!(
            matches!(mixer, 'M' | '*' | '-'),
            "invalid Mistral layer marker"
        );
        let routed = mixer != '-' && chars.get(pos + 1) == Some(&'E');
        out.push((out.len(), mixer, routed));
        pos += usize::from(routed) + 1;
    }
    ensure!(out.len() == count, "Mistral pattern block count mismatch");
    Ok(out)
}

impl Weights {
    pub fn load(gpu: &Gpu, archive: &Archive) -> Result<Arc<Self>> {
        let config = archive.mistral5_config()?;
        archive.mistral5_tensor_inventory(&config)?;
        let vocab_size = archive
            .tensors()
            .get("token_embd.weight")
            .context("missing token embedding")?
            .dimensions
            .get(1)
            .copied()
            .context("invalid token embedding shape")? as usize;
        let embedding = load_matrix(gpu, archive, "token_embd.weight")?;
        let output = load_matrix(gpu, archive, "output.weight")?;
        let output_wide_read = load_vector(archive, "output_wide_read.weight")?;
        let output_norm = load_vector(archive, "output_norm.weight")?;
        let mut blocks = Vec::with_capacity(config.block_count);
        for (index, mixer, routed_ffn) in
            parse_pattern(&config.hybrid_layer_pattern, config.block_count)?
        {
            let mut matrices = BTreeMap::new();
            let mut vectors = BTreeMap::new();
            let mut expert_up = None;
            let mut expert_down = None;
            let prefix = format!("blk.{index}.");
            for (name, tensor) in archive
                .tensors()
                .iter()
                .filter(|(n, _)| n.starts_with(&prefix))
            {
                let suffix = name.strip_prefix(&prefix).unwrap();
                if suffix == "ffn_up_exps.weight" || suffix == "ffn_down_exps.weight" {
                    ensure!(
                        tensor.dimensions.len() == 3,
                        "expert bank must be rank three"
                    );
                    let k = tensor.dimensions[0] as usize;
                    let n = tensor.dimensions[1] as usize;
                    let experts = tensor.dimensions[2] as usize;
                    let per_bytes = tensor.bytes / experts as u64;
                    let mut bank = Vec::with_capacity(experts);
                    for e in 0..experts {
                        let mut packed = vec![0u8; per_bytes as usize];
                        archive.read_range(name, per_bytes * e as u64, &mut packed)?;
                        bank.push(Matrix::Packed(PackedLinear::upload(
                            gpu, tensor.ty, k, n, &packed,
                        )?));
                    }
                    if suffix == "ffn_up_exps.weight" {
                        expert_up = Some(bank);
                    } else {
                        expert_down = Some(bank);
                    }
                    continue;
                }
                if tensor.dimensions.len() == 1 {
                    vectors.insert(suffix.to_owned(), load_vector(archive, name)?);
                } else {
                    matrices.insert(suffix.to_owned(), load_matrix(gpu, archive, name)?);
                }
            }
            let device_vectors = vectors
                .iter()
                .map(|(name, values)| Ok((name.clone(), gpu.upload(values)?)))
                .collect::<Result<_>>()?;
            let expert_up_ptrs = expert_up.as_ref().map(|bank| {
                let pointers = bank.iter().map(|m| match m {
                    Matrix::Packed(weight) => weight.device_address(gpu),
                    Matrix::Dense(..) => 0,
                }).collect::<Vec<_>>();
                gpu.upload(&pointers)
            }).transpose()?;
            let expert_down_ptrs = expert_down.as_ref().map(|bank| {
                let pointers = bank.iter().map(|m| match m {
                    Matrix::Packed(weight) => weight.device_address(gpu),
                    Matrix::Dense(..) => 0,
                }).collect::<Vec<_>>();
                gpu.upload(&pointers)
            }).transpose()?;
            blocks.push(BlockWeights {
                index,
                mixer,
                routed_ffn,
                matrices,
                vectors,
                device_vectors,
                expert_up,
                expert_down,
                expert_up_ptrs,
                expert_down_ptrs,
            });
        }
        let mut mtp = BTreeMap::new();
        let mut mtp_vectors = BTreeMap::new();
        for (name, tensor) in archive
            .tensors()
            .iter()
            .filter(|(n, _)| n.starts_with("mtp."))
        {
            let suffix = name.strip_prefix("mtp.").unwrap().to_owned();
            if tensor.dimensions.len() == 1 {
                mtp_vectors.insert(suffix, load_vector(archive, name)?);
            } else {
                mtp.insert(suffix, load_matrix(gpu, archive, name)?);
            }
        }
        gpu.synchronize()?;
        let output_wide_read_device = gpu.upload(&output_wide_read)?;
        let output_norm_device = gpu.upload(&output_norm)?;
        Ok(Arc::new(Self {
            config,
            vocab_size,
            embedding,
            output,
            output_wide_read,
            output_norm,
            output_wide_read_device,
            output_norm_device,
            blocks,
            mtp,
            mtp_vectors,
            digest: archive.digest()?,
        }))
    }
}

/// Per-request recurrent and attention state.  State is kept separate from
/// weights so the scheduler can admit multiple independent conversations.
struct State {
    position: usize,
    residual: Vec<f32>,
    kv_k: Vec<KvCache>,
    kv_v: Vec<KvCache>,
    idx_k: Vec<Vec<f32>>,
    gdp: Vec<Vec<f32>>,
    gdp_q_hist: Vec<Vec<f32>>,
    gdp_k_hist: Vec<Vec<f32>>,
    gdp_v_hist: Vec<Vec<f32>>,
}

#[derive(Clone)]
struct KvCache {
    mode: CacheMode,
    width: usize,
    data: Vec<u8>,
    scales: Vec<f32>,
}

impl KvCache {
    fn new(mode: CacheMode, width: usize, capacity: usize) -> Self {
        let bytes = match mode {
            CacheMode::F32 => 4,
            CacheMode::F16 => 2,
            CacheMode::Fp8KvFp16Dsa => 1,
        };
        Self {
            mode,
            width,
            data: Vec::with_capacity(capacity * width * bytes),
            scales: Vec::with_capacity(capacity),
        }
    }

    fn push(&mut self, row: &[f32]) {
        debug_assert_eq!(row.len(), self.width);
        match self.mode {
            CacheMode::F32 => self.data.extend(row.iter().flat_map(|v| v.to_le_bytes())),
            CacheMode::F16 => self.data.extend(
                row.iter()
                    .flat_map(|v| f16::from_f32(*v).to_bits().to_le_bytes()),
            ),
            CacheMode::Fp8KvFp16Dsa => {
                let scale = row.iter().fold(0.0f32, |a, v| a.max(v.abs())).max(1e-8) / 127.0;
                self.scales.push(scale);
                self.data.extend(
                    row.iter()
                        .map(|v| (v / scale).round().clamp(-127.0, 127.0) as i8 as u8),
                );
            }
        }
        if self.mode != CacheMode::Fp8KvFp16Dsa {
            self.scales.push(1.0);
        }
    }

    fn row(&self, index: usize) -> Vec<f32> {
        let stride = self.width
            * match self.mode {
                CacheMode::F32 => 4,
                CacheMode::F16 => 2,
                CacheMode::Fp8KvFp16Dsa => 1,
            };
        let start = index * stride;
        match self.mode {
            CacheMode::F32 => self.data[start..start + stride]
                .chunks_exact(4)
                .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                .collect(),
            CacheMode::F16 => self.data[start..start + stride]
                .chunks_exact(2)
                .map(|x| f16::from_bits(u16::from_le_bytes(x.try_into().unwrap())).to_f32())
                .collect(),
            CacheMode::Fp8KvFp16Dsa => self.data[start..start + stride]
                .iter()
                .map(|x| (*x as i8 as f32) * self.scales[index])
                .collect(),
        }
    }
}

/// Native Mistral forwarder.  Projection work is dispatched through the
/// packed GGUF CUDA primitives; the control path keeps the model's hybrid
/// recurrent state explicit, which also makes prefix snapshots deterministic.
pub struct Runner {
    pub gpu: Gpu,
    pub weights: Arc<Weights>,
    pub context: usize,
    pub slots: usize,
    pub cache_mode: CacheMode,
    sand: Option<crate::native::nemosand::Runtime>,
    sand_tokens: Vec<u32>,
    sand_recipient_tokenizer: Option<Arc<ChatTokenizer>>,
    sand_donor_tokenizer: Option<Arc<ChatTokenizer>>,
    states: BTreeMap<RequestId, State>,
    device_states: BTreeMap<RequestId, RequestState>,
    saved: BTreeMap<SnapshotKey, State>,
    saved_device: BTreeMap<SnapshotKey, RequestState>,
    scratch: RefCell<CudaSlice<u16>>,
    input_scratch: RefCell<CudaSlice<u16>>,
    output_scratch: RefCell<CudaSlice<f32>>,
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        x.exp() / (1.0 + x.exp())
    }
}

fn rms(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mean = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / x.len() as f64;
    let inv = (mean as f32 + eps).sqrt().recip();
    x.iter().zip(w).map(|(v, g)| v * inv * g).collect()
}

fn layer_norm(x: &[f32], w: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let mean = x.iter().map(|v| *v as f64).sum::<f64>() / x.len() as f64;
    let var = x
        .iter()
        .map(|v| {
            let d = *v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / x.len() as f64;
    let inv = (var as f32 + eps).sqrt().recip();
    x.iter()
        .zip(w)
        .zip(bias)
        .map(|((v, g), b)| ((*v - mean as f32) * inv) * g + b)
        .collect()
}

fn sqrelu(x: &mut [f32], clamp: f32) {
    for v in x {
        let z = if clamp > 0.0 {
            clamp * (*v / clamp).tanh()
        } else {
            *v
        };
        *v = if z > 0.0 { z * z } else { 0.0 };
    }
}

fn conv_silu(history: &mut [f32], raw: &[f32], weights: &[f32], taps: usize) -> Vec<f32> {
    let channels = raw.len();
    let hist_t = taps.saturating_sub(1);
    let mut out = vec![0.0; channels];
    for c in 0..channels {
        let mut sum = 0.0;
        for t in 0..hist_t {
            sum += weights[c * taps + t] * history[t * channels + c];
        }
        sum += weights[c * taps + hist_t] * raw[c];
        out[c] = sum * sigmoid(sum);
    }
    if hist_t > 0 {
        history.rotate_left(channels);
        history[(hist_t - 1) * channels..hist_t * channels].copy_from_slice(raw);
    }
    out
}

impl Runner {
    pub fn load(
        gpu: Gpu,
        archive: &Archive,
        context: usize,
        slots: usize,
        cache_mode: CacheMode,
        sand: Option<crate::native::nemosand::Runtime>,
        sand_recipient_tokenizer: Option<Arc<ChatTokenizer>>,
        sand_donor_tokenizer: Option<Arc<ChatTokenizer>>,
    ) -> Result<Self> {
        let weights = Weights::load(&gpu, archive)?;
        ensure!(context > 0 && context <= weights.config.context_length && slots > 0);
        let max_dense = weights
            .blocks
            .iter()
            .flat_map(|b| b.matrices.values())
            .chain(weights.mtp.values())
            .filter_map(|m| match m {
                Matrix::Dense(_, k, n, _) => Some(k * n),
                Matrix::Packed(_) => None,
            })
            .max()
            .unwrap_or(1);
        let max_input = weights
            .blocks
            .iter()
            .flat_map(|b| b.matrices.values())
            .chain(weights.mtp.values())
            .map(Matrix::input)
            .max()
            .unwrap_or(1);
        let max_output = weights
            .blocks
            .iter()
            .flat_map(|b| b.matrices.values())
            .chain(weights.mtp.values())
            .chain(std::iter::once(&weights.embedding))
            .chain(std::iter::once(&weights.output))
            .map(Matrix::output)
            .max()
            .unwrap_or(1);
        let scratch = gpu.zeros(max_dense.max(1))?;
        let input_scratch = gpu.zeros(max_input.max(1))?;
        let output_scratch = gpu.zeros(max_output.max(1))?;
        Ok(Self {
            gpu,
            weights,
            context,
            slots,
            cache_mode,
            sand,
            sand_tokens: Vec::new(),
            sand_recipient_tokenizer,
            sand_donor_tokenizer,
            states: BTreeMap::new(),
            device_states: BTreeMap::new(),
            saved: BTreeMap::new(),
            saved_device: BTreeMap::new(),
            scratch: RefCell::new(scratch),
            input_scratch: RefCell::new(input_scratch),
            output_scratch: RefCell::new(output_scratch),
        })
    }

    fn new_state(&self) -> State {
        let e = self.weights.config.hidden_size;
        let kv = self.weights.config.num_key_value_heads * self.weights.config.head_dim;
        let mut kv_k = Vec::with_capacity(self.weights.blocks.len());
        let mut kv_v = Vec::with_capacity(self.weights.blocks.len());
        let mut idx_k = Vec::with_capacity(self.weights.blocks.len());
        let mut gdp = Vec::with_capacity(self.weights.blocks.len());
        let mut gdp_q_hist = Vec::with_capacity(self.weights.blocks.len());
        let mut gdp_k_hist = Vec::with_capacity(self.weights.blocks.len());
        let mut gdp_v_hist = Vec::with_capacity(self.weights.blocks.len());
        for b in &self.weights.blocks {
            if b.mixer == '*' {
                kv_k.push(KvCache::new(self.cache_mode, kv, self.context));
                kv_v.push(KvCache::new(self.cache_mode, kv, self.context));
            } else {
                kv_k.push(KvCache::new(self.cache_mode, 0, 0));
                kv_v.push(KvCache::new(self.cache_mode, 0, 0));
            }
            idx_k.push(if b.mixer == '*' {
                Vec::with_capacity(self.context * self.weights.config.dsa_head_dim)
            } else {
                Vec::new()
            });
            if b.mixer == 'M' {
                gdp.push(vec![
                    0.0;
                    self.weights.config.gdp_v_heads
                        * self.weights.config.gdp_qk_head_dim
                        * self.weights.config.gdp_v_head_dim
                ]);
            } else {
                gdp.push(Vec::new());
            }
            let qdim = self.weights.config.gdp_qk_heads * self.weights.config.gdp_qk_head_dim;
            let kdim = self.weights.config.gdp_num_householder * qdim;
            let vdim = self.weights.config.gdp_v_heads
                * self.weights.config.gdp_num_householder
                * self.weights.config.gdp_v_head_dim;
            let hist = self.weights.config.gdp_conv_kernel.saturating_sub(1);
            gdp_q_hist.push(if b.mixer == 'M' {
                vec![0.0; hist * qdim]
            } else {
                Vec::new()
            });
            gdp_k_hist.push(if b.mixer == 'M' {
                vec![0.0; hist * kdim]
            } else {
                Vec::new()
            });
            gdp_v_hist.push(if b.mixer == 'M' {
                vec![0.0; hist * vdim]
            } else {
                Vec::new()
            });
        }
        State {
            position: 0,
            residual: vec![0.0; e * self.weights.config.wide_residual_count],
            kv_k,
            kv_v,
            idx_k,
            gdp,
            gdp_q_hist,
            gdp_k_hist,
            gdp_v_hist,
        }
    }

    fn project(&self, m: &Matrix, x: &[f32]) -> Result<Vec<f32>> {
        let words = x
            .iter()
            .map(|v| f16::from_f32(*v).to_bits())
            .collect::<Vec<_>>();
        let mut input = self.input_scratch.borrow_mut();
        self.gpu.upload_view(&words, &mut input.slice_mut(..words.len()))?;
        let mut out = self.output_scratch.borrow_mut();
        m.apply(
            &self.gpu,
            &input,
            &mut out,
            1,
            &mut self.scratch.borrow_mut(),
        )?;
        self.gpu.download_prefix(&out, m.output())
    }

    fn vector<'a>(&self, v: &'a [f32]) -> Result<&'a [f32]> {
        Ok(v)
    }

    fn embedding(&self, token: u32) -> Result<Vec<f32>> {
        let Matrix::Packed(weight) = &self.weights.embedding else {
            anyhow::bail!("Mistral embedding must be packed")
        };
        let ids = self.gpu.upload(&[token as i32])?;
        let mut out = self.gpu.zeros(self.weights.config.hidden_size)?;
        weight.gather_rows(&self.gpu, &ids, &mut out)?;
        Ok(self
            .gpu
            .download(&out)?
            .into_iter()
            .map(|x| f16::from_bits(x).to_f32())
            .collect())
    }

    fn block_forward(
        &mut self,
        state: &mut State,
        b: &BlockWeights,
        _x: &[f32],
    ) -> Result<Vec<f32>> {
        let e = self.weights.config.hidden_size;
        let wr = self.weights.config.wide_residual_count;
        let read = self.vector(b.vector(if b.mixer == '*' || b.mixer == 'M' {
            "attn_read.weight"
        } else {
            "ffn_read.weight"
        })?)?;
        let norm_name = if b.mixer == '*' || b.mixer == 'M' {
            "attn_norm.weight"
        } else {
            "ffn_norm.weight"
        };
        let mut read_x = vec![0.0; e];
        let residual_in = state.residual.clone();
        for k in 0..wr {
            let w = sigmoid(*read.get(k).unwrap_or(&0.0));
            for d in 0..e {
                read_x[d] += w * state.residual[k * e + d];
            }
        }
        if (b.index == 1 || b.index == 14) && self.sand.is_some() {
            // The experimental sidecar is injected into the early residual streams.
            // Its cross-tokenizer bridge is intentionally opt-in and uses the supplied
            // token IDs until a donor tokenizer is attached by the deployment layer.
            let sand = self.sand.as_mut().unwrap();
            let donor_ids = if let (Some(recipient), Some(donor)) =
                (&self.sand_recipient_tokenizer, &self.sand_donor_tokenizer)
            {
                let text = recipient.decode_text(&self.sand_tokens)?;
                donor.encode(&text)?
            } else {
                self.sand_tokens.clone()
            };
            let delta = sand.inject(&self.gpu, &donor_ids, &read_x, 0.80, 0.05, [0.0, 0.0, 1.0])?;
            for stream in 0..wr.min(3) {
                for d in 0..e {
                    state.residual[stream * e + d] += delta[stream * e + d];
                }
            }
        }
        let norm = self.vector(b.vector(norm_name)?)?;
        let nx = rms(&read_x, &norm, self.weights.config.rms_norm_eps);
        let mut u = if b.mixer == '*' {
            self.attention(state, b, &nx)?
        } else if b.mixer == 'M' {
            self.gdp(state, b, &nx)?
        } else {
            self.dense_ffn(b, &nx)?
        };
        if b.routed_ffn {
            let r = self.vector(b.vector("moe_sc_read.weight")?)?;
            let mut router_raw = vec![0.0; e];
            for k in 0..wr {
                let w = sigmoid(*r.get(k).unwrap_or(&0.0));
                for d in 0..e {
                    router_raw[d] += w * residual_in[k * e + d];
                }
            }
            let router_x = rms(
                &router_raw,
                &self.vector(b.vector("moe_sc_norm.weight")?)?,
                self.weights.config.rms_norm_eps,
            );
            let mut shared_raw = vec![0.0; e];
            let shared_read = self.vector(b.vector("ffn_read.weight")?)?;
            for k in 0..wr {
                let w = sigmoid(*shared_read.get(k).unwrap_or(&0.0));
                for d in 0..e {
                    shared_raw[d] += w * state.residual[k * e + d];
                }
            }
            let shared_x = rms(
                &shared_raw,
                &self.vector(b.vector("ffn_norm.weight")?)?,
                self.weights.config.rms_norm_eps,
            );
            u = self.moe(b, &router_x, &shared_x)?;
        }
        let write = self.vector(b.vector(if b.routed_ffn || b.mixer == '-' {
            "ffn_write.weight"
        } else {
            "attn_write.weight"
        })?)?;
        let retain = self.vector(b.vector(if b.routed_ffn || b.mixer == '-' {
            "ffn_retain.weight"
        } else {
            "attn_retain.weight"
        })?)?;
        for k in 0..wr {
            let gamma = 1.0 - self.weights.config.wide_residual_max_forget * sigmoid(-retain[k]);
            let scale = 2.0 * sigmoid(write[k]);
            for d in 0..e {
                state.residual[k * e + d] = gamma * state.residual[k * e + d] + scale * u[d];
            }
        }
        Ok(u)
    }

    fn dense_ffn(&self, b: &BlockWeights, x: &[f32]) -> Result<Vec<f32>> {
        let mut h = self.project(b.matrix("ffn_up.weight")?, x)?;
        sqrelu(&mut h, self.weights.config.squared_relu_tanh_clamp_scale);
        self.project(b.matrix("ffn_down.weight")?, &h)
    }

    fn attention(&self, state: &mut State, b: &BlockWeights, x: &[f32]) -> Result<Vec<f32>> {
        let h = self.weights.config.num_attention_heads;
        let kvh = self.weights.config.num_key_value_heads;
        let hd = self.weights.config.head_dim;
        let q = self.project(b.matrix("attn_q.weight")?, x)?;
        let k = self.project(b.matrix("attn_k.weight")?, x)?;
        let v = self.project(b.matrix("attn_v.weight")?, x)?;
        state.kv_k[b.index].push(&k);
        state.kv_v[b.index].push(&v);
        if self.weights.config.dsa_head_count > 0 {
            let raw = self.project(b.matrix("idx_wk.weight")?, x)?;
            let key = layer_norm(
                &raw,
                &self.vector(b.vector("idx_k_norm.weight")?)?,
                &self.vector(b.vector("idx_k_norm.bias")?)?,
                1e-6,
            );
            state.idx_k[b.index].extend_from_slice(&key);
        }
        let len = state.position + 1;
        let mut selected = (0..len).collect::<Vec<_>>();
        if self.weights.config.dsa_head_count > 0 && len > self.weights.config.dsa_top_k {
            let qn = layer_norm(
                x,
                &self.vector(b.vector("idx_q_norm.weight")?)?,
                &self.vector(b.vector("idx_q_norm.bias")?)?,
                1e-6,
            );
            let qi = self.project(b.matrix("idx_wq_b.weight")?, &qn)?;
            let wi = self.project(b.matrix("idx_weights.weight")?, x)?;
            let ih = self.weights.config.dsa_head_count;
            let id = self.weights.config.dsa_head_dim;
            let scale = (ih * id) as f32;
            let mut scores = Vec::with_capacity(len);
            for p in 0..len {
                let kk = &state.idx_k[b.index][p * id..(p + 1) * id];
                let mut score = 0.0;
                for head in 0..ih {
                    let qh = &qi[head * id..(head + 1) * id];
                    let dot = qh.iter().zip(kk).map(|(a, z)| a * z).sum::<f32>();
                    if dot > 0.0 {
                        score += wi[head] * dot;
                    }
                }
                scores.push(score / scale.sqrt());
            }
            selected.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            selected.truncate(self.weights.config.dsa_top_k);
            selected.sort_unstable();
        }
        let rep = h / kvh;
        let scale = (hd as f32).sqrt().recip();
        let mut out = vec![0.0; h * hd];
        for head in 0..h {
            let kh = head / rep;
            let qh = &q[head * hd..(head + 1) * hd];
            let mut scores = Vec::with_capacity(selected.len());
            let mut mx = f32::NEG_INFINITY;
            for &p in &selected {
                let krow = state.kv_k[b.index].row(p);
                let kk = &krow[kh * hd..(kh + 1) * hd];
                let s = qh.iter().zip(kk).map(|(a, c)| a * c).sum::<f32>() * scale;
                mx = mx.max(s);
                scores.push(s);
            }
            let z = scores
                .iter_mut()
                .map(|s| {
                    *s = (*s - mx).exp();
                    *s
                })
                .sum::<f32>();
            for (i, s) in scores.into_iter().enumerate() {
                let p = selected[i];
                let vrow = state.kv_v[b.index].row(p);
                let vv = &vrow[kh * hd..(kh + 1) * hd];
                for d in 0..hd {
                    out[head * hd + d] += s / z * vv[d];
                }
            }
        }
        self.project(b.matrix("attn_output.weight")?, &out)
    }

    fn gdp(&self, state: &mut State, b: &BlockWeights, x: &[f32]) -> Result<Vec<f32>> {
        let qh = self.weights.config.gdp_qk_heads;
        let vh = self.weights.config.gdp_v_heads;
        let qd = self.weights.config.gdp_qk_head_dim;
        let vd = self.weights.config.gdp_v_head_dim;
        let nh = self.weights.config.gdp_num_householder;
        let q_raw = self.project(b.matrix("gdp_q.weight")?, x)?;
        let k_raw = self.project(b.matrix("gdp_k.weight")?, x)?;
        let v_raw = self.project(b.matrix("gdp_v.weight")?, x)?;
        let mut q = conv_silu(
            &mut state.gdp_q_hist[b.index],
            &q_raw,
            &b.matrix("gdp_q_conv.weight")?.dense_f32(&self.gpu)?,
            self.weights.config.gdp_conv_kernel,
        );
        let mut k = conv_silu(
            &mut state.gdp_k_hist[b.index],
            &k_raw,
            &b.matrix("gdp_k_conv.weight")?.dense_f32(&self.gpu)?,
            self.weights.config.gdp_conv_kernel,
        );
        let v = conv_silu(
            &mut state.gdp_v_hist[b.index],
            &v_raw,
            &b.matrix("gdp_v_conv.weight")?.dense_f32(&self.gpu)?,
            self.weights.config.gdp_conv_kernel,
        );
        let q_scale = (qd as f32).sqrt().recip();
        for head in 0..qh {
            let qh_slice = &mut q[head * qd..(head + 1) * qd];
            let norm = qh_slice.iter().map(|z| z * z).sum::<f32>().sqrt().max(1e-6);
            for z in qh_slice {
                *z *= q_scale / norm;
            }
            for u in 0..nh {
                let kh = &mut k[(head * nh + u) * qd..(head * nh + u + 1) * qd];
                let norm = kh.iter().map(|z| z * z).sum::<f32>().sqrt().max(1e-6);
                for z in kh {
                    *z /= norm;
                }
            }
        }
        let decay = self.project(b.matrix("gdp_decay.weight")?, x)?;
        let beta = self.project(b.matrix("gdp_beta.weight")?, x)?;
        let gate = self.project(b.matrix("gdp_gate.weight")?, x)?;
        let mut out = vec![0.0; vh * vd];
        let group = vh / qh;
        for h in 0..vh {
            let mut s = state.gdp[b.index][h * qd * vd..(h + 1) * qd * vd].to_vec();
            let a_log = self.vector(b.vector("gdp_a_log.weight")?)?[h];
            let dt_bias = self.vector(b.vector("gdp_dt_bias.weight")?)?[h];
            let softplus =
                (decay[h] + dt_bias).max(0.0) + (-(decay[h] + dt_bias).abs()).exp().ln_1p();
            let mut log_decay = -a_log.exp() * softplus;
            if log_decay < self.weights.config.gdp_decay_lower_bound {
                log_decay = self.weights.config.gdp_decay_lower_bound;
            }
            let d = log_decay.exp();
            for z in &mut s {
                *z *= d;
            }
            let qhead = h / group;
            for u in 0..nh {
                let ku = &k[(qhead * nh + u) * qd..(qhead * nh + u + 1) * qd];
                let vu = &v[(h * nh + u) * vd..(h * nh + u + 1) * vd];
                let bw = sigmoid(beta[h * nh + u]);
                for j in 0..vd {
                    let pred = (0..qd).map(|i| s[i * vd + j] * ku[i]).sum::<f32>();
                    let diff = (vu[j] - pred) * bw;
                    for i in 0..qd {
                        s[i * vd + j] += ku[i] * diff;
                    }
                }
            }
            let qv = &q[qhead * qd..(qhead + 1) * qd];
            for j in 0..vd {
                out[h * vd + j] = (0..qd).map(|i| s[i * vd + j] * qv[i]).sum();
            }
            state.gdp[b.index][h * qd * vd..(h + 1) * qd * vd].copy_from_slice(&s);
        }
        let mut gated = out
            .iter()
            .zip(gate.iter())
            .map(|(a, g)| a * *g * sigmoid(*g))
            .collect::<Vec<_>>();
        let on = self.vector(b.vector("gdp_o_norm.weight")?)?;
        for h in 0..qh {
            let start = h * (gated.len() / qh);
            let end = start + gated.len() / qh;
            let n = rms(
                &gated[start..end],
                &on[start..end],
                self.weights.config.rms_norm_eps,
            );
            gated[start..end].copy_from_slice(&n);
        }
        self.project(b.matrix("gdp_out.weight")?, &gated)
    }

    fn moe(&self, b: &BlockWeights, router_x: &[f32], shared_x: &[f32]) -> Result<Vec<f32>> {
        let logits = self.project(b.matrix("ffn_gate_inp.weight")?, router_x)?;
        let bias = self.vector(b.vector("ffn_exp_probs_b")?)?;
        let mut ids = (0..logits.len()).collect::<Vec<_>>();
        ids.sort_by(|&a, &b| {
            let sb = sigmoid(logits[b]) + bias[b];
            let sa = sigmoid(logits[a]) + bias[a];
            sb.total_cmp(&sa).then(a.cmp(&b))
        });
        ids.truncate(self.weights.config.expert_used_count);
        let latent = self.project(b.matrix("moe_down_proj.weight")?, router_x)?;
        let mut acc = vec![0.0; self.weights.config.expert_latent_dim];
        let ws = ids.iter().map(|&i| sigmoid(logits[i])).collect::<Vec<_>>();
        let z = ws.iter().sum::<f32>();
        for (slot, &id) in ids.iter().enumerate() {
            let mut h = self.project(
                &b.expert_up
                    .as_ref()
                    .context("missing Mistral expert up bank")?[id],
                &latent,
            )?;
            sqrelu(&mut h, self.weights.config.squared_relu_tanh_clamp_scale);
            let y = self.project(
                &b.expert_down
                    .as_ref()
                    .context("missing Mistral expert down bank")?[id],
                &h,
            )?;
            let w = self.weights.config.expert_weight_scale * ws[slot] / z;
            for d in 0..acc.len() {
                acc[d] += w * y[d];
            }
        }
        let an = self.vector(b.vector("moe_up_norm.weight")?)?;
        let rn = rms(&acc, &an, self.weights.config.rms_norm_eps);
        let mut out = self.project(b.matrix("moe_up_proj.weight")?, &rn)?;
        let mut sh = self.project(b.matrix("ffn_up_shexp.weight")?, shared_x)?;
        sqrelu(&mut sh, self.weights.config.squared_relu_tanh_clamp_scale);
        let shared = self.project(b.matrix("ffn_down_shexp.weight")?, &sh)?;
        for (a, s) in out.iter_mut().zip(shared) {
            *a += s;
        }
        Ok(out)
    }

    fn token(&mut self, state: &mut State, token: u32) -> Result<Vec<f32>> {
        // Runner owns one causal token history for the experimental sidecar.
        // Production Mistral execution does not consult it when the option is absent.
        self.sand_tokens.push(token);
        let emb = self.embedding(token)?;
        // Wide residual streams are per-token activations. GDP/KV histories
        // live in their dedicated state arrays; do not carry the previous
        // token's residual into the next forward pass.
        for r in state
            .residual
            .chunks_exact_mut(self.weights.config.hidden_size)
        {
            r.copy_from_slice(&emb);
        }
        for index in 0..self.weights.blocks.len() {
            // The immutable weight archive is never mutated; this keeps the
            // optional experimental sidecar state mutable during the walk.
            let b = unsafe { &*self.weights.blocks.as_ptr().add(index) };
            let _ = self.block_forward(state, b, &emb)?;
        }
        let e = self.weights.config.hidden_size;
        let read = self.vector(&self.weights.output_wide_read)?;
        let mut h = vec![0.0; e];
        for k in 0..self.weights.config.wide_residual_count {
            let w = sigmoid(*read.get(k).unwrap_or(&0.0));
            for d in 0..e {
                h[d] += w * state.residual[k * e + d];
            }
        }
        let norm = rms(
            &h,
            &self.vector(&self.weights.output_norm)?,
            self.weights.config.rms_norm_eps,
        );
        state.position += 1;
        self.project(&self.weights.output, &norm)
    }

    fn device_project(
        &self,
        device: &mut RequestState,
        matrix: &Matrix,
        input: DeviceInput,
        input_len: usize,
    ) -> Result<()> {
        let source = match input {
            DeviceInput::Normalized => &device.normalized,
            DeviceInput::Projection => &device.projection,
            DeviceInput::MoeLatent => &device.moe_latent,
            DeviceInput::MoeHidden => &device.moe_hidden,
            DeviceInput::MoeSharedHidden => &device.moe_shared_hidden,
        };
        ensure!(
            input_len == matrix.input() && source.len() >= input_len,
            "device projection input mismatch: requested {input_len}, matrix expects {}, source has {}",
            matrix.input(),
            source.len()
        );
        self.gpu
            .mistral5_f32_to_f16(source, &mut device.f16_input, input_len)?;
        matrix.apply(
            &self.gpu,
            &device.f16_input,
            &mut device.projection,
            1,
            &mut self.scratch.borrow_mut(),
        )
    }

    fn device_vector<'a>(&self, b: &'a BlockWeights, name: &str) -> Result<&'a CudaSlice<f32>> {
        b.device_vectors
            .get(name)
            .with_context(|| format!("missing device Mistral block {} vector {name}", b.index))
    }

    fn device_write(
        &self,
        device: &mut RequestState,
        b: &BlockWeights,
        value: DeviceValue<'_>,
        extra: Option<&CudaSlice<f32>>,
        routed: bool,
    ) -> Result<()> {
        let write = self.device_vector(b, if routed || b.mixer == '-' {
            "ffn_write.weight"
        } else {
            "attn_write.weight"
        })?;
        let retain = self.device_vector(b, if routed || b.mixer == '-' {
            "ffn_retain.weight"
        } else {
            "attn_retain.weight"
        })?;
        let value = match value {
            DeviceValue::Projection => &device.projection,
            DeviceValue::External(value) => value,
        };
        self.gpu.mistral5_wide_write(
            &mut device.residual,
            value,
            extra,
            write,
            retain,
            self.weights.config.hidden_size,
            self.weights.config.wide_residual_count,
            self.weights.config.wide_residual_max_forget,
        )
    }

    fn device_gdp(
        &self,
        device: &mut RequestState,
        b: &BlockWeights,
    ) -> Result<()> {
        let config = &self.weights.config;
        let mut gdp = device.gdp[b.index].take().context("missing GDP device state")?;
        let result = (|| {
        let qdim = config.gdp_qk_heads * config.gdp_qk_head_dim;
        let kdim = config.gdp_qk_heads * config.gdp_num_householder * config.gdp_qk_head_dim;
        let vdim = config.gdp_v_heads * config.gdp_num_householder * config.gdp_v_head_dim;
        self.device_project(device, b.matrix("gdp_q.weight")?, DeviceInput::Normalized, config.hidden_size)?;
        self.gpu.copy_view(&device.projection.slice(..qdim), &mut gdp.q_raw)?;
        self.device_project(device, b.matrix("gdp_k.weight")?, DeviceInput::Normalized, config.hidden_size)?;
        self.gpu.copy_view(&device.projection.slice(..kdim), &mut gdp.k_raw)?;
        self.device_project(device, b.matrix("gdp_v.weight")?, DeviceInput::Normalized, config.hidden_size)?;
        self.gpu.copy_view(&device.projection.slice(..vdim), &mut gdp.v_raw)?;
        self.gpu.mistral5_conv1d_silu(
            &mut gdp.q, &mut gdp.q_history, &gdp.q_raw, &gdp.q_conv, qdim, config.gdp_conv_kernel,
        )?;
        self.gpu.mistral5_conv1d_silu(
            &mut gdp.k, &mut gdp.k_history, &gdp.k_raw, &gdp.k_conv, kdim, config.gdp_conv_kernel,
        )?;
        self.gpu.mistral5_conv1d_silu(
            &mut gdp.v, &mut gdp.v_history, &gdp.v_raw, &gdp.v_conv, vdim, config.gdp_conv_kernel,
        )?;
        self.device_project(device, b.matrix("gdp_decay.weight")?, DeviceInput::Normalized, config.hidden_size)?;
        self.gpu.copy_view(&device.projection.slice(..config.gdp_v_heads), &mut gdp.decay)?;
        self.device_project(device, b.matrix("gdp_beta.weight")?, DeviceInput::Normalized, config.hidden_size)?;
        self.gpu.copy_view(
            &device.projection.slice(..config.gdp_v_heads * config.gdp_num_householder),
            &mut gdp.beta,
        )?;
        self.device_project(device, b.matrix("gdp_gate.weight")?, DeviceInput::Normalized, config.hidden_size)?;
        self.gpu.copy_view(
            &device.projection.slice(..config.gdp_v_heads * config.gdp_v_head_dim),
            &mut gdp.gate,
        )?;
        self.gpu.mistral5_gdp_scan(
            &mut gdp.output,
            &mut gdp.recurrent,
            &gdp.q,
            &gdp.k,
            &gdp.v,
            &gdp.decay,
            &gdp.beta,
            &gdp.a_log,
            &gdp.dt_bias,
            config.gdp_qk_heads,
            config.gdp_v_heads,
            config.gdp_qk_head_dim,
            config.gdp_v_head_dim,
            config.gdp_num_householder,
            config.gdp_decay_lower_bound,
        )?;
        let output_len = gdp.output.len();
        self.gpu.mistral5_silu_mul(&mut gdp.output, &gdp.gate, output_len)?;
        self.gpu.mistral5_grouped_rms(
            &mut gdp.output,
            &gdp.norm_weight,
            config.gdp_qk_heads,
            output_len / config.gdp_qk_heads,
            config.rms_norm_eps,
        )?;
        self.device_project(device, b.matrix("gdp_out.weight")?, DeviceInput::Projection, output_len)?;
        self.device_write(device, b, DeviceValue::Projection, None, false)
        })();
        device.gdp[b.index] = Some(gdp);
        result
    }

    fn device_dense(&self, device: &mut RequestState, b: &BlockWeights, hidden: usize) -> Result<()> {
        self.device_project(device, b.matrix("ffn_up.weight")?, DeviceInput::Normalized, hidden)?;
        let up_len = b.matrix("ffn_up.weight")?.output();
        self.gpu.mistral5_sqrelu(&mut device.projection, up_len, self.weights.config.squared_relu_tanh_clamp_scale)?;
        self.device_project(device, b.matrix("ffn_down.weight")?, DeviceInput::Projection, up_len)?;
        self.device_write(device, b, DeviceValue::Projection, None, false)
    }

    fn device_expert(
        &self,
        device: &mut RequestState,
        up: &Matrix,
        down: &Matrix,
        expert_hidden: usize,
    ) -> Result<()> {
        let config = &self.weights.config;
        self.device_project(device, up, DeviceInput::MoeLatent, config.expert_latent_dim)?;
        self.gpu.copy_view(
            &device.projection.slice(..expert_hidden),
            &mut device.moe_hidden.slice_mut(..expert_hidden),
        )?;
        self.gpu.mistral5_sqrelu(
            &mut device.moe_hidden,
            expert_hidden,
            config.squared_relu_tanh_clamp_scale,
        )?;
        self.device_project(device, down, DeviceInput::MoeHidden, expert_hidden)?;
        self.gpu.copy_view(
            &device.projection.slice(..config.expert_latent_dim),
            &mut device.moe_y,
        )
    }

    fn device_moe_tail(
        &self,
        device: &mut RequestState,
        b: &BlockWeights,
        expert_hidden: usize,
        shared_hidden: usize,
    ) -> Result<()> {
        let config = &self.weights.config;
        let up_ptrs = b.expert_up_ptrs.as_ref().context("missing fused Mistral expert up pointers")?;
        let down_ptrs = b.expert_down_ptrs.as_ref().context("missing fused Mistral expert down pointers")?;
        self.gpu.mistral5_mxfp4_expert_up(
            &mut device.moe_hidden,
            &device.moe_latent,
            up_ptrs,
            &device.expert_ids,
            config.expert_used_count,
            config.expert_latent_dim,
            expert_hidden,
            config.squared_relu_tanh_clamp_scale,
        )?;
        self.gpu.mistral5_q2k_expert_down(
            &mut device.moe_acc,
            &device.moe_hidden,
            down_ptrs,
            &device.expert_ids,
            &device.expert_weights,
            config.expert_used_count,
            expert_hidden,
            config.expert_latent_dim,
        )?;
        let up_norm = self.device_vector(b, "moe_up_norm.weight")?;
        self.gpu.mistral5_rms_f32(&mut device.normalized, &device.moe_acc, up_norm, config.expert_latent_dim, config.rms_norm_eps)?;
        self.device_project(device, b.matrix("moe_up_proj.weight")?, DeviceInput::Normalized, config.expert_latent_dim)?;
        self.gpu.copy_view(&device.projection.slice(..config.hidden_size), &mut device.moe_main_out)?;
        let shared_read = self.device_vector(b, "ffn_read.weight")?;
        let shared_norm = self.device_vector(b, "ffn_norm.weight")?;
        self.gpu.mistral5_wide_read_rms(&mut device.normalized, &device.residual, shared_read, shared_norm, config.hidden_size, config.wide_residual_count, config.rms_norm_eps)?;
        self.device_project(device, b.matrix("ffn_up_shexp.weight")?, DeviceInput::Normalized, config.hidden_size)?;
        self.gpu.copy_view(&device.projection.slice(..shared_hidden), &mut device.moe_shared_hidden)?;
        self.gpu.mistral5_sqrelu(&mut device.moe_shared_hidden, shared_hidden, config.squared_relu_tanh_clamp_scale)?;
        self.device_project(device, b.matrix("ffn_down_shexp.weight")?, DeviceInput::MoeSharedHidden, shared_hidden)?;
        self.gpu.copy_view(&device.projection.slice(..config.hidden_size), &mut device.moe_shared_out)?;
        self.gpu.copy_view(&device.moe_main_out, &mut device.projection)?;
        self.gpu.mistral5_axpy(&mut device.projection, &device.moe_shared_out, 1.0, config.hidden_size)?;
        self.device_write(device, b, DeviceValue::Projection, None, true)
    }

    fn device_moe(&self, device: &mut RequestState, b: &BlockWeights) -> Result<()> {
        let config = &self.weights.config;
        let up_bank = b.expert_up.as_ref().context("missing Mistral expert up bank")?;
        let down_bank = b.expert_down.as_ref().context("missing Mistral expert down bank")?;
        ensure!(up_bank.len() == config.expert_count && down_bank.len() == config.expert_count);
        let expert_hidden = up_bank[0].output();
        let shared_hidden = b.matrix("ffn_up_shexp.weight")?.output();

        self.device_project(device, b.matrix("ffn_gate_inp.weight")?, DeviceInput::Normalized, config.hidden_size)?;
        self.gpu.copy_view(&device.projection.slice(..config.expert_count), &mut device.moe_router)?;
        let logits = self.gpu.download(&device.moe_router)?;
        let bias = b.vector("ffn_exp_probs_b")?;
        let mut ids = (0..config.expert_count).collect::<Vec<_>>();
        ids.sort_by(|&a, &b| {
            let sb = sigmoid(logits[b]) + bias[b];
            let sa = sigmoid(logits[a]) + bias[a];
            sb.total_cmp(&sa).then(a.cmp(&b))
        });
        ids.truncate(config.expert_used_count);
        let weights = ids.iter().map(|&i| sigmoid(logits[i])).collect::<Vec<_>>();
        let total = weights.iter().sum::<f32>().max(1e-8);
        let ids_i32 = ids.iter().map(|&i| i as i32).collect::<Vec<_>>();
        let scaled_weights = weights
            .iter()
            .map(|w| config.expert_weight_scale * *w / total)
            .collect::<Vec<_>>();
        self.gpu.upload_view(&ids_i32, &mut device.expert_ids.slice_mut(..ids_i32.len()))?;
        self.gpu.upload_view(&scaled_weights, &mut device.expert_weights.slice_mut(..scaled_weights.len()))?;

        self.device_project(device, b.matrix("moe_down_proj.weight")?, DeviceInput::Normalized, config.hidden_size)?;
        self.gpu.copy_view(&device.projection.slice(..config.expert_latent_dim), &mut device.moe_latent)?;
        if b.expert_up_ptrs.is_some() && b.expert_down_ptrs.is_some() {
            if device.graphs[b.index].is_none() {
                if let Some(graph) = self.gpu.capture(|| self.device_moe_tail(device, b, expert_hidden, shared_hidden))? {
                    device.graphs[b.index] = Some(graph);
                } else {
                    self.device_moe_tail(device, b, expert_hidden, shared_hidden)?;
                }
            }
            if let Some(graph) = &device.graphs[b.index] {
                graph.launch()?;
            }
        } else {
            anyhow::bail!("Mistral fused expert pointer tables are unavailable");
        }
        Ok(())
    }

    fn attention_device(
        &self,
        device: &mut RequestState,
        state: &mut State,
        b: &BlockWeights,
    ) -> Result<Vec<f32>> {
        let config = &self.weights.config;
        self.device_project(device, b.matrix("attn_q.weight")?, DeviceInput::Normalized, config.hidden_size)?;
        let q = self.gpu.download_prefix(&device.projection, b.matrix("attn_q.weight")?.output())?;
        self.device_project(device, b.matrix("attn_k.weight")?, DeviceInput::Normalized, config.hidden_size)?;
        let k = self.gpu.download_prefix(&device.projection, b.matrix("attn_k.weight")?.output())?;
        self.device_project(device, b.matrix("attn_v.weight")?, DeviceInput::Normalized, config.hidden_size)?;
        let v = self.gpu.download_prefix(&device.projection, b.matrix("attn_v.weight")?.output())?;
        state.kv_k[b.index].push(&k);
        state.kv_v[b.index].push(&v);
        let h = config.num_attention_heads;
        let kvh = config.num_key_value_heads;
        let hd = config.head_dim;
        let len = state.position + 1;
        let rep = h / kvh;
        let scale = (hd as f32).sqrt().recip();
        let selected = 0..len;
        let mut out = vec![0.0; h * hd];
        for head in 0..h {
            let kh = head / rep;
            let qh = &q[head * hd..(head + 1) * hd];
            let mut scores = Vec::with_capacity(len);
            let mut mx = f32::NEG_INFINITY;
            for p in selected.clone() {
                let krow = state.kv_k[b.index].row(p);
                let kk = &krow[kh * hd..(kh + 1) * hd];
                let s = qh.iter().zip(kk).map(|(a, c)| a * c).sum::<f32>() * scale;
                mx = mx.max(s);
                scores.push(s);
            }
            let z = scores.iter_mut().map(|s| { *s = (*s - mx).exp(); *s }).sum::<f32>();
            for (i, s) in scores.into_iter().enumerate() {
                let vrow = state.kv_v[b.index].row(i);
                let vv = &vrow[kh * hd..(kh + 1) * hd];
                for d in 0..hd { out[head * hd + d] += s / z * vv[d]; }
            }
        }
        Ok(out)
    }

    fn device_token(
        &mut self,
        state: &mut State,
        device: &mut RequestState,
        token: u32,
    ) -> Result<Vec<f32>> {
        let hidden = self.weights.config.hidden_size;
        let streams = self.weights.config.wide_residual_count;
        let Matrix::Packed(weight) = &self.weights.embedding else {
            anyhow::bail!("Mistral embedding must be packed")
        };
        let ids = self.gpu.upload(&[token as i32])?;
        weight.gather_rows(&self.gpu, &ids, &mut device.f16_input)?;
        self.gpu.mistral5_f16_to_f32(&device.f16_input, &mut device.normalized, hidden)?;
        for stream in 0..streams {
            self.gpu.copy_view(
                &device.normalized.slice(..hidden),
                &mut device.residual.slice_mut(stream * hidden..(stream + 1) * hidden),
            )?;
        }
        for index in 0..self.weights.blocks.len() {
            let b = &self.weights.blocks[index];
            let read = self.device_vector(b, if b.mixer == '*' || b.mixer == 'M' {
                "attn_read.weight"
            } else {
                "ffn_read.weight"
            })?;
            let norm = b.device_vectors.get(if b.mixer == '*' || b.mixer == 'M' {
                "attn_norm.weight"
            } else {
                "ffn_norm.weight"
            }).context("missing Mistral norm vector")?;
            self.gpu.mistral5_wide_read_rms(
                &mut device.normalized,
                &device.residual,
                read,
                norm,
                hidden,
                streams,
                self.weights.config.rms_norm_eps,
            )?;
            if b.mixer == 'M' {
                if device.graphs[index].is_none() {
                    if let Some(graph) = self.gpu.capture(|| self.device_gdp(device, b))? {
                        device.graphs[index] = Some(graph);
                    } else {
                        self.device_gdp(device, b)?;
                    }
                }
                if let Some(graph) = &device.graphs[index] {
                    graph.launch()?;
                }
                continue;
            }
            if b.mixer == '-' && !b.routed_ffn {
                if device.graphs[index].is_none() {
                    if let Some(graph) = self.gpu.capture(|| self.device_dense(device, b, hidden))? {
                        device.graphs[index] = Some(graph);
                    } else {
                        self.device_dense(device, b, hidden)?;
                    }
                }
                if let Some(graph) = &device.graphs[index] {
                    graph.launch()?;
                }
                continue;
            }
            // DSA and routed MoE are still executed by the tested reference
            // helpers, but only their narrow boundary crosses PCIe. This keeps
            // the recurrent/dense majority on the native graph while their
            // dedicated kernels are added incrementally.
            if b.routed_ffn {
                let router_read = self.device_vector(b, "moe_sc_read.weight")?;
                let router_norm = self.device_vector(b, "moe_sc_norm.weight")?;
                self.gpu.mistral5_wide_read_rms(
                    &mut device.normalized,
                    &device.residual,
                    router_read,
                    router_norm,
                    hidden,
                    streams,
                    self.weights.config.rms_norm_eps,
                )?;
                self.device_moe(device, b)?;
                continue;
            }
            let out = if b.mixer == '*' {
                self.attention_device(device, state, b)?
            } else {
                let nx = self.gpu.download(&device.normalized)?;
                self.attention(state, b, &nx)?
            };
            let out_device = self.gpu.upload(&out)?;
            self.device_write(device, b, DeviceValue::External(&out_device), None, b.routed_ffn)?;
        }
        self.gpu.mistral5_wide_read_rms(
            &mut device.normalized,
            &device.residual,
            &self.weights.output_wide_read_device,
            &self.weights.output_norm_device,
            hidden,
            streams,
            self.weights.config.rms_norm_eps,
        )?;
        self.device_project(device, &self.weights.output, DeviceInput::Normalized, hidden)?;
        state.position += 1;
        device.position += 1;
        self.gpu.download_prefix(&device.projection, self.weights.output.output())
    }

    pub fn schedule(
        &mut self,
        live: &[RequestId],
        restore: &[(RequestId, SnapshotKey)],
        retained: &[SnapshotKey],
    ) -> Result<()> {
        self.states.retain(|id, _| live.contains(id));
        self.device_states.retain(|id, _| live.contains(id));
        for &id in live {
            let fresh = self.new_state();
            self.states.entry(id).or_insert(fresh);
            if !self.device_states.contains_key(&id) {
                self.device_states.insert(
                    id,
                    RequestState::new(&self.gpu, &self.weights, self.context, self.cache_mode)?,
                );
            }
        }
        for &(id, key) in restore {
            let saved = self
                .saved
                .get(&key)
                .context("missing Mistral prefix state")?;
            self.states.insert(id, saved.clone());
            let saved_device = self
                .saved_device
                .get(&key)
                .context("missing Mistral device prefix state")?
                .snapshot(&self.gpu, &self.weights, self.context)?;
            self.device_states.insert(id, saved_device);
        }
        self.saved.retain(|k, _| retained.contains(k));
        self.saved_device.retain(|k, _| retained.contains(k));
        Ok(())
    }

    pub fn snapshot(&mut self, key: SnapshotKey) -> Result<()> {
        let state = self
            .states
            .get(&key.request)
            .context("missing Mistral request")?;
        self.saved.insert(key, state.clone());
        let device = self
            .device_states
            .get(&key.request)
            .context("missing Mistral device request")?;
        self.saved_device
            .insert(key, device.snapshot(&self.gpu, &self.weights, self.context)?);
        Ok(())
    }

    pub fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
        let mut out = Vec::new();
        for item in &batch.items {
            let mut state = self
                .states
                .remove(&item.id)
                .unwrap_or_else(|| self.new_state());
            let mut device = self
                .device_states
                .remove(&item.id)
                .unwrap_or(RequestState::new(
                    &self.gpu,
                    &self.weights,
                    self.context,
                    self.cache_mode,
                )?);
            let mut logits = Vec::new();
            for &token in &item.tokens {
                logits = self.device_token(&mut state, &mut device, token)?;
            }
            self.states.insert(item.id, state);
            self.device_states.insert(item.id, device);
            if item.logits {
                out.push((item.id, logits));
            }
            if let Some(key) = item.snapshot_key() {
                self.snapshot(key)?;
            }
        }
        Ok(out)
    }
}

enum DeviceInput {
    Normalized,
    Projection,
    MoeLatent,
    MoeHidden,
    MoeSharedHidden,
}

enum DeviceValue<'a> {
    Projection,
    External(&'a CudaSlice<f32>),
}

impl Clone for State {
    fn clone(&self) -> Self {
        Self {
            position: self.position,
            residual: self.residual.clone(),
            kv_k: self.kv_k.clone(),
            kv_v: self.kv_v.clone(),
            idx_k: self.idx_k.clone(),
            gdp: self.gdp.clone(),
            gdp_q_hist: self.gdp_q_hist.clone(),
            gdp_k_hist: self.gdp_k_hist.clone(),
            gdp_v_hist: self.gdp_v_hist.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{CacheMode, KvCache, conv_silu, parse_pattern};

    #[test]
    fn parses_hybrid_markers_and_e_suffix() {
        assert_eq!(
            parse_pattern("M-M*E-", 5).unwrap(),
            vec![
                (0, 'M', false),
                (1, '-', false),
                (2, 'M', false),
                (3, '*', true),
                (4, '-', false)
            ]
        );
    }

    #[test]
    fn kv_cache_round_trips_selected_precisions() {
        for mode in [CacheMode::F32, CacheMode::F16, CacheMode::Fp8KvFp16Dsa] {
            let mut cache = KvCache::new(mode, 4, 2);
            cache.push(&[0.25, -1.5, 2.0, 0.0]);
            cache.push(&[1.0, 0.5, -0.75, 3.0]);
            let row = cache.row(1);
            let tolerance = if mode == CacheMode::Fp8KvFp16Dsa {
                0.03
            } else {
                0.002
            };
            assert!(
                row.iter()
                    .zip([1.0, 0.5, -0.75, 3.0])
                    .all(|(a, b)| (*a - b).abs() <= tolerance)
            );
        }
    }

    #[test]
    fn gdp_short_convolution_keeps_history_order() {
        let mut history = vec![0.0; 4];
        let weights = vec![0.25, 0.5, 1.0, 0.25, 0.5, 1.0];
        let first = conv_silu(&mut history, &[2.0, 4.0], &weights, 3);
        let second = conv_silu(&mut history, &[1.0, 3.0], &weights, 3);
        assert!(first[0] > 1.7 && first[1] > 3.8);
        assert!(second[0] > first[0] * 0.5 && second[1] > first[1] * 0.5);
    }
}
