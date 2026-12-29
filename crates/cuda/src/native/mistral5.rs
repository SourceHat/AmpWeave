//! Native Mistral 5 weight loading and execution building blocks.
//!
//! This module intentionally contains only AmpWeave code.  The GGUF contract
//! is described by `ampweave_core::gguf::mistral5`; model-specific deployment
//! policy belongs to callers, not this public engine.

#[path = "mistral5_mtp.rs"]
mod mtp;
#[path = "mistral5_prefill.rs"]
mod prefill;

use super::{
    Gpu,
    gguf::{PackedLinear, Q8Planes},
    mistral5_device::RequestState,
};
use ampweave_core::{
    ampweave::vision::ImageInput,
    chat::ChatTokenizer,
    gguf::{
        Archive, WeightType,
        mistral5::{CacheMode, Config},
    },
    scheduler::{Batch, RequestId, ScoreRow, SnapshotKey},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DevicePtr};
use half::{bf16, f16};
use std::{cell::RefCell, collections::BTreeMap, sync::Arc};

/// A projection in the native Mistral graph.  Quantized matrices stay packed
/// on device; small dense matrices (norms, routers and control gates) are
/// converted to FP16/FP32 once while loading.
pub enum Matrix {
    Packed(PackedLinear),
    Planar(Q8Planes),
    Dense(CudaSlice<u16>, usize, usize, Vec<f32>),
    DenseF32(CudaSlice<f32>, CudaSlice<u16>, usize, usize, Vec<f32>),
}

impl Matrix {
    pub fn input(&self) -> usize {
        match self {
            Self::Packed(w) => w.input_size(),
            Self::Planar(w) => w.k,
            Self::Dense(_, k, _, _) => *k,
            Self::DenseF32(_, _, k, _, _) => *k,
        }
    }

    pub fn output(&self) -> usize {
        match self {
            Self::Packed(w) => w.output_size(),
            Self::Planar(w) => w.n,
            Self::Dense(_, _, n, _) => *n,
            Self::DenseF32(_, _, _, n, _) => *n,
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
            Self::Planar(_) => anyhow::bail!("planar Q8 expects FP32 activations"),
            Self::Packed(weight) => weight.apply(gpu, input, output, rows, dense_scratch),
            Self::Dense(weight, k, n, _) => {
                ensure!(*k == self.input() && *n == self.output());
                gpu.gemm(input, weight, output, (rows, *k, *n), true, true)
            }
            Self::DenseF32(_, weight, k, n, _) => {
                ensure!(*k == self.input() && *n == self.output());
                gpu.gemm(input, weight, output, (rows, *k, *n), true, true)
            }
        }
    }

    pub(crate) fn dense_f32(&self, gpu: &Gpu) -> Result<Vec<f32>> {
        let values = match self {
            Self::Dense(_, _, _, values) | Self::DenseF32(_, _, _, _, values) => values,
            Self::Packed(_) | Self::Planar(_) => {
                anyhow::bail!("expected dense Mistral control matrix")
            }
        };
        let _ = gpu;
        Ok(values.clone())
    }
}

impl Matrix {
    fn apply_f32(
        &self,
        gpu: &Gpu,
        input: &impl DevicePtr<f32>,
        output: &mut CudaSlice<f32>,
    ) -> Result<bool> {
        match self {
            Self::Packed(_) | Self::Planar(_) => Ok(false),
            Self::DenseF32(weight, _, k, n, _) => {
                ensure!(output.len() >= *n);
                gpu.gemm_f32_any(input, weight, output, (1, *k, *n), true)?;
                Ok(true)
            }
            Self::Dense(..) => Ok(false),
        }
    }
}

/// One Mistral hybrid block.  Optional fields are selected by the validated
/// hybrid pattern (`M` GDP, `*` attention, `-` dense FFN, `ME` routed FFN).
pub struct BlockWeights {
    pub index: usize,
    pub mixer: char,
    pub routed_ffn: bool,
    pub matrices: BTreeMap<String, Matrix>,
    // Immutable controls used to initialize per-request GDP state.
    pub vectors: BTreeMap<String, Vec<f32>>,
    /// Device copies used by the native graph.
    pub device_vectors: BTreeMap<String, CudaSlice<f32>>,
    pub expert_up: Option<Vec<Matrix>>,
    pub expert_down: Option<Vec<Matrix>>,
    pub expert_up_ptrs: Option<CudaSlice<u64>>,
    pub expert_down_ptrs: Option<CudaSlice<u64>>,
    pub expert_hidden: usize,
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
    pub mtp: Option<BlockWeights>,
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
    let half = gpu.upload(&words)?;
    if t.ty == WeightType::F32 {
        Ok(Matrix::DenseF32(gpu.upload(&values)?, half, k, n, values))
    } else {
        Ok(Matrix::Dense(half, k, n, values))
    }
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
        let raw = PackedLinear::upload(gpu, t.ty, k, n, &packed)?;
        if t.ty == WeightType::Q8_0
            && name != "token_embd.weight"
            && std::env::var("AMPWEAVE_Q8_FAST").as_deref() != Ok("0")
        {
            return Ok(Matrix::Planar(Q8Planes::from_linear(gpu, &raw)?));
        }
        return Ok(Matrix::Packed(raw));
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
        let mut mtp = None;
        let mut pattern = parse_pattern(&config.hybrid_layer_pattern, config.block_count)?;
        if config.nextn_predict_layers != 0 {
            pattern.push((config.block_count, '*', true));
        }
        for (index, mixer, routed_ffn) in pattern {
            let mut matrices = BTreeMap::new();
            let mut vectors = BTreeMap::new();
            let mut expert_up = None;
            let mut expert_down = None;
            let draft = index == config.block_count;
            let prefix = if draft {
                "mtp.".to_owned()
            } else {
                format!("blk.{index}.")
            };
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
            let expert_up_ptrs = expert_up
                .as_ref()
                .map(|bank| {
                    let pointers = bank
                        .iter()
                        .map(|m| match m {
                            Matrix::Packed(weight) => weight.device_address(gpu),
                            Matrix::Dense(..) | Matrix::DenseF32(..) | Matrix::Planar(_) => 0,
                        })
                        .collect::<Vec<_>>();
                    gpu.upload(&pointers)
                })
                .transpose()?;
            let expert_down_ptrs = expert_down
                .as_ref()
                .map(|bank| {
                    let pointers = bank
                        .iter()
                        .map(|m| match m {
                            Matrix::Packed(weight) => weight.device_address(gpu),
                            Matrix::Dense(..) | Matrix::DenseF32(..) | Matrix::Planar(_) => 0,
                        })
                        .collect::<Vec<_>>();
                    gpu.upload(&pointers)
                })
                .transpose()?;
            let expert_hidden = expert_up.as_ref().map(|bank| bank[0].output()).unwrap_or(0);
            let block = BlockWeights {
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
                expert_hidden,
            };
            if draft {
                mtp = Some(block);
            } else {
                blocks.push(block);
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
        }))
    }
}

#[cfg(test)]
struct KvCache {
    mode: CacheMode,
    width: usize,
    data: Vec<u8>,
    scales: Vec<f32>,
}

#[cfg(test)]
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
    sand_recipient_tokenizer: Option<Arc<ChatTokenizer>>,
    sand_donor_tokenizer: Option<Arc<ChatTokenizer>>,
    device_states: BTreeMap<RequestId, RequestState>,
    image_rows: BTreeMap<RequestId, Vec<(usize, Vec<f32>)>>,
    saved_device: BTreeMap<SnapshotKey, super::mistral5_device::Checkpoint>,
    scratch: RefCell<CudaSlice<u16>>,
    graphs: bool,
    prefill: Option<prefill::Workspace>,
    chunked: bool,
    mtp_enabled: bool,
}

#[cfg(test)]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        x.exp() / (1.0 + x.exp())
    }
}

#[cfg(test)]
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
    pub fn shared_pool_tokens(&mut self, reserve_bytes: u64) -> Result<usize> {
        let config = &self.weights.config;
        if self.chunked
            && self.sand.is_none()
            && config.gdp_qk_head_dim == 128
            && config.gdp_conv_kernel == 4
            && self.context >= 8
        {
            // Allocate the maximum prefill arena before measuring. In
            // particular, the DSA score tile used to grow after admission.
            let mut workspace =
                prefill::Workspace::new(&self.gpu, &self.weights, self.context.min(512))?;
            workspace.reserve_scores(&self.gpu, config, self.context)?;
            self.prefill = Some(workspace);
        }
        self.gpu.synchronize()?;
        let before = self.gpu.memory()?.0 as u64;
        // Measure a one-token state so dense controls, per-request scores
        // and scratch are charged in addition to recurrent history.
        let sample = RequestState::new(&self.gpu, &self.weights, 1, self.cache_mode)?;
        self.gpu.synchronize()?;
        let state_bytes = before.saturating_sub(self.gpu.memory()?.0 as u64);
        drop(sample);
        self.gpu.synchronize()?;
        let free = before.min(self.gpu.memory()?.0 as u64);
        let tiers = ampweave_core::scheduler::kv_slot_thresholds()?;
        let (pool, _, _) =
            ampweave_core::scheduler::size_slot_pool(self.slots, 0, tiers.as_deref(), |slots| {
                let pool = self.weights.config.shared_pool_tokens(
                    free,
                    reserve_bytes,
                    self.context,
                    slots,
                    self.cache_mode,
                    state_bytes,
                )?;
                Ok((pool, ()))
            })?;
        Ok(pool)
    }

    #[expect(clippy::too_many_arguments)]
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
        if sand.is_some() {
            ensure!(
                sand_recipient_tokenizer.is_some() && sand_donor_tokenizer.is_some(),
                "NemoSand requires both recipient and donor tokenizers"
            );
        }
        let weights = Weights::load(&gpu, archive)?;
        ensure!(context > 0 && context <= weights.config.context_length && slots > 0);
        let max_dense = weights
            .blocks
            .iter()
            .flat_map(|b| b.matrices.values())
            .chain(weights.mtp.iter().flat_map(|b| b.matrices.values()))
            .filter_map(|m| match m {
                Matrix::Dense(_, k, n, _) | Matrix::DenseF32(_, _, k, n, _) => Some(k * n),
                Matrix::Packed(_) | Matrix::Planar(_) => None,
            })
            .max()
            .unwrap_or(1);
        let scratch = gpu.zeros(max_dense.max(1))?;
        Ok(Self {
            gpu,
            weights,
            context,
            slots,
            cache_mode,
            sand,
            sand_recipient_tokenizer,
            sand_donor_tokenizer,
            device_states: BTreeMap::new(),
            image_rows: BTreeMap::new(),
            saved_device: BTreeMap::new(),
            scratch: RefCell::new(scratch),
            graphs: std::env::var("AMPWEAVE_MISTRAL_MOE_GRAPHS").as_deref() != Ok("0"),
            prefill: None,
            chunked: std::env::var("AMPWEAVE_MISTRAL_BATCH").as_deref() == Ok("1"),
            mtp_enabled: false,
        })
    }

    fn device_project(
        &self,
        device: &mut RequestState,
        matrix: &Matrix,
        input: DeviceInput,
        input_len: usize,
    ) -> Result<()> {
        let source_len = match input {
            DeviceInput::Normalized => device.normalized.len(),
            DeviceInput::Projection => device.projection.len(),
            DeviceInput::MoeSharedHidden => device.moe_shared_hidden.len(),
        };
        ensure!(
            input_len == matrix.input() && source_len >= input_len,
            "device projection input mismatch: requested {input_len}, matrix expects {}, source has {}",
            matrix.input(),
            source_len
        );
        // Projection input and output alias. Only the paths consuming FP32
        // directly need a copy; FP16 conversion already breaks the alias.
        let source = match input {
            DeviceInput::Normalized => &device.normalized,
            DeviceInput::Projection => {
                self.gpu.copy_view(
                    &device.projection.slice(..input_len),
                    &mut device.project_input.slice_mut(..input_len),
                )?;
                &device.project_input
            }
            DeviceInput::MoeSharedHidden => &device.moe_shared_hidden,
        };
        if let Matrix::Planar(w) = matrix {
            return w.project(
                &self.gpu,
                source,
                &mut device.projection,
                &mut device.q8_scratch,
            );
        }
        if matrix.apply_f32(&self.gpu, source, &mut device.projection)? {
            return Ok(());
        }
        let source = match input {
            DeviceInput::Normalized => &device.normalized,
            DeviceInput::Projection => &device.projection,
            DeviceInput::MoeSharedHidden => &device.moe_shared_hidden,
        };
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
        extra: Option<&CudaSlice<f32>>,
        routed: bool,
    ) -> Result<()> {
        if b.index == self.weights.blocks.len() {
            return self.gpu.mistral5_axpy(
                &mut device.residual,
                &device.projection,
                1.,
                self.weights.config.hidden_size,
            );
        }
        let write = self.device_vector(
            b,
            if routed || b.mixer == '-' {
                "ffn_write.weight"
            } else {
                "attn_write.weight"
            },
        )?;
        let retain = self.device_vector(
            b,
            if routed || b.mixer == '-' {
                "ffn_retain.weight"
            } else {
                "attn_retain.weight"
            },
        )?;
        let value = &device.projection;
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

    fn device_read(&self, device: &mut RequestState, b: &BlockWeights) -> Result<()> {
        let hidden = self.weights.config.hidden_size;
        let streams = self.weights.config.wide_residual_count;
        let read = self.device_vector(
            b,
            if b.mixer == '*' || b.mixer == 'M' {
                "attn_read.weight"
            } else {
                "ffn_read.weight"
            },
        )?;
        let norm = b
            .device_vectors
            .get(if b.mixer == '*' || b.mixer == 'M' {
                "attn_norm.weight"
            } else {
                "ffn_norm.weight"
            })
            .context("missing Mistral norm vector")?;
        self.gpu.mistral5_wide_read_rms(
            &mut device.normalized,
            &device.residual,
            read,
            norm,
            hidden,
            streams,
            self.weights.config.rms_norm_eps,
        )
    }

    fn device_gdp(&self, device: &mut RequestState, b: &BlockWeights) -> Result<()> {
        let config = &self.weights.config;
        let mut gdp = device.gdp[b.index]
            .take()
            .context("missing GDP device state")?;
        let result = (|| {
            let qdim = config.gdp_qk_heads * config.gdp_qk_head_dim;
            let kdim = config.gdp_qk_heads * config.gdp_num_householder * config.gdp_qk_head_dim;
            let vdim = config.gdp_v_heads * config.gdp_num_householder * config.gdp_v_head_dim;
            let fused_gdp = if std::env::var("AMPWEAVE_MISTRAL_FUSE_QKV").as_deref() != Ok("0") {
                let (mq, mk, mv) = (
                    b.matrix("gdp_q.weight")?,
                    b.matrix("gdp_k.weight")?,
                    b.matrix("gdp_v.weight")?,
                );
                if let (Matrix::Packed(q), Matrix::Packed(k), Matrix::Packed(v)) = (mq, mk, mv) {
                    PackedLinear::q8_project_many(
                        &self.gpu,
                        &[q, k, v],
                        &device.normalized,
                        &mut device.f16_input,
                        &mut [&mut gdp.q_raw, &mut gdp.k_raw, &mut gdp.v_raw],
                    )?
                } else {
                    false
                }
            } else {
                false
            };
            if !fused_gdp {
                self.device_project(
                    device,
                    b.matrix("gdp_q.weight")?,
                    DeviceInput::Normalized,
                    config.hidden_size,
                )?;
                self.gpu
                    .copy_view(&device.projection.slice(..qdim), &mut gdp.q_raw)?;
                self.device_project(
                    device,
                    b.matrix("gdp_k.weight")?,
                    DeviceInput::Normalized,
                    config.hidden_size,
                )?;
                self.gpu
                    .copy_view(&device.projection.slice(..kdim), &mut gdp.k_raw)?;
                self.device_project(
                    device,
                    b.matrix("gdp_v.weight")?,
                    DeviceInput::Normalized,
                    config.hidden_size,
                )?;
                self.gpu
                    .copy_view(&device.projection.slice(..vdim), &mut gdp.v_raw)?;
            }
            self.gpu.mistral5_conv1d_silu(
                &mut gdp.q,
                &mut gdp.q_history,
                &gdp.q_raw,
                &gdp.q_conv,
                qdim,
                config.gdp_conv_kernel,
            )?;
            self.gpu.mistral5_conv1d_silu(
                &mut gdp.k,
                &mut gdp.k_history,
                &gdp.k_raw,
                &gdp.k_conv,
                kdim,
                config.gdp_conv_kernel,
            )?;
            self.gpu.mistral5_conv1d_silu(
                &mut gdp.v,
                &mut gdp.v_history,
                &gdp.v_raw,
                &gdp.v_conv,
                vdim,
                config.gdp_conv_kernel,
            )?;
            self.device_project(
                device,
                b.matrix("gdp_decay.weight")?,
                DeviceInput::Normalized,
                config.hidden_size,
            )?;
            self.gpu.copy_view(
                &device.projection.slice(..config.gdp_v_heads),
                &mut gdp.decay,
            )?;
            self.device_project(
                device,
                b.matrix("gdp_beta.weight")?,
                DeviceInput::Normalized,
                config.hidden_size,
            )?;
            self.gpu.copy_view(
                &device
                    .projection
                    .slice(..config.gdp_v_heads * config.gdp_num_householder),
                &mut gdp.beta,
            )?;
            self.device_project(
                device,
                b.matrix("gdp_gate.weight")?,
                DeviceInput::Normalized,
                config.hidden_size,
            )?;
            self.gpu.copy_view(
                &device
                    .projection
                    .slice(..config.gdp_v_heads * config.gdp_v_head_dim),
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
            self.gpu
                .mistral5_silu_mul(&mut gdp.output, &gdp.gate, output_len)?;
            self.gpu.mistral5_grouped_rms(
                &mut gdp.output,
                &gdp.norm_weight,
                config.gdp_qk_heads,
                output_len / config.gdp_qk_heads,
                config.rms_norm_eps,
            )?;
            self.gpu.copy_view(&gdp.output, &mut device.projection)?;
            self.device_project(
                device,
                b.matrix("gdp_out.weight")?,
                DeviceInput::Projection,
                output_len,
            )?;
            self.device_write(device, b, None, false)
        })();
        device.gdp[b.index] = Some(gdp);
        result
    }

    fn device_dense(
        &self,
        device: &mut RequestState,
        b: &BlockWeights,
        hidden: usize,
    ) -> Result<()> {
        self.device_project(
            device,
            b.matrix("ffn_up.weight")?,
            DeviceInput::Normalized,
            hidden,
        )?;
        let up_len = b.matrix("ffn_up.weight")?.output();
        self.gpu.mistral5_sqrelu(
            &mut device.projection,
            up_len,
            self.weights.config.squared_relu_tanh_clamp_scale,
        )?;
        self.device_project(
            device,
            b.matrix("ffn_down.weight")?,
            DeviceInput::Projection,
            up_len,
        )?;
        self.device_write(device, b, None, false)
    }

    fn device_moe_tail(
        &self,
        device: &mut RequestState,
        b: &BlockWeights,
        expert_hidden: usize,
        shared_hidden: usize,
    ) -> Result<()> {
        let config = &self.weights.config;
        let up_ptrs = b
            .expert_up_ptrs
            .as_ref()
            .context("missing fused Mistral expert up pointers")?;
        let down_ptrs = b
            .expert_down_ptrs
            .as_ref()
            .context("missing fused Mistral expert down pointers")?;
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
        self.gpu.mistral5_rms_f32(
            &mut device.normalized,
            &device.moe_acc,
            up_norm,
            config.expert_latent_dim,
            config.rms_norm_eps,
        )?;
        self.device_project(
            device,
            b.matrix("moe_up_proj.weight")?,
            DeviceInput::Normalized,
            config.expert_latent_dim,
        )?;
        self.gpu.copy_view(
            &device.projection.slice(..config.hidden_size),
            &mut device.moe_main_out,
        )?;
        let shared_norm = self.device_vector(b, "ffn_norm.weight")?;
        if b.index == self.weights.blocks.len() {
            self.gpu.mistral5_rms_f32(
                &mut device.normalized,
                &device.residual,
                shared_norm,
                config.hidden_size,
                config.rms_norm_eps,
            )?;
        } else {
            let shared_read = self.device_vector(b, "ffn_read.weight")?;
            self.gpu.mistral5_wide_read_rms(
                &mut device.normalized,
                &device.residual,
                shared_read,
                shared_norm,
                config.hidden_size,
                config.wide_residual_count,
                config.rms_norm_eps,
            )?;
        }
        self.device_project(
            device,
            b.matrix("ffn_up_shexp.weight")?,
            DeviceInput::Normalized,
            config.hidden_size,
        )?;
        self.gpu.copy_view(
            &device.projection.slice(..shared_hidden),
            &mut device.moe_shared_hidden,
        )?;
        self.gpu.mistral5_sqrelu(
            &mut device.moe_shared_hidden,
            shared_hidden,
            config.squared_relu_tanh_clamp_scale,
        )?;
        self.device_project(
            device,
            b.matrix("ffn_down_shexp.weight")?,
            DeviceInput::MoeSharedHidden,
            shared_hidden,
        )?;
        self.gpu.copy_view(
            &device.projection.slice(..config.hidden_size),
            &mut device.moe_shared_out,
        )?;
        self.gpu
            .copy_view(&device.moe_main_out, &mut device.projection)?;
        self.gpu.mistral5_axpy(
            &mut device.projection,
            &device.moe_shared_out,
            1.0,
            config.hidden_size,
        )?;
        self.device_write(device, b, None, true)
    }

    fn device_moe(&self, device: &mut RequestState, b: &BlockWeights) -> Result<()> {
        let config = &self.weights.config;
        ensure!(b.expert_hidden > 0, "missing Mistral expert shape");
        let expert_hidden = b.expert_hidden;
        let shared_hidden = b.matrix("ffn_up_shexp.weight")?.output();

        self.device_project(
            device,
            b.matrix("ffn_gate_inp.weight")?,
            DeviceInput::Normalized,
            config.hidden_size,
        )?;
        self.gpu.copy_view(
            &device.projection.slice(..config.expert_count),
            &mut device.moe_router,
        )?;
        self.gpu.mistral5_router_topk(
            &device.moe_router,
            self.device_vector(b, "ffn_exp_probs_b")?,
            &mut device.expert_ids,
            &mut device.expert_weights,
            config.expert_count,
            config.expert_used_count,
            config.expert_weight_scale,
        )?;
        self.device_project(
            device,
            b.matrix("moe_down_proj.weight")?,
            DeviceInput::Normalized,
            config.hidden_size,
        )?;
        self.gpu.copy_view(
            &device.projection.slice(..config.expert_latent_dim),
            &mut device.moe_latent,
        )?;
        self.device_moe_tail(device, b, expert_hidden, shared_hidden)
    }

    fn static_blocks(&self, device: &mut RequestState, start: usize, end: usize) -> Result<()> {
        let cfg = &self.weights.config;
        for b in &self.weights.blocks[start..end] {
            // An attention block's mixer was executed before this segment.
            if b.mixer != '*' {
                if b.routed_ffn {
                    self.gpu
                        .copy(&device.residual, &mut device.residual_before_mixer)?;
                }
                if b.mixer == 'M' {
                    self.device_read(device, b)?;
                    self.device_gdp(device, b)?;
                } else if !b.routed_ffn {
                    self.device_read(device, b)?;
                    self.device_dense(device, b, cfg.hidden_size)?;
                }
            }
            if b.routed_ffn {
                self.gpu.mistral5_wide_read_rms(
                    &mut device.normalized,
                    &device.residual_before_mixer,
                    self.device_vector(b, "moe_sc_read.weight")?,
                    self.device_vector(b, "moe_sc_norm.weight")?,
                    cfg.hidden_size,
                    cfg.wide_residual_count,
                    cfg.rms_norm_eps,
                )?;
                self.device_moe(device, b)?;
            }
        }
        Ok(())
    }

    fn attention_device(&self, device: &mut RequestState, b: &BlockWeights) -> Result<()> {
        let config = &self.weights.config;
        let position = if b.index == self.weights.blocks.len() {
            device.draft_position
        } else {
            device.position
        };
        let mut attn = device.attention[b.index]
            .take()
            .context("missing device attention state")?;
        let q_len = config.num_attention_heads * config.head_dim;
        let kv_len = config.num_key_value_heads * config.head_dim;
        let fused_attn = if std::env::var("AMPWEAVE_MISTRAL_FUSE_QKV").as_deref() != Ok("0") {
            let (mq, mk, mv) = (
                b.matrix("attn_q.weight")?,
                b.matrix("attn_k.weight")?,
                b.matrix("attn_v.weight")?,
            );
            if let (Matrix::Packed(q), Matrix::Packed(k), Matrix::Packed(v)) = (mq, mk, mv) {
                PackedLinear::q8_project_many(
                    &self.gpu,
                    &[q, k, v],
                    &device.normalized,
                    &mut device.f16_input,
                    &mut [&mut attn.q, &mut attn.k, &mut attn.v],
                )?
            } else {
                false
            }
        } else {
            false
        };
        if !fused_attn {
            self.device_project(
                device,
                b.matrix("attn_q.weight")?,
                DeviceInput::Normalized,
                config.hidden_size,
            )?;
            self.gpu
                .copy_view(&device.projection.slice(..q_len), &mut attn.q)?;
            self.device_project(
                device,
                b.matrix("attn_k.weight")?,
                DeviceInput::Normalized,
                config.hidden_size,
            )?;
            self.gpu
                .copy_view(&device.projection.slice(..kv_len), &mut attn.k)?;
            self.device_project(
                device,
                b.matrix("attn_v.weight")?,
                DeviceInput::Normalized,
                config.hidden_size,
            )?;
            self.gpu
                .copy_view(&device.projection.slice(..kv_len), &mut attn.v)?;
        }
        let kv_bytes = device.cache_mode.kv_bytes() as usize;
        let index_bytes = device.cache_mode.dsa_bytes() as usize;
        self.gpu.mistral5_kv_store(
            &mut attn.cache_k,
            &mut attn.cache_v,
            &attn.k,
            &attn.v,
            position,
            kv_bytes,
        )?;
        let length = position + 1;
        if config.dsa_head_count > 0 {
            let idx_dim = config.dsa_head_dim;
            self.device_project(
                device,
                b.matrix("idx_wk.weight")?,
                DeviceInput::Normalized,
                config.hidden_size,
            )?;
            let idx_k_weight = self.device_vector(b, "idx_k_norm.weight")?;
            let idx_k_bias = self.device_vector(b, "idx_k_norm.bias")?;
            self.gpu.mistral5_layer_norm_f32(
                &mut attn.idx_key_norm,
                &device.projection.slice(..idx_dim),
                idx_k_weight,
                idx_k_bias,
                1e-6,
            )?;
            self.gpu.mistral5_dsa_append(
                &mut attn.idx_key,
                &attn.idx_key_norm,
                position,
                index_bytes,
            )?;
        }
        let sparse = config.dsa_head_count > 0 && length > config.dsa_top_k;
        if sparse {
            let idx_dim = config.dsa_head_dim;
            let idx_heads = config.dsa_head_count;
            self.device_project(
                device,
                b.matrix("idx_weights.weight")?,
                DeviceInput::Normalized,
                config.hidden_size,
            )?;
            self.gpu
                .copy_view(&device.projection.slice(..idx_heads), &mut attn.idx_weights)?;
            self.gpu.mistral5_layer_norm_f32(
                &mut attn.idx_query_norm,
                &device.normalized,
                self.device_vector(b, "idx_q_norm.weight")?,
                self.device_vector(b, "idx_q_norm.bias")?,
                1e-6,
            )?;
            self.gpu
                .copy_view(&attn.idx_query_norm, &mut device.normalized)?;
            self.device_project(
                device,
                b.matrix("idx_wq_b.weight")?,
                DeviceInput::Normalized,
                config.hidden_size,
            )?;
            self.gpu.copy_view(
                &device.projection.slice(..idx_heads * idx_dim),
                &mut attn.idx_query,
            )?;
            self.gpu.mistral5_dsa_scores(
                &mut attn.idx_scores,
                &attn.idx_query,
                &attn.idx_weights,
                &attn.idx_key,
                length,
                idx_heads,
                idx_dim,
                index_bytes,
            )?;
            self.gpu.mistral5_dsa_topk(
                &mut attn.idx_selected,
                &mut attn.idx_scores,
                length,
                config.dsa_top_k,
            )?;
        }
        self.gpu.mistral5_mqa(
            &mut attn.out,
            &attn.q,
            &attn.cache_k,
            &attn.cache_v,
            sparse.then_some(&attn.idx_selected),
            length,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            kv_bytes,
        )?;
        self.gpu.copy_view(&attn.out, &mut device.projection)?;
        self.device_project(
            device,
            b.matrix("attn_output.weight")?,
            DeviceInput::Projection,
            q_len,
        )?;
        device.attention[b.index] = Some(attn);
        self.device_write(device, b, None, false)
    }

    pub fn prepare_images(&mut self, id: RequestId, images: Vec<ImageInput>) -> Result<()> {
        let hidden = self.weights.config.hidden_size;
        let mut rows = Vec::new();
        for image in images {
            let (height, width) = (image.patch_rows / 2, image.patch_cols / 2);
            let values = image
                .embeddings
                .context("missing Mistral CPU image projection")?;
            ensure!(
                width > 0
                    && height > 0
                    && image.tokens == (width + 1) * height
                    && values.len() == width * height * hidden,
                "invalid Mistral image projection"
            );
            for (row, data) in values.chunks_exact(width * hidden).enumerate() {
                // Leave the row break / end token in the normal language embedding.
                rows.push((
                    image.first_token + row * (width + 1),
                    data.iter().map(|&v| bf16::from_bits(v).to_f32()).collect(),
                ));
            }
        }
        self.image_rows.insert(id, rows);
        Ok(())
    }

    fn scatter_images(
        &self,
        id: RequestId,
        start: usize,
        count: usize,
        target: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let hidden = self.weights.config.hidden_size;
        for (first, data) in self.image_rows.get(&id).into_iter().flatten() {
            let lo = start.max(*first);
            let hi = (start + count).min(*first + data.len() / hidden);
            if lo < hi {
                self.gpu.upload_view(
                    &data[(lo - first) * hidden..(hi - first) * hidden],
                    &mut target.slice_mut((lo - start) * hidden..(hi - start) * hidden),
                )?;
            }
        }
        Ok(())
    }

    fn device_token(
        &mut self,
        device: &mut RequestState,
        token: u32,
        need_logits: bool,
        prompt: Option<RequestId>,
    ) -> Result<()> {
        let hidden = self.weights.config.hidden_size;
        let streams = self.weights.config.wide_residual_count;
        let Matrix::Packed(weight) = &self.weights.embedding else {
            anyhow::bail!("Mistral embedding must be packed")
        };
        self.gpu
            .upload_view(&[token as i32], &mut device.token_ids)?;
        weight.gather_q8_exact(&self.gpu, &device.token_ids, &mut device.normalized)?;
        if let Some(id) = prompt {
            self.scatter_images(id, device.position, 1, &mut device.normalized)?;
        }
        for stream in 0..streams {
            self.gpu.copy_view(
                &device.normalized.slice(..hidden),
                &mut device
                    .residual
                    .slice_mut(stream * hidden..(stream + 1) * hidden),
            )?;
        }
        // Capture each position-independent region exactly once. The graph owns
        // both the mixer and routed tail; route IDs are produced on every replay.
        let mut start = 0;
        while start < self.weights.blocks.len() {
            if start == 1
                && let Some(sand) = self.sand.as_mut()
            {
                let recipient = self
                    .sand_recipient_tokenizer
                    .as_ref()
                    .context("missing recipient tokenizer")?;
                let donor = self
                    .sand_donor_tokenizer
                    .as_ref()
                    .context("missing donor tokenizer")?;
                if recipient.is_control_token(token) {
                    device.sand_window.clear();
                } else {
                    if device.sand_window.len() == 8 {
                        device.sand_window.remove(0);
                    }
                    device.sand_window.push(token);
                    let text = recipient.decode_text(&device.sand_window)?;
                    let ids = donor.encode(&text)?;
                    sand.inject(
                        &self.gpu,
                        &ids,
                        &mut device.residual,
                        self.weights.config.rms_norm_eps,
                        0.8,
                        0.05,
                    )?;
                }
            }
            let b = &self.weights.blocks[start];
            if b.mixer == '*' {
                if b.routed_ffn {
                    self.gpu
                        .copy(&device.residual, &mut device.residual_before_mixer)?;
                }
                self.device_read(device, b)?;
                self.attention_device(device, b)?;
            }
            let mut end = start + 1;
            while end < self.weights.blocks.len()
                && self.weights.blocks[end].mixer != '*'
                && !(end == 1 && self.sand.is_some())
            {
                end += 1;
            }
            if self.graphs && device.graphs[start].is_none() {
                device.graphs[start] = self
                    .gpu
                    .capture(|| self.static_blocks(device, start, end))?;
            }
            if let Some(graph) = &device.graphs[start] {
                graph.launch()?;
            } else {
                self.static_blocks(device, start, end)?;
            }
            start = end;
        }
        device.position += 1;
        if need_logits {
            self.output_head(device)?;
        }
        Ok(())
    }

    fn output_head(&self, device: &mut RequestState) -> Result<()> {
        let hidden = self.weights.config.hidden_size;
        let streams = self.weights.config.wide_residual_count;
        self.gpu.mistral5_wide_read_rms(
            &mut device.normalized,
            &device.residual,
            &self.weights.output_wide_read_device,
            &self.weights.output_norm_device,
            hidden,
            streams,
            self.weights.config.rms_norm_eps,
        )?;
        self.device_project(
            device,
            &self.weights.output,
            DeviceInput::Normalized,
            hidden,
        )?;
        Ok(())
    }

    pub fn schedule(
        &mut self,
        live: &[RequestId],
        restore: &[(RequestId, SnapshotKey)],
        retained: &[SnapshotKey],
    ) -> Result<()> {
        self.image_rows.retain(|id, _| live.contains(id));
        // Attention history is append-only: checkpoints of one request share
        // its allocation. Only a fork needs its own writable copy of the prefix.
        self.device_states.retain(|id, _| {
            live.contains(id)
                || retained.iter().any(|key| key.request == *id)
                || restore.iter().any(|(_, key)| key.request == *id)
        });
        for &(id, key) in restore {
            let checkpoint = self
                .saved_device
                .get(&key)
                .context("missing Mistral device prefix state")?;
            let saved_device = self
                .device_states
                .get(&key.request)
                .context("missing Mistral attention history")?
                .fork(&self.gpu, &self.weights, self.context, checkpoint)?;
            self.device_states.insert(id, saved_device);
        }
        self.saved_device.retain(|k, _| retained.contains(k));
        if !restore.is_empty() {
            self.device_states
                .retain(|id, _| live.contains(id) || retained.iter().any(|key| key.request == *id));
        }
        Ok(())
    }

    pub fn snapshot(&mut self, key: SnapshotKey) -> Result<()> {
        let device = self
            .device_states
            .get(&key.request)
            .context("missing Mistral device request")?;
        ensure!(
            device.position == key.tokens,
            "Mistral prefix boundary mismatch"
        );
        self.saved_device.insert(key, device.checkpoint()?);
        Ok(())
    }

    pub fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
        self.score(batch, false)?
            .into_iter()
            .map(|(id, scores)| {
                let ScoreRow::Logits(values) = scores else {
                    anyhow::bail!("expected full Mistral logits");
                };
                Ok((id, values))
            })
            .collect()
    }

    pub fn score(&mut self, batch: &Batch, greedy: bool) -> Result<Vec<(RequestId, ScoreRow)>> {
        let mut out = Vec::new();
        let vocab = self.weights.output.output();
        for item in &batch.items {
            let mut device = match self.device_states.remove(&item.id) {
                Some(device) => device,
                None => RequestState::new(
                    &self.gpu,
                    &self.weights,
                    self.context.min(4096),
                    self.cache_mode,
                )?,
            };
            device.reserve(&self.gpu, device.position + item.tokens.len(), self.context)?;
            let c = &self.weights.config;
            if item.prefill
                && self.chunked
                && self.sand.is_none()
                && item.tokens.len() >= 8
                && c.gdp_qk_head_dim == 128
                && c.gdp_conv_kernel == 4
            {
                let rows = item.tokens.len().min(512);
                let mut workspace = match self.prefill.take() {
                    Some(w) if w.rows >= rows => w,
                    _ => {
                        prefill::Workspace::new(&self.gpu, &self.weights, rows.next_power_of_two())?
                    }
                };
                for chunk in item.tokens.chunks(rows) {
                    workspace.run(self, &mut device, chunk, item.id)?;
                }
                self.prefill = Some(workspace);
                if item.logits {
                    self.output_head(&mut device)?;
                }
            } else {
                for (i, &token) in item.tokens.iter().enumerate() {
                    self.device_token(
                        &mut device,
                        token,
                        item.logits && i + 1 == item.tokens.len(),
                        item.prefill.then_some(item.id),
                    )?;
                }
            }
            if item.logits {
                ensure!(
                    !item.tokens.is_empty(),
                    "Mistral score requires an input token"
                );
                let scores = if greedy && (2..=262144).contains(&vocab) {
                    let pick = self.gpu.argmax(
                        &device.projection,
                        &mut device.pick_scores,
                        &mut device.pick_indices,
                        &mut device.pick_id,
                        (1, vocab),
                    )?;
                    ScoreRow::from_pick(pick[0])
                } else {
                    ScoreRow::Logits(self.gpu.download_prefix(&device.projection, vocab)?)
                };
                out.push((item.id, scores));
            }
            self.device_states.insert(item.id, device);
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
    MoeSharedHidden,
}

#[cfg(test)]
mod tests {
    use super::Gpu;
    use super::{CacheMode, KvCache, conv_silu, parse_pattern};

    #[test]
    #[ignore = "requires an isolated CUDA device"]
    fn gpu_recurrence_router_and_cache_modes() -> anyhow::Result<()> {
        let gpu = Gpu::open_ampweave(&std::env::var("CUDA_VISIBLE_DEVICES")?)?;
        let zero = gpu.zeros::<f32>(512)?;
        let mut ids = gpu.zeros(10)?;
        let mut weights = gpu.zeros(10)?;
        let mut bias = [0_f32; 512];
        for i in [511, 385, 64, 1] {
            bias[i] = 2.;
        }
        gpu.mistral5_router_topk(
            &zero,
            &gpu.upload(&bias)?,
            &mut ids,
            &mut weights,
            512,
            10,
            3.,
        )?;
        assert_eq!(gpu.download(&ids)?, [1, 64, 385, 511, 0, 2, 3, 4, 5, 6]);
        assert!(
            gpu.download(&weights)?
                .iter()
                .all(|x| (x - 0.3).abs() < 1e-6)
        );

        // With zero key and bias the state must decay by exp(-softplus(0)) = 1/2.
        let mut state = gpu.upload(&[1_f32; 128 * 64])?;
        let mut output = gpu.zeros(64)?;
        let q = gpu.upload(&[1_f32; 128])?;
        for expected in [0.5, 0.25] {
            gpu.mistral5_gdp_scan(
                &mut output,
                &mut state,
                &q,
                &zero,
                &zero,
                &zero,
                &zero,
                &zero,
                &zero,
                1,
                1,
                128,
                64,
                3,
                0.,
            )?;
            assert!(
                gpu.download(&output)?
                    .iter()
                    .all(|x| (x - expected).abs() < 1e-5)
            );
        }

        // Equal logits give a simple reference for both dense and indexed attention.
        for bytes in [1, 2, 4] {
            let stride = 256 * bytes + if bytes == 1 { 2 } else { 0 };
            let mut k = gpu.zeros(stride * 11)?;
            let mut v = gpu.zeros(stride * 11)?;
            let mut out = gpu.zeros(512)?;
            let key = gpu.zeros(256)?;
            for pos in 0..11 {
                let val = gpu.upload(&[pos as f32; 256])?;
                gpu.mistral5_kv_store(&mut k, &mut v, &key, &val, pos, bytes)?;
            }
            let idx = gpu.upload(&[1, 4, 7])?;
            for (selected, expected) in [(None, 5.), (Some(&idx), 4.)] {
                gpu.mistral5_mqa(&mut out, &zero, &k, &v, selected, 11, 2, 1, 256, bytes)?;
                let tol = if bytes == 1 { 0.005 } else { 1e-6 };
                assert!(
                    gpu.download(&out)?
                        .iter()
                        .all(|x| (x - expected).abs() <= tol)
                );
            }
        }
        Ok(())
    }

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
