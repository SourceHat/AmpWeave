use super::{Gpu, Ptr, status};
use ampweave_core::qwen_hybrid::TextConfig;
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;

#[repr(C)]
struct Call {
    q: *const u16,
    k: *const u16,
    v: *const u16,
    q_norm: *const f32,
    k_norm: *const f32,
    positions: *const i32,
    q_ready: *mut u16,
    k_ready: *mut u16,
    v_ready: *mut u16,
    rows: i32,
    q_heads: i32,
    kv_heads: i32,
    head_dim: i32,
    rotary_dim: i32,
    eps: f32,
    theta: f32,
    yarn_inv_freq: *const f32,
    yarn_attention_factor: f32,
    mrope_positions: *const i32,
    mrope_axes: *const u8,
    fp16: i32,
}

unsafe extern "C" {
    fn ampweave_prefill_dense_256(
        stream: Ptr,
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *mut u16,
        rows: i32,
        keys: i32,
        q_heads: i32,
        kv_heads: i32,
    ) -> i32;
    fn ampweave_qwen_prepare_attention(stream: Ptr, call: *const Call) -> i32;
    fn ampweave_qwen_attention_gate(
        stream: Ptr,
        q: *const u16,
        attention: *const u16,
        out: *mut u16,
        rows: i32,
        q_heads: i32,
        head_dim: i32,
        fp16: i32,
    ) -> i32;
}

type Plane = CudaSlice<u16>;

pub(super) struct ContiguousKv {
    key: Plane,
    value: Plane,
}

impl ContiguousKv {
    pub fn new(gpu: &Gpu, config: &TextConfig, capacity: usize) -> Result<Self> {
        ensure!(
            config.head_dim == 256,
            "unsupported contiguous attention head width"
        );
        let len = capacity * config.kv_width();
        Ok(Self {
            key: gpu.zeros(len)?,
            value: gpu.zeros(len)?,
        })
    }

    pub fn prefill(
        &mut self,
        gpu: &Gpu,
        config: &TextConfig,
        buffers: &mut Buffers,
        pos: usize,
        rows: usize,
    ) -> Result<()> {
        let w = config.kv_width();
        let end = pos + rows;
        ensure!(
            rows > 0 && rows <= buffers.rows && end <= self.key.len() / w,
            "invalid contiguous attention span"
        );
        gpu.stream.memcpy_dtod(
            &buffers.k_ready.slice(..rows * w),
            &mut self.key.slice_mut(pos * w..end * w),
        )?;
        gpu.stream.memcpy_dtod(
            &buffers.v_ready.slice(..rows * w),
            &mut self.value.slice_mut(pos * w..end * w),
        )?;
        status(
            unsafe {
                ampweave_prefill_dense_256(
                    gpu.raw(),
                    gpu.read(&buffers.q_ready).cast(),
                    gpu.read(&self.key).cast(),
                    gpu.read(&self.value).cast(),
                    gpu.write(&mut buffers.attended).cast(),
                    rows.try_into()?,
                    end.try_into()?,
                    config.num_attention_heads.try_into()?,
                    config.num_key_value_heads.try_into()?,
                )
            },
            "contiguous BF16 attention",
        )
    }
}

pub(super) struct Widths {
    q: usize,
    attended: usize,
    gated: usize,
}

impl Widths {
    pub fn shared(c: &TextConfig, draft: bool) -> Self {
        let q = c.q_width();
        let v = c.linear_v_width();
        let ffn = c.intermediate_size;
        Self {
            q: (2 * q)
                .max(c.conv_width())
                .max(ffn)
                .max(if draft { 2 * c.hidden_size } else { 0 }),
            attended: q.max(v).max(ffn),
            gated: q.max(v),
        }
    }

    pub fn elements(&self, c: &TextConfig, rows: usize) -> usize {
        rows * (self.q + self.attended + self.gated + c.q_width() + 4 * c.kv_width())
    }
}

pub(super) struct Buffers {
    pub q: Plane,
    pub k: Plane,
    pub v: Plane,
    pub q_ready: Plane,
    pub k_ready: Plane,
    pub v_ready: Plane,
    pub attended: Plane,
    pub gated: Plane,
    rows: usize,
    yarn: Option<(CudaSlice<f32>, f32)>,
    mrope_axes: Option<CudaSlice<u8>>,
}

impl Buffers {
    pub fn new(gpu: &Gpu, cfg: &TextConfig, rows: usize, widths: Widths) -> Result<Self> {
        let (q, kv) = (cfg.q_width() * rows, cfg.kv_width() * rows);
        let yarn = if cfg.rope_parameters.rope_type == "yarn" {
            let (freq, factor) = cfg
                .rope_parameters
                .yarn_frequencies(cfg.head_dim, cfg.max_position_embeddings)?;
            Some((gpu.upload(&freq)?, factor))
        } else {
            None
        };
        Ok(Self {
            q: gpu.zeros(rows * widths.q)?,
            k: gpu.zeros(kv)?,
            v: gpu.zeros(kv)?,
            q_ready: gpu.zeros(q)?,
            k_ready: gpu.zeros(kv)?,
            v_ready: gpu.zeros(kv)?,
            attended: gpu.zeros(rows * widths.attended)?,
            gated: gpu.zeros(rows * widths.gated)?,
            rows,
            yarn,
            mrope_axes: None,
        })
    }

    pub fn enable_mrope(&mut self, gpu: &Gpu, cfg: &TextConfig) -> Result<()> {
        self.mrope_axes = Some(gpu.upload(&cfg.rope_parameters.mrope_axes(cfg.head_dim)?)?);
        Ok(())
    }

    pub fn prepare(
        &mut self,
        gpu: &Gpu,
        cfg: &TextConfig,
        q_norm: &CudaSlice<f32>,
        k_norm: &CudaSlice<f32>,
        positions: &CudaSlice<i32>,
        mrope_positions: Option<&CudaSlice<i32>>,
    ) -> Result<()> {
        self.prepare_format(gpu, cfg, q_norm, k_norm, positions, mrope_positions, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare_format(
        &mut self,
        gpu: &Gpu,
        cfg: &TextConfig,
        q_norm: &CudaSlice<f32>,
        k_norm: &CudaSlice<f32>,
        positions: &CudaSlice<i32>,
        mrope_positions: Option<&CudaSlice<i32>>,
        fp16: bool,
    ) -> Result<()> {
        self.prepare_planes(
            gpu,
            cfg,
            Some(q_norm),
            k_norm,
            positions,
            mrope_positions,
            fp16,
        )
    }

    pub fn prepare_cache(
        &mut self,
        gpu: &Gpu,
        cfg: &TextConfig,
        k_norm: &CudaSlice<f32>,
        positions: &CudaSlice<i32>,
    ) -> Result<()> {
        self.prepare_cache_format(gpu, cfg, k_norm, positions, None, false)
    }

    pub fn prepare_cache_format(
        &mut self,
        gpu: &Gpu,
        cfg: &TextConfig,
        k_norm: &CudaSlice<f32>,
        positions: &CudaSlice<i32>,
        mrope: Option<&CudaSlice<i32>>,
        fp16: bool,
    ) -> Result<()> {
        self.prepare_planes(gpu, cfg, None, k_norm, positions, mrope, fp16)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_planes(
        &mut self,
        gpu: &Gpu,
        cfg: &TextConfig,
        q_norm: Option<&CudaSlice<f32>>,
        k_norm: &CudaSlice<f32>,
        positions: &CudaSlice<i32>,
        mrope_positions: Option<&CudaSlice<i32>>,
        fp16: bool,
    ) -> Result<()> {
        ensure!(
            !positions.is_empty()
                && positions.len() <= self.rows
                && q_norm.is_none_or(|weights| weights.len() == cfg.head_dim)
                && k_norm.len() == cfg.head_dim
                && mrope_positions
                    .is_none_or(|x| x.len() == 3 * positions.len() && self.mrope_axes.is_some()),
            "invalid Qwen attention normalization spans"
        );
        let rope = &cfg.rope_parameters;
        let call = Call {
            q: gpu.read(&self.q).cast(),
            k: gpu.read(&self.k).cast(),
            v: gpu.read(&self.v).cast(),
            q_norm: q_norm.map_or(std::ptr::null(), |weights| gpu.read(weights).cast()),
            k_norm: gpu.read(k_norm).cast(),
            positions: gpu.read(positions).cast(),
            q_ready: gpu.write(&mut self.q_ready).cast(),
            k_ready: gpu.write(&mut self.k_ready).cast(),
            v_ready: gpu.write(&mut self.v_ready).cast(),
            rows: positions.len().try_into()?,
            q_heads: if q_norm.is_some() {
                cfg.num_attention_heads.try_into()?
            } else {
                0
            },
            kv_heads: cfg.num_key_value_heads.try_into()?,
            head_dim: cfg.head_dim.try_into()?,
            rotary_dim: (rope.partial_rotary_factor * cfg.head_dim as f64) as i32,
            eps: cfg.rms_norm_eps,
            theta: rope.rope_theta as f32,
            yarn_inv_freq: self
                .yarn
                .as_ref()
                .map_or(std::ptr::null(), |(freq, _)| gpu.read(freq).cast()),
            yarn_attention_factor: self.yarn.as_ref().map_or(1., |(_, scale)| *scale),
            mrope_positions: mrope_positions.map_or(std::ptr::null(), |x| gpu.read(x).cast()),
            mrope_axes: self
                .mrope_axes
                .as_ref()
                .map_or(std::ptr::null(), |x| gpu.read(x).cast()),
            fp16: i32::from(fp16),
        };
        status(
            unsafe { ampweave_qwen_prepare_attention(gpu.raw(), &call) },
            "Qwen Q/K norm and RoPE",
        )
    }

    pub fn gate(&mut self, gpu: &Gpu, cfg: &TextConfig, rows: usize) -> Result<()> {
        self.gate_format(gpu, cfg, rows, false)
    }

    pub fn gate_format(
        &mut self,
        gpu: &Gpu,
        cfg: &TextConfig,
        rows: usize,
        fp16: bool,
    ) -> Result<()> {
        ensure!(
            (1..=self.rows).contains(&rows),
            "invalid Qwen attention gating rows"
        );
        status(
            unsafe {
                ampweave_qwen_attention_gate(
                    gpu.raw(),
                    gpu.read(&self.q).cast(),
                    gpu.read(&self.attended).cast(),
                    gpu.write(&mut self.gated).cast(),
                    rows.try_into()?,
                    cfg.num_attention_heads.try_into()?,
                    cfg.head_dim.try_into()?,
                    i32::from(fp16),
                )
            },
            "Qwen attention output gate",
        )
    }
}
