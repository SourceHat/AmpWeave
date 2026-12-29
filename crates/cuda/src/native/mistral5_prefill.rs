//! Chunked prompt execution. All blocks share a single workspace; persistent
//! convolution, recurrent and KV state stays with the request.
use super::{BlockWeights, Matrix, RequestState, Runner, Weights};
use crate::native::{Const, Gpu, Ptr, status};
use ampweave_core::gguf::mistral5::Config;
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use std::ptr::null;

unsafe extern "C" {
    fn ampweave_m5_batch_embed(
        s: Ptr,
        residual: Ptr,
        x: Const,
        rows: i32,
        hidden: i32,
        streams: i32,
    ) -> i32;
    fn ampweave_m5_batch_unpack(s: Ptr, w: Const, dense: Ptr, k: i32, n: i32) -> i32;
    fn ampweave_m5_batch_activation(s: Ptr, dst: Ptr, src: Const, count: i32) -> i32;
    fn ampweave_m5_batch_read(
        s: Ptr,
        out: Ptr,
        residual: Const,
        read: Const,
        norm: Const,
        rows: i32,
        hidden: i32,
        streams: i32,
        eps: f32,
    ) -> i32;
    fn ampweave_m5_batch_write(
        s: Ptr,
        residual: Ptr,
        x: Const,
        extra: Const,
        write: Const,
        retain: Const,
        rows: i32,
        hidden: i32,
        streams: i32,
        forget: f32,
    ) -> i32;
    fn ampweave_m5_batch_gdp(
        s: Ptr,
        rows: i32,
        qheads: i32,
        vheads: i32,
        vdim: i32,
        steps: i32,
        floor: f32,
        eps: f32,
        state: Ptr,
        out: Ptr,
        q: Ptr,
        k: Ptr,
        v: Ptr,
        hq: Ptr,
        hk: Ptr,
        hv: Ptr,
        cq: Const,
        ck: Const,
        cv: Const,
        decay: Const,
        beta: Const,
        gate: Const,
        bias: Const,
        alog: Const,
        norm: Const,
    ) -> i32;
    fn ampweave_m5_batch_experts(
        s: Ptr,
        rows: i32,
        experts: i32,
        top: i32,
        latent: i32,
        mid: i32,
        clamp: f32,
        scale: f32,
        eps: f32,
        logits: Const,
        bias: Const,
        x: Const,
        up: Const,
        down: Const,
        norm: Const,
        routes: Ptr,
        weights: Ptr,
        counts: Ptr,
        list: Ptr,
        hidden: Ptr,
        y: Ptr,
        sum: Ptr,
        out: Ptr,
    ) -> i32;
    fn ampweave_m5_batch_ln(
        s: Ptr,
        dst: Ptr,
        x: Const,
        w: Const,
        bias: Const,
        rows: i32,
        dim: i32,
    ) -> i32;
    fn ampweave_m5_batch_attention(
        s: Ptr,
        rows: i32,
        pos: i32,
        heads: i32,
        kv_heads: i32,
        dim: i32,
        bytes: i32,
        ih: i32,
        id: i32,
        top: i32,
        q: Const,
        k: Const,
        v: Const,
        iq: Const,
        ik: Const,
        iw: Const,
        ck: Ptr,
        cv: Ptr,
        index: Ptr,
        scratch: Ptr,
        scratch_count: usize,
        selected: Ptr,
        out: Ptr,
    ) -> i32;
}

struct Matmul {
    input: CudaSlice<u16>,
    dense: CudaSlice<u16>,
}

impl Matmul {
    fn project(
        &mut self,
        gpu: &Gpu,
        w: &Matrix,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        rows: usize,
    ) -> Result<()> {
        let k = w.input();
        let n = w.output();
        ensure!(
            x.len() >= rows * k && y.len() >= rows * n,
            "invalid Mistral batch span: {rows} x {k} -> {n}"
        );
        if let Matrix::DenseF32(weight, ..) = w {
            return gpu.gemm_f32(x, weight, y, (rows, k, n), true);
        }
        if let Matrix::Planar(planes) = w {
            ensure!(self.input.len() >= rows * k && self.dense.len() >= k * n);
            status(
                unsafe {
                    ampweave_m5_batch_activation(
                        gpu.raw(),
                        gpu.write(&mut self.input),
                        gpu.read(x),
                        (rows * k).try_into()?,
                    )
                },
                "Mistral prefill Q8 activation",
            )?;
            status(
                unsafe {
                    ampweave_m5_batch_unpack(
                        gpu.raw(),
                        gpu.read(&planes.codes),
                        gpu.write(&mut self.dense),
                        k.try_into()?,
                        n.try_into()?,
                    )
                },
                "Mistral prefill Q8 unpack",
            )?;
            return gpu.gemm(&self.input, &self.dense, y, (rows, k, n), true, true);
        }
        gpu.mistral5_f32_to_f16(x, &mut self.input, rows * k)?;
        w.apply(gpu, &self.input, y, rows, &mut self.dense)
    }
}

pub(super) struct Workspace {
    pub(super) rows: usize,
    mm: Matmul,
    residual: CudaSlice<f32>,
    x: CudaSlice<f32>,
    router_x: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    decay: CudaSlice<f32>,
    beta: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    mixed: CudaSlice<f32>,
    hidden: CudaSlice<f32>,
    result: CudaSlice<f32>,
    router: CudaSlice<f32>,
    latent: CudaSlice<f32>,
    expert_y: CudaSlice<f32>,
    sum: CudaSlice<f32>,
    routed: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    route_ids: CudaSlice<i32>,
    weights: CudaSlice<f32>,
    counts: CudaSlice<i32>,
    list: CudaSlice<i32>,
    index_k: CudaSlice<f32>,
    index_q: CudaSlice<f32>,
    index_w: CudaSlice<f32>,
    scores: CudaSlice<f32>,
    selected: CudaSlice<i32>,
}
impl Workspace {
    pub(super) fn reserve_scores(
        &mut self,
        g: &Gpu,
        config: &Config,
        context: usize,
    ) -> Result<()> {
        if config.dsa_head_count != 0 && context > config.dsa_top_k {
            let count = self.rows.saturating_mul(context).min(1 << 28).max(context);
            self.scores = g.zeros(count)?;
        }
        Ok(())
    }

    pub(super) fn new(g: &Gpu, weights: &Weights, rows: usize) -> Result<Self> {
        let c = &weights.config;
        let hidden = c.hidden_size;
        let h = c.gdp_num_householder;
        let q = c.gdp_qk_heads * c.gdp_qk_head_dim;
        let v = c.gdp_v_heads * c.gdp_v_head_dim;
        let kv = c.num_key_value_heads * c.head_dim;
        let aw = c.num_attention_heads * c.head_dim;
        let slots = rows * c.expert_used_count;
        let matrices = weights.blocks.iter().flat_map(|b| b.matrices.values());
        let k = matrices
            .clone()
            .map(Matrix::input)
            .max()
            .context("empty Mistral model")?;
        let dense = matrices.map(|m| m.input() * m.output()).max().unwrap();
        let shared = weights
            .blocks
            .iter()
            .filter_map(|b| b.matrices.get("ffn_up_shexp.weight"))
            .map(Matrix::output)
            .max()
            .unwrap_or(0);
        Ok(Self {
            rows,
            mm: Matmul {
                input: g.zeros(rows * k)?,
                dense: g.zeros(dense)?,
            },
            residual: g.zeros(rows * hidden * c.wide_residual_count)?,
            x: g.zeros(rows * hidden)?,
            router_x: g.zeros(rows * hidden)?,
            q: g.zeros(rows * q.max(aw))?,
            k: g.zeros(rows * (q * h).max(kv))?,
            v: g.zeros(rows * (v * h).max(kv))?,
            decay: g.zeros(rows * c.gdp_v_heads)?,
            beta: g.zeros(rows * c.gdp_v_heads * h)?,
            gate: g.zeros(rows * v)?,
            mixed: g.zeros(rows * aw.max(v))?,
            hidden: g.zeros(
                (rows * c.intermediate_size.max(shared)).max(slots * c.expert_intermediate_size),
            )?,
            result: g.zeros(rows * hidden)?,
            router: g.zeros(rows * c.expert_count)?,
            latent: g.zeros(rows * c.expert_latent_dim)?,
            expert_y: g.zeros(slots * c.expert_latent_dim)?,
            sum: g.zeros(rows * c.expert_latent_dim)?,
            routed: g.zeros(rows * hidden)?,
            logits: g.zeros(rows * hidden)?,
            route_ids: g.zeros(slots)?,
            weights: g.zeros(slots)?,
            // The final counter and list tail hold compact, independently scheduled tiles.
            counts: g.zeros(c.expert_count + 1)?,
            list: g.zeros(rows * c.expert_count + c.expert_count + slots / 16)?,
            index_k: g.zeros(rows * c.dsa_head_dim.max(1))?,
            index_q: g.zeros(rows * (c.dsa_head_dim * c.dsa_head_count).max(1))?,
            index_w: g.zeros(rows * c.dsa_head_count.max(1))?,
            scores: g.zeros(1)?,
            selected: g.zeros(rows * c.dsa_top_k.max(1))?,
        })
    }

    #[expect(clippy::too_many_arguments)]
    fn read(
        g: &Gpu,
        c: &Config,
        b: &BlockWeights,
        residual: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        read: &str,
        norm: &str,
    ) -> Result<()> {
        let scale = b
            .device_vectors
            .get(read)
            .context("missing batch residual scale")?;
        let w = b.device_vectors.get(norm).context("missing batch norm")?;
        ensure!(scale.len() >= c.wide_residual_count && w.len() >= c.hidden_size);
        status(
            unsafe {
                ampweave_m5_batch_read(
                    g.raw(),
                    g.write(out),
                    g.read(residual),
                    g.read(scale),
                    g.read(w),
                    rows.try_into()?,
                    c.hidden_size.try_into()?,
                    c.wide_residual_count.try_into()?,
                    c.rms_norm_eps,
                )
            },
            "Mistral batch residual read",
        )
    }

    fn write(
        &mut self,
        g: &Gpu,
        c: &Config,
        b: &BlockWeights,
        rows: usize,
        mixer: bool,
        add_routed: bool,
    ) -> Result<()> {
        let scale = b
            .device_vectors
            .get(if mixer {
                "attn_write.weight"
            } else {
                "ffn_write.weight"
            })
            .context("missing batch write scale")?;
        let keep = b
            .device_vectors
            .get(if mixer {
                "attn_retain.weight"
            } else {
                "ffn_retain.weight"
            })
            .context("missing batch retain scale")?;
        ensure!(scale.len() >= c.wide_residual_count && keep.len() >= c.wide_residual_count);
        let extra = if add_routed {
            g.read(&self.routed)
        } else {
            null()
        };
        status(
            unsafe {
                ampweave_m5_batch_write(
                    g.raw(),
                    g.write(&mut self.residual),
                    g.read(&self.result),
                    extra,
                    g.read(scale),
                    g.read(keep),
                    rows.try_into()?,
                    c.hidden_size.try_into()?,
                    c.wide_residual_count.try_into()?,
                    c.wide_residual_max_forget,
                )
            },
            "Mistral batch residual write",
        )
    }

    fn gdp(
        &mut self,
        g: &Gpu,
        c: &Config,
        b: &BlockWeights,
        dev: &mut RequestState,
        rows: usize,
    ) -> Result<()> {
        let st = dev.gdp[b.index]
            .as_mut()
            .context("missing batch GDP state")?;
        for (key, dst) in [
            ("gdp_q.weight", &mut self.q),
            ("gdp_k.weight", &mut self.k),
            ("gdp_v.weight", &mut self.v),
            ("gdp_decay.weight", &mut self.decay),
            ("gdp_beta.weight", &mut self.beta),
            ("gdp_gate.weight", &mut self.gate),
        ] {
            self.mm.project(g, b.matrix(key)?, &self.x, dst, rows)?;
        }
        status(
            unsafe {
                ampweave_m5_batch_gdp(
                    g.raw(),
                    rows.try_into()?,
                    c.gdp_qk_heads.try_into()?,
                    c.gdp_v_heads.try_into()?,
                    c.gdp_v_head_dim.try_into()?,
                    c.gdp_num_householder.try_into()?,
                    c.gdp_decay_lower_bound,
                    c.rms_norm_eps,
                    g.write(&mut st.recurrent),
                    g.write(&mut self.mixed),
                    g.write(&mut self.q),
                    g.write(&mut self.k),
                    g.write(&mut self.v),
                    g.write(&mut st.q_history),
                    g.write(&mut st.k_history),
                    g.write(&mut st.v_history),
                    g.read(&st.q_conv),
                    g.read(&st.k_conv),
                    g.read(&st.v_conv),
                    g.read(&self.decay),
                    g.read(&self.beta),
                    g.read(&self.gate),
                    g.read(&st.dt_bias),
                    g.read(&st.a_log),
                    g.read(&st.norm_weight),
                )
            },
            "Mistral batch GDP",
        )?;
        self.mm.project(
            g,
            b.matrix("gdp_out.weight")?,
            &self.mixed,
            &mut self.result,
            rows,
        )
    }

    fn attention(
        &mut self,
        g: &Gpu,
        c: &Config,
        b: &BlockWeights,
        dev: &mut RequestState,
        rows: usize,
    ) -> Result<()> {
        let a = dev.attention[b.index]
            .as_mut()
            .context("missing batch attention state")?;
        let end = dev.position + rows;
        let sparse = c.dsa_head_count != 0 && end > c.dsa_top_k;
        // Let radix selection fill the GPU even for long prefixes. If memory
        // is tight, process the same scores in smaller independent groups.
        let length = if sparse {
            rows.saturating_mul(end).min(1 << 28).max(end)
        } else {
            1
        };
        if self.scores.len() < length {
            let mut want = length.next_power_of_two();
            while want > self.scores.len() {
                match g.zeros(want) {
                    Ok(buf) => {
                        self.scores = buf;
                        break;
                    }
                    Err(_) if want / 2 >= end => want /= 2,
                    Err(e) => return Err(e),
                }
            }
        }
        self.mm
            .project(g, b.matrix("attn_q.weight")?, &self.x, &mut self.q, rows)?;
        self.mm
            .project(g, b.matrix("attn_k.weight")?, &self.x, &mut self.k, rows)?;
        self.mm
            .project(g, b.matrix("attn_v.weight")?, &self.x, &mut self.v, rows)?;
        if c.dsa_head_count > 0 {
            let ln = |dst: &mut CudaSlice<f32>,
                      src: &CudaSlice<f32>,
                      prefix: &str,
                      dim: usize|
             -> Result<()> {
                let w = b
                    .device_vectors
                    .get(&format!("{prefix}.weight"))
                    .context("missing DSA norm")?;
                let bias = b
                    .device_vectors
                    .get(&format!("{prefix}.bias"))
                    .context("missing DSA bias")?;
                ensure!(
                    w.len() == dim
                        && bias.len() == dim
                        && src.len() >= rows * dim
                        && dst.len() >= rows * dim
                );
                status(
                    unsafe {
                        ampweave_m5_batch_ln(
                            g.raw(),
                            g.write(dst),
                            g.read(src),
                            g.read(w),
                            g.read(bias),
                            rows.try_into()?,
                            dim.try_into()?,
                        )
                    },
                    "batch index norm",
                )
            };
            self.mm.project(
                g,
                b.matrix("idx_wk.weight")?,
                &self.x,
                &mut self.result,
                rows,
            )?;
            ln(
                &mut self.index_k,
                &self.result,
                "idx_k_norm",
                c.dsa_head_dim,
            )?;
            if sparse {
                self.mm.project(
                    g,
                    b.matrix("idx_weights.weight")?,
                    &self.x,
                    &mut self.index_w,
                    rows,
                )?;
                ln(&mut self.result, &self.x, "idx_q_norm", c.hidden_size)?;
                self.mm.project(
                    g,
                    b.matrix("idx_wq_b.weight")?,
                    &self.result,
                    &mut self.index_q,
                    rows,
                )?;
            }
        }
        ensure!(end <= dev.capacity);
        status(
            unsafe {
                ampweave_m5_batch_attention(
                    g.raw(),
                    rows.try_into()?,
                    dev.position.try_into()?,
                    c.num_attention_heads.try_into()?,
                    c.num_key_value_heads.try_into()?,
                    c.head_dim.try_into()?,
                    dev.cache_mode.kv_bytes().try_into()?,
                    c.dsa_head_count.try_into()?,
                    c.dsa_head_dim.try_into()?,
                    c.dsa_top_k.try_into()?,
                    g.read(&self.q),
                    g.read(&self.k),
                    g.read(&self.v),
                    g.read(&self.index_q),
                    g.read(&self.index_k),
                    g.read(&self.index_w),
                    g.write(&mut a.cache_k),
                    g.write(&mut a.cache_v),
                    g.write(&mut a.idx_key),
                    g.write(&mut self.scores),
                    self.scores.len(),
                    g.write(&mut self.selected),
                    g.write(&mut self.mixed),
                )
            },
            "Mistral batch attention",
        )?;
        self.mm.project(
            g,
            b.matrix("attn_output.weight")?,
            &self.mixed,
            &mut self.result,
            rows,
        )
    }

    fn moe(&mut self, g: &Gpu, c: &Config, b: &BlockWeights, rows: usize) -> Result<()> {
        let up = b
            .expert_up_ptrs
            .as_ref()
            .context("missing Mistral expert up")?;
        let down = b
            .expert_down_ptrs
            .as_ref()
            .context("missing Mistral expert down")?;
        let bias = b
            .device_vectors
            .get("ffn_exp_probs_b")
            .context("missing router bias")?;
        let norm = b
            .device_vectors
            .get("moe_up_norm.weight")
            .context("missing routed norm")?;
        ensure!(
            up.len() == c.expert_count
                && down.len() == c.expert_count
                && bias.len() == c.expert_count
                && norm.len() == c.expert_latent_dim
                && b.expert_hidden == c.expert_intermediate_size
        );
        self.mm.project(
            g,
            b.matrix("ffn_gate_inp.weight")?,
            &self.router_x,
            &mut self.router,
            rows,
        )?;
        self.mm.project(
            g,
            b.matrix("moe_down_proj.weight")?,
            &self.router_x,
            &mut self.latent,
            rows,
        )?;
        status(
            unsafe {
                ampweave_m5_batch_experts(
                    g.raw(),
                    rows.try_into()?,
                    c.expert_count.try_into()?,
                    c.expert_used_count.try_into()?,
                    c.expert_latent_dim.try_into()?,
                    b.expert_hidden.try_into()?,
                    c.squared_relu_tanh_clamp_scale,
                    c.expert_weight_scale,
                    c.rms_norm_eps,
                    g.read(&self.router),
                    g.read(bias),
                    g.read(&self.latent),
                    g.read(up),
                    g.read(down),
                    g.read(norm),
                    g.write(&mut self.route_ids),
                    g.write(&mut self.weights),
                    g.write(&mut self.counts),
                    g.write(&mut self.list),
                    g.write(&mut self.hidden),
                    g.write(&mut self.expert_y),
                    g.write(&mut self.sum),
                    g.write(&mut self.logits),
                )
            },
            "Mistral grouped experts",
        )?;
        self.mm.project(
            g,
            b.matrix("moe_up_proj.weight")?,
            &self.logits,
            &mut self.routed,
            rows,
        )
    }

    pub(super) fn run(
        &mut self,
        runner: &Runner,
        dev: &mut RequestState,
        tokens: &[u32],
        id: super::RequestId,
    ) -> Result<()> {
        let g = &runner.gpu;
        let c = &runner.weights.config;
        let rows = tokens.len();
        ensure!(rows > 0 && rows <= self.rows && dev.position + rows <= dev.capacity);
        let ids = g.upload(&tokens.iter().map(|&x| x as i32).collect::<Vec<_>>())?;
        let Matrix::Packed(embedding) = &runner.weights.embedding else {
            anyhow::bail!("invalid embedding")
        };
        embedding.gather_q8_exact(g, &ids, &mut self.x)?;
        runner.scatter_images(id, dev.position, rows, &mut self.x)?;
        status(
            unsafe {
                ampweave_m5_batch_embed(
                    g.raw(),
                    g.write(&mut self.residual),
                    g.read(&self.x),
                    rows.try_into()?,
                    c.hidden_size.try_into()?,
                    c.wide_residual_count.try_into()?,
                )
            },
            "Mistral batch embedding",
        )?;
        for b in &runner.weights.blocks {
            if b.routed_ffn {
                Self::read(
                    g,
                    c,
                    b,
                    &self.residual,
                    &mut self.router_x,
                    rows,
                    "moe_sc_read.weight",
                    "moe_sc_norm.weight",
                )?;
            }
            if b.mixer != '-' {
                Self::read(
                    g,
                    c,
                    b,
                    &self.residual,
                    &mut self.x,
                    rows,
                    "attn_read.weight",
                    "attn_norm.weight",
                )?;
                match b.mixer {
                    'M' => self.gdp(g, c, b, dev, rows)?,
                    '*' => self.attention(g, c, b, dev, rows)?,
                    _ => anyhow::bail!("unsupported Mistral mixer"),
                }
                self.write(g, c, b, rows, true, false)?;
            }
            if b.routed_ffn || b.mixer == '-' {
                if b.routed_ffn {
                    self.moe(g, c, b, rows)?;
                }
                Self::read(
                    g,
                    c,
                    b,
                    &self.residual,
                    &mut self.x,
                    rows,
                    "ffn_read.weight",
                    "ffn_norm.weight",
                )?;
                let (up, down) = if b.routed_ffn {
                    ("ffn_up_shexp.weight", "ffn_down_shexp.weight")
                } else {
                    ("ffn_up.weight", "ffn_down.weight")
                };
                let w = b.matrix(up)?;
                self.mm.project(g, w, &self.x, &mut self.hidden, rows)?;
                g.mistral5_sqrelu(
                    &mut self.hidden,
                    rows * w.output(),
                    c.squared_relu_tanh_clamp_scale,
                )?;
                self.mm
                    .project(g, b.matrix(down)?, &self.hidden, &mut self.result, rows)?;
                self.write(g, c, b, rows, false, b.routed_ffn)?;
            }
        }
        let width = c.hidden_size * c.wide_residual_count;
        g.copy_view(
            &self.residual.slice((rows - 1) * width..rows * width),
            &mut dev.residual,
        )?;
        dev.position += rows;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires an isolated CUDA device"]
    fn chunked_attention_excludes_future_rows_across_sparse_boundary() -> Result<()> {
        let g = Gpu::open_ampweave(&std::env::var("CUDA_VISIBLE_DEVICES")?)?;
        const ROWS: usize = 23;
        const START: usize = 2045;
        const TOP: usize = 2048;
        const END: usize = START + ROWS;
        let q = g.zeros::<f32>(ROWS * 16 * 256)?;
        let k = g.zeros::<f32>(ROWS * 256)?;
        let mut values = vec![0f32; ROWS * 256];
        let mut keys = vec![0f32; ROWS * 128];
        for i in 0..ROWS {
            values[i * 256..(i + 1) * 256].fill((i + 1) as f32 / 4.);
            keys[i * 128] = (i + 1) as f32;
        }
        let v = g.upload(&values)?;
        let ik = g.upload(&keys)?;
        let iq = g.upload(&vec![1f32; ROWS * 4 * 128])?;
        let iw = g.upload(&[1f32; ROWS * 4])?;
        // Seven score rows force both a split and a short final group.
        let mut scratch = g.zeros::<f32>(END * 7)?;
        let mut selected = g.zeros::<i32>(ROWS * TOP)?;
        let mut out = g.zeros::<f32>(q.len())?;
        for bytes in [1usize, 2, 4] {
            let stride = bytes * 256 + if bytes == 1 { 2 } else { 0 };
            let mut ck = g.zeros::<u8>(END * stride)?;
            let mut cv = g.zeros::<u8>(END * stride)?;
            let mut index = g.zeros::<u8>(END * 128 * bytes.max(2))?;
            status(
                unsafe {
                    ampweave_m5_batch_attention(
                        g.raw(),
                        ROWS as i32,
                        START as i32,
                        16,
                        1,
                        256,
                        bytes as i32,
                        4,
                        128,
                        TOP as i32,
                        g.read(&q),
                        g.read(&k),
                        g.read(&v),
                        g.read(&iq),
                        g.read(&ik),
                        g.read(&iw),
                        g.write(&mut ck),
                        g.write(&mut cv),
                        g.write(&mut index),
                        g.write(&mut scratch),
                        scratch.len(),
                        g.write(&mut selected),
                        g.write(&mut out),
                    )
                },
                "test chunked attention",
            )?;
            let chosen = g.download(&selected)?;
            for (row, data) in g.download(&out)?.chunks_exact(16 * 256).enumerate() {
                let len = START + row + 1;
                if len > TOP {
                    let mut seen = vec![false; len];
                    for &id in &chosen[row * TOP..(row + 1) * TOP] {
                        assert!(id >= 0 && (id as usize) < len);
                        assert!(!std::mem::replace(&mut seen[id as usize], true));
                    }
                    assert!(seen[START..].iter().all(|&x| x));
                }
                let expected = ((row + 1) * (row + 2)) as f32 / (8 * len.min(TOP)) as f32;
                let tol = if bytes == 1 { 1e-4 } else { 1e-6 };
                assert!(data.iter().all(|x| (*x - expected).abs() < tol));
            }
        }
        Ok(())
    }
}
