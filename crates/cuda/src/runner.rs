use crate::{
    native::{Gpu, PageDims, PagePlan, Sequence},
    probes::{marlin_scales, marlin_zeros},
};
use ampweave_core::{
    model::{Dtype, Layout, Qwen3, Snapshot},
    scheduler::{Batch, RequestId, ScoreRow},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use half::{bf16, f16};

type Plane = CudaSlice<u16>;

#[derive(Clone, Copy)]
pub enum ProjectionMode {
    Eager,
    Marlin,
    Exl3Attention,
    Exl3SingleRow,
    Exl3MultiRow,
}

enum Projection {
    AwqDense(Plane),
    Exl3Resident(Plane),
    Awq {
        w: CudaSlice<u32>,
        z: CudaSlice<u32>,
        s: Plane,
        fp16_scale: bool,
    },
    Marlin {
        w: CudaSlice<u32>,
        z: CudaSlice<u32>,
        s: Plane,
    },
    Exl3 {
        w: Plane,
        su: Plane,
        sv: Plane,
        bits: usize,
        attention: bool,
    },
}

enum Scratch {
    Dense {
        weights: Plane,
        gemv: Option<Exl3Gemv>,
    },
    Marlin {
        locks: CudaSlice<i32>,
        reduce: CudaSlice<f32>,
    },
}

struct Exl3Gemv {
    rotated: Plane,
    max_blocks: i32,
    mlp_partial: Option<CudaSlice<f32>>,
    multirow: bool,
    decode_only: bool,
    used_resident_prefill: bool,
}

impl Projection {
    fn load(
        gpu: &Gpu,
        snapshot: &Snapshot,
        name: &str,
        mode: ProjectionMode,
        resident: Option<&mut usize>,
    ) -> Result<Self> {
        let read16 = |suffix| snapshot.read_tensor_u16(&format!("{name}.{suffix}"));
        let read32 = |suffix| snapshot.read_tensor_u32(&format!("{name}.{suffix}"));
        Ok(match snapshot.layout {
            Layout::Awq if matches!(mode, ProjectionMode::Marlin) => {
                let scale_tensor = &snapshot.tensors[&format!("{name}.scales")];
                let (k, n) = (scale_tensor.shape[0] * 128, scale_tensor.shape[1]);
                let original = gpu.upload(&read32("qweight")?)?;
                let w = gpu.marlin_repack(&original, k, n)?;
                let z = gpu.upload(&marlin_zeros(&read32("qzeros")?))?;
                let s = gpu.upload(&marlin_scales(&read16("scales")?, scale_tensor.dtype))?;
                Self::Marlin { w, z, s }
            }
            Layout::Awq => {
                let w = gpu.upload(&read32("qweight")?)?;
                let z = gpu.upload(&read32("qzeros")?)?;
                let s = gpu.upload(&read16("scales")?)?;
                let scale = &snapshot.tensors[&format!("{name}.scales")];
                let fp16_scale = scale.dtype == Dtype::F16;
                if let Some(remaining) = resident {
                    let (k, n) = (scale.shape[0] * 128, scale.shape[1]);
                    let packed_bytes = 4 * (w.len() + z.len()) + 2 * s.len();
                    let extra = (2 * k * n)
                        .checked_sub(packed_bytes)
                        .context("invalid resident AWQ weight size")?;
                    if extra <= *remaining {
                        let mut dense = gpu.zeros(k * n)?;
                        gpu.dequant_awq(&w, &z, &s, &mut dense, (k, n), fp16_scale)?;
                        *remaining -= extra;
                        return Ok(Self::AwqDense(dense));
                    }
                }
                Self::Awq {
                    w,
                    z,
                    s,
                    fp16_scale,
                }
            }
            Layout::Exl3 => {
                ensure!(
                    !snapshot.tensors.contains_key(&format!("{name}.mcg"))
                        && !snapshot.tensors.contains_key(&format!("{name}.mul1")),
                    "unsupported EXL3 codebook"
                );
                let w = gpu.upload(&read16("trellis")?)?;
                let su = gpu.upload(&read16("suh")?)?;
                let sv = gpu.upload(&read16("svh")?)?;
                let bits = snapshot.tensors[&format!("{name}.trellis")].shape[2] / 16;
                if bits == 4
                    && let Some(remaining) = resident
                {
                    let (k, n) = (su.len(), sv.len());
                    let packed_bytes = 2 * (w.len() + su.len() + sv.len());
                    let extra = (2 * k * n)
                        .checked_sub(packed_bytes)
                        .context("invalid EXL3 resident weight size")?;
                    if extra <= *remaining {
                        let mut dense = gpu.zeros(k * n)?;
                        gpu.exl3_reconstruct(&w, &su, &sv, &mut dense, (k, n, bits))?;
                        // Wait for the last read before releasing the packed tensors.
                        gpu.synchronize()?;
                        *remaining -= extra;
                        return Ok(Self::Exl3Resident(dense));
                    }
                }
                Self::Exl3 {
                    w,
                    su,
                    sv,
                    bits,
                    attention: name.contains(".self_attn."),
                }
            }
        })
    }

    fn linear(
        &self,
        gpu: &Gpu,
        x: &Plane,
        out: &mut Plane,
        scratch: &mut Scratch,
        (m, k, n): (usize, usize, usize),
    ) -> Result<()> {
        if let Self::AwqDense(dense) = self {
            return gpu.gemm(x, dense, out, (m, k, n), false, false);
        }
        if let Self::Exl3Resident(dense) = self {
            let Scratch::Dense {
                gemv: Some(gemv), ..
            } = scratch
            else {
                anyhow::bail!("resident EXL3 weights require MLP scratch");
            };
            if m == 1 || ((2..=4).contains(&m) && gemv.decode_only) {
                let partial = gemv
                    .mlp_partial
                    .as_mut()
                    .context("missing EXL3 MLP partials")?;
                return gpu.exl3_resident_mlp(x, dense, out, partial, (m, k, n));
            }
            gpu.gemm(x, dense, out, (m, k, n), true, false)?;
            gemv.used_resident_prefill = true;
            return Ok(());
        }
        let (fp16, dense) = match (self, scratch) {
            (
                Self::Awq {
                    w,
                    z,
                    s,
                    fp16_scale,
                },
                Scratch::Dense { weights, .. },
            ) => {
                gpu.dequant_awq(w, z, s, weights, (k, n), *fp16_scale)?;
                (false, weights)
            }
            (
                Self::Exl3 {
                    w,
                    su,
                    sv,
                    bits,
                    attention,
                },
                Scratch::Dense { weights, gemv },
            ) => {
                if m == 1
                    && *bits == 4
                    && let Some(gemv) = gemv
                {
                    if *attention {
                        return gpu.exl3_gemv(
                            x,
                            w,
                            su,
                            sv,
                            out,
                            &mut gemv.rotated,
                            (k, n),
                            gemv.max_blocks,
                        );
                    }
                    if let Some(partial) = &mut gemv.mlp_partial {
                        return gpu.exl3_mlp_dot(x, w, su, sv, out, partial, (k, n));
                    }
                }
                if !*attention
                    && *bits == 4
                    && (2..=4).contains(&m)
                    && let Some(gemv) = gemv
                    && gemv.decode_only
                    && let Some(partial) = &mut gemv.mlp_partial
                {
                    return gpu.exl3_mlp_rows(x, w, su, sv, out, partial, (m, k, n));
                }
                gpu.exl3_reconstruct(w, su, sv, weights, (k, n, *bits))?;
                (true, weights)
            }
            (Self::Marlin { w, z, s }, Scratch::Marlin { locks, reduce }) => {
                return gpu.marlin(x, w, z, s, out, reduce, locks, (m, k, n));
            }
            _ => anyhow::bail!("projection scratch does not match the loaded kernel"),
        };
        gpu.gemm(x, dense, out, (m, k, n), fp16, false)
    }
}

struct Layer {
    input_norm: Plane,
    post_norm: Plane,
    q_norm: Plane,
    k_norm: Plane,
    q: Projection,
    k: Projection,
    v: Projection,
    o: Projection,
    gate: Projection,
    up: Projection,
    down: Projection,
    keys: Plane,
    values: Plane,
}

enum Head {
    Tied,
    Dense(Plane),
    Exl3Dense(Plane),
}

pub struct Eager {
    config: Qwen3,
    dims: PageDims,
    rows: usize,
    slots: usize,
    fp16: bool,
    wide_exl3_prefill: bool,
    used_wide_exl3_prefill: bool,
    layers: Vec<Layer>,
    embedding: Plane,
    norm: Plane,
    head: Head,
    x: Plane,
    z: Plane,
    residual: Plane,
    q: Plane,
    k: Plane,
    v: Plane,
    attn: Plane,
    gate: Plane,
    up: Plane,
    scratch: Scratch,
    chosen: Plane,
    logits: CudaSlice<f32>,
    greedy: Option<GreedyScratch>,
    gpu: Gpu,
}

struct GreedyScratch {
    scores: CudaSlice<f32>,
    indices: CudaSlice<i32>,
    winners: CudaSlice<i32>,
}

impl Eager {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        gpu: Gpu,
        snapshot: Snapshot,
        page: usize,
        pool: usize,
        slots: usize,
        row_chunk: usize,
        limit_bytes: u64,
        awq_resident_mib: u32,
        exl3_resident_mib: u32,
        mode: ProjectionMode,
        gpu_greedy: bool,
        wide_exl3_prefill: bool,
    ) -> Result<Self> {
        let m = &snapshot.config;
        let fp16 = snapshot.layout == Layout::Exl3;
        let marlin = matches!(mode, ProjectionMode::Marlin);
        let multirow = matches!(mode, ProjectionMode::Exl3MultiRow);
        let exl3_mlp = multirow || matches!(mode, ProjectionMode::Exl3SingleRow);
        let exl3_attention = exl3_mlp || matches!(mode, ProjectionMode::Exl3Attention);
        ensure!(
            !wide_exl3_prefill
                || (fp16
                    && multirow
                    && page == 256
                    && slots >= 3
                    && row_chunk >= 256
                    && (m.num_attention_heads, m.num_key_value_heads) == (40, 8)),
            "wide prefill requires EXL3 multi-row with 256-token pages and at least three slots"
        );
        ensure!(!marlin || !fp16, "Marlin requires the AWQ snapshot");
        ensure!(
            fp16 || !exl3_attention,
            "EXL3 attention GEMV requires the EXL3 snapshot"
        );
        ensure!(
            awq_resident_mib <= 4096
                && (awq_resident_mib == 0 || (!fp16 && !marlin && m.hidden_size == 5120)),
            "resident weights require 14B AWQ eager and at most 4096 MiB of headroom"
        );
        ensure!(
            awq_resident_mib <= 3072
                || (awq_resident_mib == 4096
                    && gpu.supports_cmp_residency()?
                    && gpu_greedy
                    && page == 16
                    && pool == 49_152
                    && slots == 4
                    && row_chunk == 512
                    && limit_bytes == 22 << 30),
            "4096 MiB AWQ residency requires 74 SMs on SM80, GPU greedy, four slots, 49152 KV tokens, and 512-row scratch under 22 GiB"
        );
        ensure!(
            exl3_resident_mib == 0
                || (matches!(exl3_resident_mib, 3072 | 4096)
                    && fp16
                    && multirow
                    && slots == 4
                    && !wide_exl3_prefill
                    && (m.hidden_size, m.intermediate_size) == (5120, 17408)
                    && gpu.supports_cmp_residency()?),
            "EXL3 residency requires 3072 or 4096 MiB, 14B EXL3 multi-row, four slots, \
             ordinary attention and a 74-SM SM80 device"
        );
        ensure!(
            page == if fp16 { 256 } else { 16 }
                && pool > 0
                && pool.is_multiple_of(page)
                && (1..=4).contains(&slots)
                && row_chunk <= 1024
                && row_chunk > 0,
            "invalid eager runner budget"
        );
        let rows = row_chunk + slots;
        let (h, ff, q, kv) = (
            m.hidden_size,
            m.intermediate_size,
            m.q_width(),
            m.kv_width(),
        );
        let dense = h * ff.max(q).max(kv);
        let mlp_partial = if exl3_mlp {
            dense / 128 * if multirow { slots } else { 1 }
        } else {
            0
        };
        let linear_scratch = if marlin {
            4 * gpu.sm_count * (64 * 256 + 1) + dense / 2
        } else {
            2 * (dense + if exl3_attention { h.max(q) } else { 0 }) + 4 * mlp_partial
        };
        let gemv_grid = exl3_attention
            .then(|| gpu.exl3_gemv_grid_limit())
            .transpose()?;
        // Include the reconstructed head and its packed source in the load budget.
        let resident_head = if fp16 && !m.tie_word_embeddings {
            2 * h * m.vocab_size
        } else {
            0
        };
        let scratch = linear_scratch
            + resident_head
            + 2 * (rows * (h * 3 + q * 2 + kv * 2 + ff * 2) + slots * h)
            + 4 * slots * m.vocab_size;
        let kv_bytes = pool * m.kv_bytes_per_token();
        let resident_budget =
            (awq_resident_mib as usize + exl3_resident_mib as usize) * 1024 * 1024;
        let provisioned = snapshot
            .stored_bytes()
            .checked_add((scratch + kv_bytes + resident_budget) as u64)
            .context("device memory estimate overflow")?;
        let (free, _) = gpu.memory()?;
        ensure!(
            provisioned + 384 * 1024 * 1024 <= limit_bytes.min(free as u64),
            "eager weights, KV and workspace exceed configured memory budget"
        );
        let float = |key: &str| -> Result<Plane> {
            let mut data = snapshot.read_tensor_u16(key)?;
            match (snapshot.tensors[key].dtype, fp16) {
                (Dtype::Bf16, true) => data
                    .iter_mut()
                    .for_each(|v| *v = f16::from_f32(bf16::from_bits(*v).to_f32()).to_bits()),
                (Dtype::F16, false) => data
                    .iter_mut()
                    .for_each(|v| *v = bf16::from_f32(f16::from_bits(*v).to_f32()).to_bits()),
                _ => {}
            }
            gpu.upload(&data)
        };
        let embedding = float("model.embed_tokens.weight")?;
        let norm = float("model.norm.weight")?;
        let head = if m.tie_word_embeddings {
            Head::Tied
        } else if fp16 {
            let Projection::Exl3 {
                w, su, sv, bits, ..
            } = Projection::load(&gpu, &snapshot, "lm_head", ProjectionMode::Eager, None)?
            else {
                anyhow::bail!("EXL3 output head has an unexpected layout");
            };
            let mut weight = gpu.zeros(h * m.vocab_size)?;
            gpu.exl3_reconstruct(&w, &su, &sv, &mut weight, (h, m.vocab_size, bits))?;
            Head::Exl3Dense(weight)
        } else {
            Head::Dense(float("lm_head.weight")?)
        };
        let mut layers = Vec::with_capacity(m.num_hidden_layers);
        let mut remaining = resident_budget;
        let mut exl3_resident_count = 0;
        for i in 0..m.num_hidden_layers {
            let prefix = format!("model.layers.{i}");
            let mut proj = |key: &str| {
                let budget = (remaining > 0 && key.starts_with("mlp.")).then_some(&mut remaining);
                let projection =
                    Projection::load(&gpu, &snapshot, &format!("{prefix}.{key}"), mode, budget)?;
                exl3_resident_count +=
                    usize::from(matches!(&projection, Projection::Exl3Resident(_)));
                Ok::<_, anyhow::Error>(projection)
            };
            layers.push(Layer {
                input_norm: float(&format!("{prefix}.input_layernorm.weight"))?,
                post_norm: float(&format!("{prefix}.post_attention_layernorm.weight"))?,
                q_norm: float(&format!("{prefix}.self_attn.q_norm.weight"))?,
                k_norm: float(&format!("{prefix}.self_attn.k_norm.weight"))?,
                q: proj("self_attn.q_proj")?,
                k: proj("self_attn.k_proj")?,
                v: proj("self_attn.v_proj")?,
                o: proj("self_attn.o_proj")?,
                gate: proj("mlp.gate_proj")?,
                up: proj("mlp.up_proj")?,
                down: proj("mlp.down_proj")?,
                keys: gpu.zeros(pool * kv)?,
                values: gpu.zeros(pool * kv)?,
            });
        }
        if exl3_resident_mib > 0 {
            ensure!(
                exl3_resident_count > 0,
                "no EXL3 MLP projections fit the residency budget"
            );
            eprintln!(
                "Resident EXL3 projections: {exl3_resident_count}, {} net additional MiB",
                (resident_budget - remaining) / (1024 * 1024)
            );
        } else if awq_resident_mib > 0 {
            eprintln!(
                "Resident AWQ projections use {} additional MiB",
                (resident_budget - remaining) / (1024 * 1024)
            );
        }
        let dims = PageDims {
            page_size: page,
            page_capacity: pool / page,
            q_heads: m.num_attention_heads,
            kv_heads: m.num_key_value_heads,
        };
        let eager = Self {
            dims,
            rows,
            slots,
            fp16,
            wide_exl3_prefill,
            used_wide_exl3_prefill: false,
            embedding,
            norm,
            head,
            layers,
            x: gpu.zeros(rows * h)?,
            z: gpu.zeros(rows * h)?,
            residual: gpu.zeros(rows * h)?,
            q: gpu.zeros(rows * q)?,
            k: gpu.zeros(rows * kv)?,
            v: gpu.zeros(rows * kv)?,
            attn: gpu.zeros(rows * q)?,
            gate: gpu.zeros(rows * ff)?,
            up: gpu.zeros(rows * ff)?,
            scratch: if marlin {
                Scratch::Marlin {
                    locks: gpu.zeros(gpu.sm_count)?,
                    reduce: gpu.zeros(gpu.sm_count * 64 * 256)?,
                }
            } else {
                Scratch::Dense {
                    weights: gpu.zeros(dense)?,
                    gemv: gemv_grid
                        .map(|max_blocks| -> Result<_> {
                            Ok(Exl3Gemv {
                                rotated: gpu.zeros(h.max(q))?,
                                max_blocks,
                                mlp_partial: (mlp_partial > 0)
                                    .then(|| gpu.zeros(mlp_partial))
                                    .transpose()?,
                                multirow,
                                decode_only: false,
                                used_resident_prefill: false,
                            })
                        })
                        .transpose()?,
                }
            },
            chosen: gpu.zeros(slots * h)?,
            logits: gpu.zeros(slots * m.vocab_size)?,
            greedy: gpu_greedy
                .then(|| -> Result<_> {
                    Ok(GreedyScratch {
                        scores: gpu.zeros(slots * 32)?,
                        indices: gpu.zeros(slots * 32)?,
                        winners: gpu.zeros(slots)?,
                    })
                })
                .transpose()?,
            config: snapshot.config,
            gpu,
        };
        eager.gpu.synchronize()?;
        Ok(eager)
    }

    pub fn warmup(&mut self) -> Result<()> {
        use ampweave_core::scheduler::Work;
        let batch = Batch {
            epoch: 0,
            items: vec![Work {
                id: 0,
                start_pos: 0,
                tokens: vec![self.config.eos_token_id],
                pages: vec![0].into(),
                logits: true,
                prefill: true,
                save_state: false,
            }],
        };
        let rows = self.score(&batch, true)?;
        ensure!(
            rows.len() == 1
                && match &rows[0].1 {
                    ScoreRow::Logits(scores) => scores.iter().all(|x| x.is_finite()),
                    ScoreRow::Greedy(id) => *id < self.config.vocab_size as u32,
                    ScoreRow::Invalid => false,
                },
            "invalid model warmup logits"
        );
        Ok(())
    }

    // Returns after the owner stream completes. This is the page retirement
    // boundary and is the only host sync in a forward step.
    pub fn forward(&mut self, batch: &Batch) -> Result<Vec<(RequestId, Vec<f32>)>> {
        self.score(batch, false)?
            .into_iter()
            .map(|(id, row)| match row {
                ScoreRow::Logits(scores) => Ok((id, scores)),
                _ => anyhow::bail!("expected complete logits"),
            })
            .collect()
    }

    pub fn used_wide_prefill(&self) -> bool {
        self.used_wide_exl3_prefill
    }

    pub fn used_resident_prefill(&self) -> bool {
        matches!(
            &self.scratch,
            Scratch::Dense { gemv: Some(gemv), .. } if gemv.used_resident_prefill
        )
    }

    pub fn score(
        &mut self,
        batch: &Batch,
        greedy_only: bool,
    ) -> Result<Vec<(RequestId, ScoreRow)>> {
        let m = &self.config;
        let fp16 = self.fp16;
        let sequences = batch
            .items
            .iter()
            .map(|item| Sequence {
                pages: &item.pages,
                kv_len: item.start_pos.saturating_add(item.tokens.len()),
                q_len: item.tokens.len(),
            })
            .collect::<Vec<_>>();
        let allow_wide = self.wide_exl3_prefill
            && batch
                .items
                .iter()
                .all(|item| item.tokens.len() == if item.prefill { 256 } else { 1 });
        let plan = PagePlan::with_wide_prefill(self.dims, &sequences, allow_wide)?;
        self.used_wide_exl3_prefill = plan.uses_wide_prefill();
        let rows = plan.rows;
        if let Scratch::Dense {
            gemv: Some(gemv), ..
        } = &mut self.scratch
        {
            gemv.decode_only = gemv.multirow && batch.items.iter().all(|item| !item.prefill);
            gemv.used_resident_prefill = false;
        }
        ensure!(
            rows <= self.rows && sequences.len() <= self.slots,
            "batch exceeds eager scratch"
        );
        let mut ids = Vec::with_capacity(rows);
        let mut pos = Vec::with_capacity(rows);
        let mut logits = Vec::new();
        for item in &batch.items {
            for (i, &token) in item.tokens.iter().enumerate() {
                ensure!(
                    (token as usize) < m.vocab_size,
                    "token outside model vocabulary"
                );
                ids.push(token.try_into()?);
                pos.push((item.start_pos + i).try_into()?);
            }
            if item.logits {
                logits.push((item.id, i32::try_from(ids.len() - 1)?));
            }
        }
        let gpu = &self.gpu;
        let pos = gpu.upload(&pos)?;
        let gd = plan.upload(gpu)?;
        let (h, ff, q, kv) = (
            m.hidden_size,
            m.intermediate_size,
            m.q_width(),
            m.kv_width(),
        );
        let (eps, theta) = (m.rms_norm_eps, m.rope_theta);
        gpu.gather(&ids, &self.embedding, &mut self.x, h)?;
        for layer in &mut self.layers {
            gpu.norm(&self.x, &layer.input_norm, &mut self.z, rows, eps, fp16)?;
            layer
                .q
                .linear(gpu, &self.z, &mut self.q, &mut self.scratch, (rows, h, q))?;
            layer
                .k
                .linear(gpu, &self.z, &mut self.k, &mut self.scratch, (rows, h, kv))?;
            layer
                .v
                .linear(gpu, &self.z, &mut self.v, &mut self.scratch, (rows, h, kv))?;
            gpu.head_norm_rope(
                &mut self.q,
                &layer.q_norm,
                &pos,
                (m.num_attention_heads, eps, theta, fp16),
            )?;
            gpu.head_norm_rope(
                &mut self.k,
                &layer.k_norm,
                &pos,
                (m.num_key_value_heads, eps, theta, fp16),
            )?;
            gpu.append(&plan, &gd, &self.k, &mut layer.keys)?;
            gpu.append(&plan, &gd, &self.v, &mut layer.values)?;
            gpu.paged_attention(
                &gd,
                &self.q,
                &layer.keys,
                &layer.values,
                &mut self.attn,
                fp16,
            )?;
            layer.o.linear(
                gpu,
                &self.attn,
                &mut self.residual,
                &mut self.scratch,
                (rows, q, h),
            )?;
            gpu.elementwise(&mut self.x, &self.residual, rows * h, false, fp16)?;
            gpu.norm(&self.x, &layer.post_norm, &mut self.z, rows, eps, fp16)?;
            layer.gate.linear(
                gpu,
                &self.z,
                &mut self.gate,
                &mut self.scratch,
                (rows, h, ff),
            )?;
            layer
                .up
                .linear(gpu, &self.z, &mut self.up, &mut self.scratch, (rows, h, ff))?;
            gpu.elementwise(&mut self.gate, &self.up, rows * ff, true, fp16)?;
            layer.down.linear(
                gpu,
                &self.gate,
                &mut self.residual,
                &mut self.scratch,
                (rows, ff, h),
            )?;
            gpu.elementwise(&mut self.x, &self.residual, rows * h, false, fp16)?;
        }
        if logits.is_empty() {
            gpu.synchronize()?;
            return Ok(vec![]);
        }
        let indices = logits.iter().map(|&(_, index)| index).collect::<Vec<_>>();
        gpu.gather(&indices, &self.x, &mut self.chosen, h)?;
        gpu.norm(
            &self.chosen,
            &self.norm,
            &mut self.z,
            indices.len(),
            eps,
            fp16,
        )?;
        let shape = (indices.len(), h, m.vocab_size);
        match &self.head {
            Head::Tied => gpu.gemm(
                &self.z,
                &self.embedding,
                &mut self.logits,
                shape,
                fp16,
                true,
            )?,
            Head::Dense(w) => gpu.gemm(&self.z, w, &mut self.logits, shape, fp16, true)?,
            Head::Exl3Dense(w) => gpu.gemm(&self.z, w, &mut self.logits, shape, true, false)?,
        }
        if greedy_only && let Some(greedy) = self.greedy.as_mut() {
            let ids = gpu.argmax(
                &self.logits,
                &mut greedy.scores,
                &mut greedy.indices,
                &mut greedy.winners,
                (indices.len(), m.vocab_size),
            )?;
            return Ok(logits
                .into_iter()
                .zip(ids)
                .map(|((req, _), id)| (req, ScoreRow::from_pick(id)))
                .collect());
        }
        let host = gpu.download_prefix(&self.logits, indices.len() * m.vocab_size)?;
        Ok(logits
            .into_iter()
            .zip(host.chunks_exact(m.vocab_size))
            .map(|((id, _), row)| (id, ScoreRow::Logits(row.to_vec())))
            .collect())
    }
}
