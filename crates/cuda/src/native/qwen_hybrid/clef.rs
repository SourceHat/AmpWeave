//! Clef's GGUF backbone reuses the Qwen attention and gated delta kernels.
mod head;

use super::*;
use crate::native::{gguf::PackedLinear as GgufLinear, inkling::loader::Stager};
use ampweave_core::gguf::{
    Archive, WeightType,
    clef::{Layout, Prompt},
};

fn floats(a: &Archive, name: &str) -> Result<Vec<f32>> {
    let t = a
        .tensors()
        .get(name)
        .with_context(|| format!("missing {name}"))?;
    let mut bytes = vec![0; t.bytes.try_into()?];
    a.read_range(name, 0, &mut bytes)?;
    Ok(match t.ty {
        WeightType::F32 => bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
        WeightType::Bf16 => bytes
            .chunks_exact(2)
            .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        WeightType::Q8_0 => bytes
            .chunks_exact(34)
            .flat_map(|block| {
                let scale = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
                block[2..].iter().map(move |&b| scale * (b as i8) as f32)
            })
            .collect(),
        _ => anyhow::bail!("invalid Clef coefficient dtype: {name}"),
    })
}

fn packed(a: &Archive, s: &mut Stager<'_>, name: &str) -> Result<GgufLinear> {
    let t = a
        .tensors()
        .get(name)
        .with_context(|| format!("missing {name}"))?;
    let [input, output] = t.dimensions.as_slice() else {
        anyhow::bail!("invalid Clef matrix {name}");
    };
    let mut source = a.tensor_reader(name)?;
    let blocks = s.upload(&mut source, t.bytes.try_into()?, |_| Ok(()))?;
    GgufLinear::from_blocks(t.ty, (*input).try_into()?, (*output).try_into()?, blocks)
}

fn layer(
    gpu: &Gpu,
    a: &Archive,
    s: &mut Stager<'_>,
    c: &TextConfig,
    i: usize,
    int8_projection: bool,
) -> Result<Layer> {
    let name = |part| format!("blk.{i}.{part}");
    let coeff = |part| floats(a, &name(part));
    let f16 = |part| {
        gpu.upload(
            &coeff(part)?
                .into_iter()
                .map(|x| f16::from_f32(x).to_bits())
                .collect::<Vec<_>>(),
        )
    };
    let mut linear = |part| {
        let name = name(part);
        let w = packed(a, s, &name)?;
        let dim = &a.tensors()[&name].dimensions;
        let w = if int8_projection {
            LinearWeights::GgufTensor(w.repack_q8_tensor(gpu)?)
        } else {
            LinearWeights::Gguf(w)
        };
        Ok::<_, anyhow::Error>(Linear {
            input: dim[0].try_into()?,
            output: dim[1].try_into()?,
            w,
        })
    };
    let attention = match c.layer_types[i] {
        LayerKind::FullAttention => {
            // The GGUF conversion folded the learned offset into Q/K norm.
            let qk = |part| {
                gpu.upload(
                    &coeff(part)?
                        .into_iter()
                        .map(|x| x - 1.0)
                        .collect::<Vec<_>>(),
                )
            };
            Attention::Full(Box::new(Full {
                q: linear("attn_q.weight")?,
                k: linear("attn_k.weight")?,
                v: linear("attn_v.weight")?,
                o: linear("attn_output.weight")?,
                q_norm: qk("attn_q_norm.weight")?,
                k_norm: qk("attn_k_norm.weight")?,
            }))
        }
        LayerKind::LinearAttention => {
            let conv = coeff("ssm_conv1d.weight")?
                .into_iter()
                .map(|x| bf16::from_f32(x).to_bits())
                .collect::<Vec<_>>();
            let rate = coeff("ssm_a")?;
            ensure!(
                rate.iter().all(|x| x.is_finite() && *x < 0.),
                "invalid Clef delta decay"
            );
            let log = rate.into_iter().map(|x| (-x).ln()).collect::<Vec<_>>();
            Attention::Recurrent(Box::new(Recurrent {
                qkv: linear("attn_qkv.weight")?,
                z: linear("attn_gate.weight")?,
                o: linear("ssm_out.weight")?,
                a: f16("ssm_alpha.weight")?,
                b: f16("ssm_beta.weight")?,
                coefficients: qwen_gdn::Weights::upload(
                    gpu,
                    c.into(),
                    &conv,
                    &log,
                    &coeff("ssm_dt.bias")?,
                    &coeff("ssm_norm.weight")?,
                    c.rms_norm_eps,
                )?
                .with_tiled_heads(),
            }))
        }
    };
    Ok(Layer {
        input: f16("attn_norm.weight")?,
        post: f16("post_attention_norm.weight")?,
        attention,
        gate: linear("ffn_gate.weight")?,
        up: linear("ffn_up.weight")?,
        down: linear("ffn_down.weight")?,
        routing: None,
    })
}

pub struct Runner {
    gpu: Gpu,
    layout: Layout,
    context: usize,
    rows: usize,
    head_budget: u64,
    embedding: GgufLinear,
    lexical: GgufLinear,
    norm: Plane,
    layers: Vec<Layer>,
    full: VisitState,
    recurrent: VisitState,
    pages: Rc<PageTable>,
    scratch: Scratch,
    head: head::Head,
}

type Chunk = (CudaSlice<i32>, CudaSlice<i32>, Sequence);

#[derive(Clone, Copy, Default)]
pub struct Diagnostic {
    pub dense_kv: bool,
    pub round_gguf_activation: bool,
    pub int8_projection: bool,
}

impl Runner {
    pub fn load(
        gpu: Gpu,
        archive: Archive,
        layout: Layout,
        context: usize,
        rows: usize,
        limit: Option<u64>,
    ) -> Result<Self> {
        Self::load_with_diagnostic(
            gpu,
            archive,
            layout,
            context,
            rows,
            limit,
            Diagnostic::default(),
        )
    }

    pub fn load_with_diagnostic(
        gpu: Gpu,
        archive: Archive,
        layout: Layout,
        context: usize,
        rows: usize,
        limit: Option<u64>,
        diagnostic: Diagnostic,
    ) -> Result<Self> {
        let c = &layout.text;
        ensure!(
            (1..=c.max_position_embeddings).contains(&context)
                && (32..=4096).contains(&rows)
                && c.num_attention_heads / c.num_key_value_heads <= 8
                && layout.head_width / layout.head_heads <= 128
                && !(diagnostic.round_gguf_activation && diagnostic.int8_projection),
            "unsupported Clef allocation"
        );
        let pool = context.next_multiple_of(PAGE);
        let h = c.hidden_size;
        let widths = qwen_attention::Widths::shared(c, false);
        let qh = c.num_attention_heads;
        let kvh = c.num_key_value_heads;
        let d = c.head_dim;
        let shape = qwen_gdn::Shape::from(c);
        let (recurrent_half, recurrent_float) = shape.workspace_elements(rows);
        let dense = layout
            .largest_trunk_matrix
            .max(rows * (3 * qh * d + 2 * kvh * d + 32));
        let half = dense + rows * 4 * h + recurrent_half + widths.elements(c, rows);
        let float = rows * (2 * c.linear_num_value_heads + h + layout.head_width)
            + recurrent_float
            + 512 * qh * (d + 2);
        let kv_bytes = if diagnostic.dense_kv {
            4 * c.kv_width()
        } else {
            c.q8_bytes_per_attention_visit()
        };
        let input_width = h
            .max(c.intermediate_size)
            .max(c.q_width())
            .max(c.linear_v_width());
        let rounded_words = if diagnostic.round_gguf_activation {
            rows * input_width
        } else {
            0
        };
        let int8_bytes = if diagnostic.int8_projection {
            GgufLinear::q8_tensor_scratch_bytes(rows, input_width)?
        } else {
            0
        };
        let fixed = layout.trunk_bytes
            + layout.head_bytes
            + (pool * kv_bytes
                + c.recurrent_bytes_per_visit()
                + 2 * (half + rounded_words)
                + 4 * float
                + int8_bytes
                + rows * c.q8_bytes_per_attention_visit()) as u64
            + (128 << 20);
        let needed = fixed + head::Head::request_bytes(&layout, context, 1, 2);
        let cap = limit.unwrap_or(u64::MAX).min(gpu.memory()?.0 as u64);
        ensure!(
            needed <= cap,
            "Clef VRAM budget shortfall: required {needed} bytes, usable {cap} bytes"
        );
        let mut stager = Stager::new(&gpu)?;
        let embedding = packed(&archive, &mut stager, "token_embd.weight")?;
        let lexical = packed(&archive, &mut stager, "output.weight")?;
        let norm = gpu.upload(
            &floats(&archive, "output_norm.weight")?
                .into_iter()
                .map(|x| f16::from_f32(x).to_bits())
                .collect::<Vec<_>>(),
        )?;
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for i in 0..c.num_hidden_layers {
            layers.push(layer(
                &gpu,
                &archive,
                &mut stager,
                c,
                i,
                diagnostic.int8_projection,
            )?);
        }
        drop(stager);
        let full = if diagnostic.dense_kv {
            VisitState::Contiguous(qwen_attention::ContiguousKv::new(&gpu, c, pool)?)
        } else {
            VisitState::Full(Q8::with_head_dim(&gpu, kvh, d, pool)?)
        };
        let recurrent = VisitState::Recurrent {
            state: qwen_gdn::State::new(&gpu, shape, 1)?,
            rewind: None,
        };
        let pages = Rc::new(PageTable::new(
            &gpu,
            &(0..(pool / PAGE) as u32).collect::<Vec<_>>(),
            pool,
        )?);
        let scratch = Scratch {
            x: gpu.zeros(rows * h)?,
            normalized: gpu.zeros(rows * h)?,
            hidden: gpu.zeros(rows * h)?,
            linear: ProjectionScratch {
                dense: gpu.zeros(dense)?,
                gguf_round: (rounded_words > 0)
                    .then(|| gpu.zeros(rounded_words))
                    .transpose()?,
                gguf_int8: (int8_bytes > 0)
                    .then(|| gpu.zeros(int8_bytes))
                    .transpose()?,
                partial: None,
                decode_mul1: false,
                batched_mul1: false,
                fixed_exl3: false,
                flash_prefill: true,
                bf16_head: None,
            },
            selected: gpu.zeros(1)?,
            selected_norm: gpu.zeros(1)?,
            logits: gpu.zeros(1)?,
            attention: qwen_attention::Buffers::new(&gpu, c, rows, widths)?,
            paged: AttentionScratch::with_head_dim(&gpu, qh, kvh, d, rows)?,
            recurrent: qwen_gdn::Scratch::new(&gpu, shape, rows)?,
            a: gpu.zeros(rows * c.linear_num_value_heads)?,
            b: gpu.zeros(rows * c.linear_num_value_heads)?,
            mhc: None,
        };
        let head = head::Head::load(&gpu, &archive, &layout, rows)?;
        gpu.synchronize()?;
        Ok(Self {
            gpu,
            layout,
            context,
            rows,
            head_budget: cap - fixed,
            embedding,
            lexical,
            norm,
            layers,
            full,
            recurrent,
            pages,
            scratch,
            head,
        })
    }

    fn validate_prompt(&self, prompt: &Prompt) -> Result<()> {
        let tokens = &prompt.tokens;
        let c = &self.layout.text;
        ensure!(
            (1..=self.context).contains(&tokens.len())
                && tokens.iter().all(|&i| (i as usize) < c.vocab_size)
                && !prompt.questions.is_empty()
                && !prompt.options.is_empty()
                && prompt
                    .questions
                    .iter()
                    .all(|(k, r)| *k < 3 && !r.is_empty() && r.end <= tokens.len())
                && prompt
                    .options
                    .iter()
                    .all(|(i, r)| *i < prompt.questions.len()
                        && !r.is_empty()
                        && r.end <= tokens.len()),
            "invalid Clef input spans"
        );
        let gpu = &self.gpu;
        let need = head::Head::request_bytes(
            &self.layout,
            tokens.len(),
            prompt.questions.len(),
            prompt.options.len(),
        );
        ensure!(
            need <= self.head_budget && need <= gpu.memory()?.0 as u64,
            "Clef decision workspace exceeds available GPU memory"
        );
        Ok(())
    }

    pub fn score(&mut self, prompt: &Prompt, cancelled: impl Fn() -> bool) -> Result<Vec<f32>> {
        self.validate_prompt(prompt)?;
        let (hidden, chunks) = self.backbone(&prompt.tokens, &cancelled, |_, _, _| Ok(()))?;
        let gpu = &self.gpu;
        let h = self.layout.text.hidden_size;
        let s = &mut self.scratch;
        let mut inputs = self.head.inputs(gpu, prompt)?;
        for (ids, _, work) in &chunks {
            ensure!(!cancelled(), "Clef request cancelled");
            let pos = work.pos;
            let rows = work.rows.len();
            gpu.stream.memcpy_dtod(
                &hidden.slice(pos * h..(pos + rows) * h),
                &mut s.x.slice_mut(..rows * h),
            )?;
            gpu.norm(
                &s.x,
                &self.norm,
                &mut s.normalized,
                rows,
                self.layout.text.rms_norm_eps,
                true,
            )?;
            self.head.collect(
                gpu,
                &mut inputs,
                prompt,
                ids,
                &s.normalized,
                pos,
                &self.lexical,
            )?;
            // A cancelled request must drain this chunk before a later prompt reuses the KV pages.
            gpu.synchronize()?;
        }
        drop(hidden);
        ensure!(!cancelled(), "Clef request cancelled");
        self.head.score(gpu, inputs, prompt, &cancelled)
    }

    /// Isolate decision-head error using already normalized reference activations.
    pub fn probe_head(&mut self, prompt: &Prompt, hidden: &[f32]) -> Result<Vec<f32>> {
        self.validate_prompt(prompt)?;
        let h = self.layout.text.hidden_size;
        ensure!(
            hidden.len() == prompt.tokens.len() * h && hidden.iter().all(|x| x.is_finite()),
            "invalid Clef reference activations"
        );
        let gpu = &self.gpu;
        let mut inputs = self.head.inputs(gpu, prompt)?;
        for (chunk, tokens) in prompt.tokens.chunks(self.rows).enumerate() {
            let pos = chunk * self.rows;
            let ids = gpu.upload(&tokens.iter().map(|&i| i as i32).collect::<Vec<_>>())?;
            let values = gpu.upload(&hidden[pos * h..(pos + tokens.len()) * h])?;
            self.head
                .collect(gpu, &mut inputs, prompt, &ids, &values, pos, &self.lexical)?;
            gpu.synchronize()?;
        }
        self.head.score(gpu, inputs, prompt, &|| false)
    }

    fn backbone(
        &mut self,
        tokens: &[u32],
        cancelled: &impl Fn() -> bool,
        mut observe: impl FnMut(&Gpu, usize, &Plane) -> Result<()>,
    ) -> Result<(Plane, Vec<Chunk>)> {
        let gpu = &self.gpu;
        let c = &self.layout.text;
        let h = c.hidden_size;
        let mut hidden = gpu.zeros(tokens.len() * h)?;
        let mut chunks = Vec::with_capacity(tokens.len().div_ceil(self.rows));
        let s = &mut self.scratch;
        for (chunk, span) in tokens.chunks(self.rows).enumerate() {
            ensure!(!cancelled(), "Clef request cancelled");
            let rows = span.len();
            let pos = chunk * self.rows;
            let ids = gpu.upload(&span.iter().map(|&i| i as i32).collect::<Vec<_>>())?;
            let positions = gpu.upload(&(pos..pos + rows).map(|i| i as i32).collect::<Vec<_>>())?;
            let work = Sequence {
                rows: 0..rows,
                pos,
                slot: 0,
                pages: self.pages.clone(),
                checkpoint: None,
            };
            self.embedding.gather_q8_exact(gpu, &ids, &mut s.x)?;
            gpu.stream.memcpy_dtod(
                &s.x.slice(..rows * h),
                &mut hidden.slice_mut(pos * h..(pos + rows) * h),
            )?;
            chunks.push((ids, positions, work));
        }
        // SystemOne only consumes one prompt. Finish each causal layer before
        // advancing so every attention layer can reuse a single KV plane.
        for (i, (layer, kind)) in self.layers.iter().zip(&c.layer_types).enumerate() {
            let state = match kind {
                LayerKind::FullAttention => &mut self.full,
                LayerKind::LinearAttention => &mut self.recurrent,
            };
            for (_, positions, work) in &chunks {
                ensure!(!cancelled(), "Clef request cancelled");
                let h_span = work.pos * h..(work.pos + work.rows.len()) * h;
                gpu.stream.memcpy_dtod(
                    &hidden.slice(h_span.clone()),
                    &mut s.x.slice_mut(..h_span.len()),
                )?;
                layer.forward(
                    gpu,
                    c,
                    s,
                    positions,
                    None,
                    std::slice::from_ref(work),
                    state,
                )?;
                gpu.stream
                    .memcpy_dtod(&s.x.slice(..h_span.len()), &mut hidden.slice_mut(h_span))?;
                gpu.synchronize()?;
            }
            observe(gpu, i, &hidden)?;
        }
        Ok((hidden, chunks))
    }

    /// Compare selected rows with another backbone without running the decision head.
    pub fn probe_backbone(&mut self, tokens: &[u32], positions: &[usize]) -> Result<Vec<Vec<f32>>> {
        let c = &self.layout.text;
        let h = c.hidden_size;
        let eps = c.rms_norm_eps;
        ensure!(
            (1..=self.rows.min(self.context)).contains(&tokens.len())
                && tokens.iter().all(|&id| (id as usize) < c.vocab_size)
                && (1..=8).contains(&positions.len())
                && positions.iter().all(|&pos| pos < tokens.len()),
            "invalid Clef probe rows"
        );
        let read = |gpu: &Gpu, values: &Plane| -> Result<Vec<f32>> {
            let mut rows = Vec::with_capacity(positions.len() * h);
            for &p in positions {
                rows.extend(
                    gpu.stream
                        .clone_dtoh(&values.slice(p * h..(p + 1) * h))?
                        .into_iter()
                        .map(|v| f16::from_bits(v).to_f32()),
                );
            }
            Ok(rows)
        };
        let mut probe = Vec::with_capacity(c.num_hidden_layers + 1);
        let (hidden, _) = self.backbone(tokens, &|| false, |gpu, _, hidden| {
            probe.push(read(gpu, hidden)?);
            Ok(())
        })?;
        let gpu = &self.gpu;
        gpu.norm(
            &hidden,
            &self.norm,
            &mut self.scratch.normalized,
            tokens.len(),
            eps,
            true,
        )?;
        probe.push(read(gpu, &self.scratch.normalized)?);
        Ok(probe)
    }
}
