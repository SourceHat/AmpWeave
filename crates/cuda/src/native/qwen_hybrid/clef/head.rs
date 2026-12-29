use super::{Archive, GgufLinear, Gpu, Layout, Prompt, Result, ensure, floats};
use crate::native::{Const, Ptr, status};
use cudarc::driver::{CudaSlice, DeviceRepr};
use std::{ops::Range, ptr};

type Float = CudaSlice<f32>;

unsafe extern "C" {
    fn ampweave_clef_norm(
        stream: Ptr,
        input: Const,
        w: Const,
        b: Const,
        out: Ptr,
        rows: i32,
        width: i32,
        fp16: i32,
        eps: f32,
    ) -> i32;
    fn ampweave_clef_elementwise(
        stream: Ptr,
        x: Ptr,
        other: Const,
        rows: i32,
        width: i32,
        op: i32,
    ) -> i32;
    fn ampweave_clef_pool(
        stream: Ptr,
        x: Const,
        out: Ptr,
        rows: i32,
        width: i32,
        inverse_count: f32,
    ) -> i32;
    fn ampweave_clef_attention(
        stream: Ptr,
        query: Const,
        key: Const,
        value: Const,
        out: Ptr,
        scratch: Ptr,
        words: usize,
        queries: i32,
        kv_rows: i32,
        heads: i32,
        dim: i32,
    ) -> i32;
}

struct Norm {
    w: Float,
    b: Float,
}

impl Norm {
    fn load(gpu: &Gpu, a: &Archive, name: &str) -> Result<Self> {
        Ok(Self {
            w: gpu.upload(&floats(a, &format!("{name}.weight"))?)?,
            b: gpu.upload(&floats(a, &format!("{name}.bias"))?)?,
        })
    }

    fn apply_into<T: DeviceRepr>(
        &self,
        gpu: &Gpu,
        x: &CudaSlice<T>,
        out: &mut Float,
        rows: usize,
        eps: f32,
    ) -> Result<()> {
        let w = self.w.len();
        ensure!(
            w > 0 && rows > 0 && rows <= x.len().min(out.len()) / w,
            "invalid decision norm spans"
        );
        status(
            unsafe {
                ampweave_clef_norm(
                    gpu.raw(),
                    gpu.read(x),
                    gpu.read(&self.w),
                    gpu.read(&self.b),
                    gpu.write(out),
                    rows.try_into()?,
                    w.try_into()?,
                    i32::from(size_of::<T>() == 2),
                    eps,
                )
            },
            "Clef decision LayerNorm",
        )
    }

    fn apply(&self, gpu: &Gpu, x: &Float, eps: f32) -> Result<Float> {
        let mut out = gpu.zeros(x.len())?;
        self.apply_into(gpu, x, &mut out, x.len() / self.w.len(), eps)?;
        Ok(out)
    }
}

struct Mat {
    w: Float,
    b: Option<Float>,
    input: usize,
    output: usize,
}

impl Mat {
    fn load(gpu: &Gpu, a: &Archive, name: &str, bias: bool) -> Result<Self> {
        let name_w = format!("{name}.weight");
        let dimensions = &a.tensors()[&name_w].dimensions;
        Ok(Self {
            w: gpu.upload(&floats(a, &name_w)?)?,
            b: bias
                .then(|| gpu.upload(&floats(a, &format!("{name}.bias"))?))
                .transpose()?,
            input: dimensions[0] as usize,
            output: dimensions.get(1).copied().unwrap_or(1) as usize,
        })
    }

    fn apply_into(&self, gpu: &Gpu, x: &Float, out: &mut Float, rows: usize) -> Result<()> {
        gpu.gemm_f32(x, &self.w, out, (rows, self.input, self.output), true)?;
        if let Some(b) = &self.b {
            ew(gpu, out, Some(b), rows, self.output, 0)?;
        }
        Ok(())
    }

    fn apply(&self, gpu: &Gpu, x: &Float) -> Result<Float> {
        let rows = x.len() / self.input;
        let mut out = gpu.zeros(rows * self.output)?;
        self.apply_into(gpu, x, &mut out, rows)?;
        Ok(out)
    }
}

fn ew(
    gpu: &Gpu,
    x: &mut Float,
    other: Option<&Float>,
    rows: usize,
    width: usize,
    op: i32,
) -> Result<()> {
    ensure!(
        rows * width <= x.len(),
        "invalid decision elementwise spans"
    );
    status(
        unsafe {
            ampweave_clef_elementwise(
                gpu.raw(),
                gpu.write(x),
                other.map_or(ptr::null(), |p| gpu.read(p)),
                rows.try_into()?,
                width.try_into()?,
                op,
            )
        },
        "Clef decision elementwise",
    )
}

fn add(gpu: &Gpu, x: &mut Float, y: &Float) -> Result<()> {
    ensure!(x.len() == y.len(), "inconsistent decision residual");
    let n = x.len();
    ew(gpu, x, Some(y), 1, n, 1)
}

fn attention_workspace(rows: usize, kv: usize, heads: usize, w: usize) -> usize {
    rows.min(16) * kv.div_ceil(512) * (w + heads * 2)
}

struct Attention {
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
}

impl Attention {
    fn load(gpu: &Gpu, a: &Archive, prefix: &str) -> Result<Self> {
        let mat = |name| Mat::load(gpu, a, &format!("{prefix}_{name}"), true);
        Ok(Self {
            q: mat("q")?,
            k: mat("k")?,
            v: mat("v")?,
            o: mat("o")?,
        })
    }

    fn apply(&self, gpu: &Gpu, x: &Float, memory: &Float, heads: usize) -> Result<Float> {
        let q = self.q.apply(gpu, x)?;
        let k = self.k.apply(gpu, memory)?;
        let v = self.v.apply(gpu, memory)?;
        let w = self.q.output;
        let nq = q.len() / w;
        let nk = k.len() / w;
        let mut out = gpu.zeros(q.len())?;
        let mut work = gpu.zeros::<f32>(attention_workspace(nq, nk, heads, w))?;
        status(
            unsafe {
                ampweave_clef_attention(
                    gpu.raw(),
                    gpu.read(&q),
                    gpu.read(&k),
                    gpu.read(&v),
                    gpu.write(&mut out),
                    gpu.write(&mut work),
                    work.len(),
                    nq.try_into()?,
                    nk.try_into()?,
                    heads.try_into()?,
                    (w / heads).try_into()?,
                )
            },
            "Clef FP32 attention",
        )?;
        self.o.apply(gpu, &out)
    }
}

struct Block {
    self_attention: Option<(Norm, Attention)>,
    memory_norm: Option<Norm>,
    cross_norm: Norm,
    cross: Attention,
    ff_norm: Norm,
    up: Mat,
    down: Mat,
}

impl Block {
    fn load(gpu: &Gpu, a: &Archive, i: usize, routing: bool) -> Result<Self> {
        let prefix = format!("dec.blk.{i}");
        let norm = |suffix| Norm::load(gpu, a, &format!("{prefix}.{suffix}"));
        let attn = |suffix| Attention::load(gpu, a, &format!("{prefix}.{suffix}"));
        let mat = |suffix| Mat::load(gpu, a, &format!("{prefix}.{suffix}"), true);
        Ok(Self {
            self_attention: if routing {
                None
            } else {
                Some((norm("attn_norm")?, attn("attn")?))
            },
            memory_norm: routing.then(|| norm("cross_attn_norm_kv")).transpose()?,
            cross_norm: norm("cross_attn_norm")?,
            cross: attn("cross_attn")?,
            ff_norm: norm("ffn_norm")?,
            up: mat("ffn_up")?,
            down: mat("ffn_down")?,
        })
    }

    fn forward(
        &self,
        gpu: &Gpu,
        x: &mut Float,
        memory: &Float,
        heads: usize,
        eps: f32,
    ) -> Result<()> {
        if let Some((norm, self_attn)) = &self.self_attention {
            let z = norm.apply(gpu, x, eps)?;
            add(gpu, x, &self_attn.apply(gpu, &z, &z, heads)?)?;
        }
        let z = self.cross_norm.apply(gpu, x, eps)?;
        let mem_norm = self
            .memory_norm
            .as_ref()
            .map(|n| n.apply(gpu, memory, eps))
            .transpose()?;
        add(
            gpu,
            x,
            &self
                .cross
                .apply(gpu, &z, mem_norm.as_ref().unwrap_or(memory), heads)?,
        )?;
        let mut f = self.up.apply(gpu, &self.ff_norm.apply(gpu, x, eps)?)?;
        let n = f.len();
        ew(gpu, &mut f, None, 1, n, 2)?;
        add(gpu, x, &self.down.apply(gpu, &f)?)
    }
}

pub(super) struct Inputs {
    memory: Float,
    questions: Float,
    options: Float,
    lexical: Float,
    global: Float,
}

pub(super) struct Head {
    hidden_norm: Norm,
    summary_norm: Norm,
    fields_norm: Norm,
    options_norm: Norm,
    project_memory: Mat,
    project_question: Mat,
    project_global: Mat,
    project_option_question: Mat,
    project_option_context: Mat,
    project_option_lexical: Mat,
    scorer: Mat,
    score_out: Mat,
    routing: Vec<Block>,
    joint: Vec<Block>,
    scales: [f32; 3],
    types: Vec<f32>,
    h: usize,
    w: usize,
    heads: usize,
    eps: f32,
    normalized: Float,
    memory_step: Float,
}

impl Head {
    pub fn load(gpu: &Gpu, a: &Archive, layout: &Layout, rows: usize) -> Result<Self> {
        let norm = |part| Norm::load(gpu, a, &format!("decision.{part}_norm"));
        let matrix = |part| Mat::load(gpu, a, &format!("decision.proj_{part}"), false);
        let h = layout.text.hidden_size;
        let w = layout.head_width;
        Ok(Self {
            hidden_norm: norm("hidden")?,
            summary_norm: norm("option_summary")?,
            fields_norm: norm("field")?,
            options_norm: norm("option")?,
            project_memory: matrix("memory")?,
            project_question: matrix("question")?,
            project_global: matrix("global")?,
            project_option_question: matrix("option_question")?,
            project_option_context: matrix("option_context")?,
            project_option_lexical: matrix("option_lexical")?,
            scorer: Mat::load(gpu, a, "decision.scorer", true)?,
            score_out: Mat::load(gpu, a, "decision.scorer_out", true)?,
            scales: floats(a, "decision.scales")?
                .try_into()
                .map_err(|_| anyhow::anyhow!("invalid Clef scales"))?,
            types: floats(a, "token_types.weight")?,
            routing: (0..layout.routing_layers)
                .map(|i| Block::load(gpu, a, i, true))
                .collect::<Result<_>>()?,
            joint: (0..layout.joint_layers)
                .map(|i| Block::load(gpu, a, layout.routing_layers + i, false))
                .collect::<Result<_>>()?,
            h,
            w,
            heads: layout.head_heads,
            eps: layout.head_norm_eps,
            normalized: gpu.zeros(rows * h)?,
            memory_step: gpu.zeros(rows * w)?,
        })
    }

    pub fn request_bytes(layout: &Layout, tokens: usize, questions: usize, options: usize) -> u64 {
        let w = layout.head_width;
        let h = layout.text.hidden_size;
        let f = layout.head_intermediate;
        let scratch = attention_workspace(
            questions.max(options),
            tokens.max(questions),
            layout.head_heads,
            w,
        );
        let memory = tokens * w;
        let peak = (4 * memory + scratch).max(memory + tokens * h / 2);
        (4 * (peak + (questions + 2 * options + 1) * h + (questions + options) * (14 * w + f)))
            as u64
    }

    pub fn inputs(&self, gpu: &Gpu, prompt: &Prompt) -> Result<Inputs> {
        Ok(Inputs {
            memory: gpu.zeros(prompt.tokens.len() * self.w)?,
            questions: gpu.zeros(prompt.questions.len() * self.h)?,
            options: gpu.zeros(prompt.options.len() * self.h)?,
            lexical: gpu.zeros(prompt.options.len() * self.h)?,
            global: gpu.zeros(self.h)?,
        })
    }

    #[expect(clippy::too_many_arguments)]
    pub fn collect<T: DeviceRepr>(
        &mut self,
        gpu: &Gpu,
        input: &mut Inputs,
        prompt: &Prompt,
        ids: &CudaSlice<i32>,
        hidden: &CudaSlice<T>,
        pos: usize,
        lexical: &GgufLinear,
    ) -> Result<()> {
        let rows = ids.len();
        let h = self.h;
        let end = pos + rows;
        self.hidden_norm
            .apply_into(gpu, hidden, &mut self.normalized, rows, self.eps)?;
        self.project_memory
            .apply_into(gpu, &self.normalized, &mut self.memory_step, rows)?;
        gpu.stream.memcpy_dtod(
            &self.memory_step.slice(..rows * self.w),
            &mut input.memory.slice_mut(pos * self.w..end * self.w),
        )?;
        for (i, (_, range)) in prompt.questions.iter().enumerate() {
            pool(
                gpu,
                &self.normalized,
                &mut input.questions,
                range,
                pos..end,
                h,
                i,
            )?;
        }
        for (i, (_, range)) in prompt.options.iter().enumerate() {
            pool(
                gpu,
                &self.normalized,
                &mut input.options,
                range,
                pos..end,
                h,
                i,
            )?;
        }
        if end == prompt.tokens.len() {
            let last = (rows - 1) * h;
            gpu.stream
                .memcpy_dtod(&self.normalized.slice(last..last + h), &mut input.global)?;
        }
        if prompt
            .options
            .iter()
            .any(|(_, r)| pos.max(r.start) < end.min(r.end))
        {
            lexical.gather_q8_exact(gpu, ids, &mut self.normalized)?;
            for (i, (_, range)) in prompt.options.iter().enumerate() {
                pool(
                    gpu,
                    &self.normalized,
                    &mut input.lexical,
                    range,
                    pos..end,
                    h,
                    i,
                )?;
            }
        }
        Ok(())
    }

    pub fn score(
        &self,
        gpu: &Gpu,
        inputs: Inputs,
        prompt: &Prompt,
        cancelled: &impl Fn() -> bool,
    ) -> Result<Vec<f32>> {
        let Inputs {
            memory,
            questions,
            options: opt_context,
            lexical,
            global,
        } = inputs;
        let (w, h) = (self.w, self.h);
        let mut options = self.project_option_context.apply(gpu, &opt_context)?;
        add(
            gpu,
            &mut options,
            &self.project_option_lexical.apply(gpu, &lexical)?,
        )?;
        let option_questions =
            gpu.download(&self.project_option_question.apply(gpu, &questions)?)?;
        let owners = prompt.options.iter().map(|(i, _)| *i).collect::<Vec<_>>();
        let dev = gpu.upload(
            &owners
                .iter()
                .flat_map(|&i| &option_questions[i * w..(i + 1) * w])
                .copied()
                .collect::<Vec<_>>(),
        )?;
        add(gpu, &mut options, &dev)?;
        for layer in &self.routing {
            ensure!(!cancelled(), "Clef request cancelled");
            layer.forward(gpu, &mut options, &memory, self.heads, self.eps)?;
        }
        let mut fields = self.project_question.apply(gpu, &questions)?;
        let a = gpu.download(&options)?;
        let b = gpu.download(&fields)?;
        let mut summary = vec![0.0; b.len()];
        for (i, f) in b.chunks_exact(w).enumerate() {
            let group: Vec<_> = owners
                .iter()
                .enumerate()
                .filter(|&(_, &owner)| i == owner)
                .map(|(o, _)| &a[o * w..(o + 1) * w])
                .collect();
            ensure!(!group.is_empty(), "Clef question has no options");
            let mut weights = group
                .iter()
                .map(|opt| dot(opt, f) / (w as f32).sqrt())
                .collect::<Vec<_>>();
            let max = weights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            weights.iter_mut().for_each(|x| *x = (*x - max).exp());
            let sum: f32 = weights.iter().sum();
            for (weight, opt) in weights.into_iter().zip(group) {
                for (s, &x) in summary[i * w..(i + 1) * w].iter_mut().zip(opt) {
                    *s = x.mul_add(weight / sum, *s);
                }
            }
        }
        add(
            gpu,
            &mut fields,
            &self
                .summary_norm
                .apply(gpu, &gpu.upload(&summary)?, self.eps)?,
        )?;
        let projected_global = gpu.download(&self.project_global.apply(gpu, &global)?)?;
        let offsets = prompt
            .questions
            .iter()
            .flat_map(|(k, _)| {
                self.types[k * w..(k + 1) * w]
                    .iter()
                    .zip(&projected_global)
                    .map(|(x, y)| x + y)
            })
            .collect::<Vec<_>>();
        add(gpu, &mut fields, &gpu.upload(&offsets)?)?;
        for layer in &self.joint {
            ensure!(!cancelled(), "Clef request cancelled");
            layer.forward(gpu, &mut fields, &memory, self.heads, self.eps)?;
        }
        drop(memory);
        let fields = gpu.download(&self.fields_norm.apply(gpu, &fields, self.eps)?)?;
        let options = gpu.download(&self.options_norm.apply(gpu, &options, self.eps)?)?;
        let questions = gpu.download(&questions)?;
        let lexical = gpu.download(&lexical)?;
        let global = gpu.download(&global)?;
        let mut features = Vec::with_capacity(4 * options.len());
        let mut bases = Vec::with_capacity(owners.len());
        for (i, &owner) in owners.iter().enumerate() {
            let field = &fields[owner * w..(owner + 1) * w];
            let option = &options[i * w..(i + 1) * w];
            let anchor = questions[owner * h..(owner + 1) * h]
                .iter()
                .zip(&global)
                .map(|(a, b)| a + b)
                .collect::<Vec<_>>();
            let prior = cosine(&anchor, &lexical[i * h..(i + 1) * h]);
            let joint = cosine(field, option);
            bases.push(self.scales[0] * prior + (self.scales[2] * self.scales[1]) * joint);
            features.extend_from_slice(field);
            features.extend_from_slice(option);
            features.extend(field.iter().zip(option).map(|(a, b)| a * b));
            features.extend(field.iter().zip(option).map(|(a, b)| (a - b).abs()));
        }
        let mut residual = self.scorer.apply(gpu, &gpu.upload(&features)?)?;
        let n = residual.len();
        ew(gpu, &mut residual, None, 1, n, 2)?;
        let residual = gpu.download(&self.score_out.apply(gpu, &residual)?)?;
        Ok(bases
            .into_iter()
            .zip(residual)
            .map(|(a, b)| a + self.scales[2] * b)
            .collect())
    }
}

fn pool(
    gpu: &Gpu,
    from: &Float,
    into: &mut Float,
    range: &Range<usize>,
    chunk: Range<usize>,
    width: usize,
    i: usize,
) -> Result<()> {
    let start = range.start.max(chunk.start);
    let end = range.end.min(chunk.end);
    if start >= end {
        return Ok(());
    }
    status(
        unsafe {
            ampweave_clef_pool(
                gpu.raw(),
                gpu.read(from)
                    .wrapping_byte_add((start - chunk.start) * width * 4),
                gpu.write(into).wrapping_byte_add(i * width * 4),
                (end - start).try_into()?,
                width.try_into()?,
                1.0 / range.len() as f32,
            )
        },
        "Clef decision span mean",
    )
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0.0, |acc, (x, y)| x.mul_add(*y, acc))
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    dot(a, b) / (dot(a, a).sqrt().max(1e-12) * dot(b, b).sqrt().max(1e-12))
}
