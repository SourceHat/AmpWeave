//! MiMo-ViT on the original dense image weights.
use super::vision_attention as attention;
use crate::native::{
    Const, Gpu, Ptr,
    glm5::linear::{floats, half_words, normalize},
    status,
};
use ampweave_core::{
    ampweave::vision::{ImageInput, ImageRejection},
    mimo::{
        Checkpoint,
        vision::{Config, Grid, Layout},
    },
    model::WeightArchive,
};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;

type Half = CudaSlice<u16>;
type Float = CudaSlice<f32>;
const CHUNK: usize = 512;

unsafe extern "C" {
    fn ampweave_mimo_vision_qkv(
        s: Ptr,
        x: Const,
        b: Const,
        pos: Const,
        angles: Const,
        q: Ptr,
        k: Ptr,
        v: Ptr,
        rows: i32,
        query: i32,
        kv: i32,
    ) -> i32;
    fn ampweave_mimo_vision_gather(
        s: Ptr,
        x: Const,
        out: Ptr,
        order: Const,
        rows: i32,
        width: i32,
    ) -> i32;
    fn ampweave_mimo_vision_glu(
        s: Ptr,
        g: Const,
        u: Const,
        gb: Const,
        ub: Const,
        out: Ptr,
        rows: i32,
        width: i32,
        scale: f32,
    ) -> i32;
    fn ampweave_mimo_vision_residual(
        s: Ptr,
        input: Const,
        bias: Const,
        out: Ptr,
        rows: i32,
        width: i32,
        scale: f32,
    ) -> i32;
    fn ampweave_vl_norm(
        s: Ptr,
        x: Const,
        w: Const,
        b: Const,
        out: Ptr,
        rows: i32,
        width: i32,
        eps: f32,
    ) -> i32;
    fn ampweave_glm5_vision_gelu(s: Ptr, input: Ptr, rows: i32, width: i32) -> i32;
    fn ampweave_glm5_vision_expand(
        s: Ptr,
        input: Const,
        out: Ptr,
        rows: i32,
        width: i32,
        streams: i32,
    ) -> i32;
}

fn weights(gpu: &Gpu, w: &WeightArchive, name: &str, shape: &[usize]) -> Result<Half> {
    gpu.upload(&half_words(w, name, shape)?)
}

struct Linear {
    weight: Half,
    bias: Half,
    input: usize,
    output: usize,
}

impl Linear {
    fn load(gpu: &Gpu, w: &WeightArchive, key: &str, input: usize, output: usize) -> Result<Self> {
        Ok(Self {
            weight: weights(gpu, w, &format!("{key}.weight"), &[output, input])?,
            bias: weights(gpu, w, &format!("{key}.bias"), &[output])?,
            input,
            output,
        })
    }

    fn run(&self, gpu: &Gpu, x: &Half, out: &mut Float, n: usize) -> Result<()> {
        gpu.gemm(
            x,
            &self.weight,
            out,
            (n, self.input, self.output),
            true,
            true,
        )
    }

    fn add(&self, gpu: &Gpu, x: &Float, residual: Ptr, n: usize, scale: f32) -> Result<()> {
        status(
            unsafe {
                ampweave_mimo_vision_residual(
                    gpu.raw(),
                    gpu.read(x),
                    gpu.read(&self.bias),
                    residual,
                    n.try_into()?,
                    self.output.try_into()?,
                    scale,
                )
            },
            "MiMo vision residual",
        )
    }
}

struct Block {
    pre: Float,
    post: Float,
    qkv: Linear,
    out: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
    sinks: Option<Half>,
    axis: i8,
    ffn_scale: f32,
}

impl Block {
    fn load(gpu: &Gpu, w: &WeightArchive, c: &Config, i: usize) -> Result<Self> {
        let base = format!("visual.blocks.{i}");
        let (h, m, q, kv) = (
            c.hidden_size,
            c.intermediate_size,
            c.query_width(),
            c.kv_width(),
        );
        let norm = |name| gpu.upload(&floats(w, &format!("{base}.{name}.weight"), &[h])?);
        let linear = |name, a, b| Linear::load(gpu, w, &format!("{base}.{name}"), a, b);
        let axis = c.vit_window_attn_types[i];
        Ok(Self {
            pre: norm("norm1")?,
            post: norm("norm2")?,
            qkv: linear("attn.qkv", h, q + 2 * kv)?,
            out: linear("attn.proj", q, h)?,
            gate: linear("mlp.gate_proj", h, m)?,
            up: linear("mlp.up_proj", h, m)?,
            down: linear("mlp.down_proj", m, h)?,
            sinks: (axis >= 0 && c.use_sink)
                .then(|| weights(gpu, w, &format!("{base}.attn.sinks"), &[c.num_heads]))
                .transpose()?,
            axis,
            ffn_scale: if i + 1 == c.depth { 16. } else { 1. },
        })
    }

    fn run(
        &self,
        gpu: &Gpu,
        c: &Config,
        s: &mut Scratch,
        order: &CudaSlice<i32>,
        angles: &Float,
        rows: usize,
    ) -> Result<()> {
        let (h, q, kv) = (c.hidden_size, c.query_width(), c.kv_width());
        for at in (0..rows).step_by(CHUNK) {
            let n = CHUNK.min(rows - at);
            s.normalize(gpu, c, &self.pre, at, n)?;
            self.qkv.run(gpu, &s.input, &mut s.a, n)?;
            status(
                unsafe {
                    ampweave_mimo_vision_qkv(
                        gpu.raw(),
                        gpu.read(&s.a),
                        gpu.read(&self.qkv.bias),
                        gpu.read(order).wrapping_byte_add(8 * at),
                        gpu.read(angles),
                        gpu.write(&mut s.q).wrapping_byte_add(2 * at * q),
                        gpu.write(&mut s.k).wrapping_byte_add(2 * at * kv),
                        gpu.write(&mut s.v).wrapping_byte_add(2 * at * kv),
                        n.try_into()?,
                        q.try_into()?,
                        kv.try_into()?,
                    )
                },
                "MiMo vision projection and rotary positions",
            )?;
        }
        attention::forward(
            gpu,
            attention::Geometry {
                rows,
                q_heads: c.num_heads,
                kv_heads: c.num_key_value_heads,
                window: if self.axis < 0 {
                    0
                } else {
                    c.visual_token_window_size
                },
            },
            attention::Inputs {
                q: &s.q,
                k: &s.k,
                v: &s.v,
                sink: self.sinks.as_ref(),
            },
            &mut s.attention,
        )?;
        for at in (0..rows).step_by(CHUNK) {
            let n = CHUNK.min(rows - at);
            gpu.stream
                .memcpy_dtod(&s.attention.slice(at * q..(at + n) * q), &mut s.input)?;
            self.out.run(gpu, &s.input, &mut s.a, n)?;
            self.out.add(
                gpu,
                &s.a,
                gpu.write(&mut s.x).wrapping_byte_add(4 * at * h),
                n,
                1.,
            )?;
            s.normalize(gpu, c, &self.post, at, n)?;
            self.gate.run(gpu, &s.input, &mut s.a, n)?;
            self.up.run(gpu, &s.input, &mut s.b, n)?;
            status(
                unsafe {
                    ampweave_mimo_vision_glu(
                        gpu.raw(),
                        gpu.read(&s.a),
                        gpu.read(&s.b),
                        gpu.read(&self.gate.bias),
                        gpu.read(&self.up.bias),
                        gpu.write(&mut s.act),
                        n.try_into()?,
                        c.intermediate_size.try_into()?,
                        self.ffn_scale,
                    )
                },
                "MiMo vision SwiGLU",
            )?;
            self.down.run(gpu, &s.act, &mut s.a, n)?;
            self.down.add(
                gpu,
                &s.a,
                gpu.write(&mut s.x).wrapping_byte_add(4 * at * h),
                n,
                self.ffn_scale,
            )?;
        }
        Ok(())
    }
}

struct Scratch {
    x: Float,
    other: Float,
    residual: Float,
    a: Float,
    b: Float,
    input: Half,
    act: Half,
    q: Half,
    k: Half,
    v: Half,
    attention: Half,
}

impl Scratch {
    fn normalize(
        &mut self,
        gpu: &Gpu,
        c: &Config,
        gain: &Float,
        at: usize,
        n: usize,
    ) -> Result<()> {
        let h = c.hidden_size;
        gpu.stream
            .memcpy_dtod(&self.x.slice(at * h..(at + n) * h), &mut self.residual)?;
        normalize(
            gpu,
            &self.residual,
            gain,
            None,
            &mut self.input,
            n,
            c.rms_norm_eps,
        )
    }

    fn reorder(&mut self, gpu: &Gpu, order: &CudaSlice<i32>, h: usize) -> Result<()> {
        status(
            unsafe {
                ampweave_mimo_vision_gather(
                    gpu.raw(),
                    gpu.read(&self.x),
                    gpu.write(&mut self.other),
                    gpu.read(order),
                    order.len().try_into()?,
                    h.try_into()?,
                )
            },
            "MiMo vision window order",
        )?;
        std::mem::swap(&mut self.x, &mut self.other);
        Ok(())
    }
}

pub struct Encoder {
    cfg: Config,
    patch: Half,
    blocks: Vec<Block>,
    merge_gain: Half,
    merge_zero: Half,
    merge_up: Half,
    merge_down: Half,
    max_tokens: usize,
}

impl Encoder {
    pub fn load(gpu: &Gpu, pack: &Checkpoint, layout: &Layout) -> Result<Self> {
        Self::load_weights(gpu, &pack.weights, layout)
    }

    pub fn load_weights(gpu: &Gpu, w: &WeightArchive, layout: &Layout) -> Result<Self> {
        let c = &layout.config;
        let (h, m) = (c.hidden_size, c.merged_width());
        Ok(Self {
            cfg: c.clone(),
            patch: weights(
                gpu,
                w,
                "visual.patch_embed.proj.weight",
                &[
                    h,
                    c.in_chans,
                    c.temporal_patch_size,
                    c.patch_size,
                    c.patch_size,
                ],
            )?,
            blocks: (0..c.depth)
                .map(|i| Block::load(gpu, w, c, i))
                .collect::<Result<_>>()?,
            merge_gain: weights(gpu, w, "visual.merger.ln_q.weight", &[h])?,
            merge_zero: gpu.zeros(h)?,
            merge_up: weights(gpu, w, "visual.merger.mlp.0.weight", &[m, m])?,
            merge_down: weights(
                gpu,
                w,
                "visual.merger.mlp.2.weight",
                &[c.out_hidden_size, m],
            )?,
            max_tokens: layout.processor.max_tokens(),
        })
    }

    pub fn encode(&self, gpu: &Gpu, image: &ImageInput, budget: usize) -> Result<Half> {
        let c = &self.cfg;
        let grid = Grid::new(image.patch_rows, image.patch_cols, c.spatial_merge_size)?;
        let rows = grid.row_positions.len();
        let unit = c.spatial_merge_size.pow(2);
        ensure!(
            image.tokens > 0
                && image.tokens <= self.max_tokens
                && image.tokens * unit == rows
                && image.patches.len() == rows * c.patch_values(),
            "invalid MiMo vision patch span"
        );
        let (h, q, kv, m, text) = (
            c.hidden_size,
            c.query_width(),
            c.kv_width(),
            c.merged_width(),
            c.out_hidden_size,
        );
        let chunk = CHUNK.min(rows);
        let a = chunk * (q + 2 * kv).max(c.intermediate_size).max(h);
        let b = chunk * c.intermediate_size;
        let input = (chunk * h.max(q)).max((chunk / unit) * m.max(text));
        let act = b.max((chunk / unit) * m);
        let positions = image.patch_rows.max(image.patch_cols);
        let result = image.tokens * text;
        let temporary = 4 * (2 * rows * h + chunk * h + a + b + positions * 32 + 6 * rows)
            + 2 * (input + act + 2 * rows * (q + kv) + result + image.patches.len());
        if temporary > budget.min(gpu.free_for_image()?) {
            return Err(ImageRejection::DeviceMemory.into());
        }
        let mut s = Scratch {
            x: gpu.zeros(rows * h)?,
            other: gpu.zeros(rows * h)?,
            residual: gpu.zeros(chunk * h)?,
            a: gpu.zeros(a)?,
            b: gpu.zeros(b)?,
            input: gpu.zeros(input)?,
            act: gpu.zeros(act)?,
            q: gpu.zeros(rows * q)?,
            k: gpu.zeros(rows * kv)?,
            v: gpu.zeros(rows * kv)?,
            attention: gpu.zeros(rows * q)?,
        };
        let pixels = gpu.upload(&image.patches)?;
        gpu.gemm(
            &pixels,
            &self.patch,
            &mut s.x,
            (rows, c.patch_values(), h),
            true,
            true,
        )?;
        drop(pixels);
        let row = gpu.upload(grid.row_positions.as_flattened())?;
        let col_pos = grid
            .to_columns
            .iter()
            .map(|&i| grid.row_positions[i as usize])
            .collect::<Vec<_>>();
        let col = gpu.upload(col_pos.as_flattened())?;
        let to_cols = gpu.upload(&grid.to_columns)?;
        let to_rows = gpu.upload(&grid.to_rows)?;
        let angles = gpu.upload(
            &(0..positions)
                .flat_map(|position| {
                    (0..16).flat_map(move |d| {
                        let (sin, cos) =
                            (position as f32 * 10_000f32.powf(-(d as f32) / 16.)).sin_cos();
                        [cos, sin]
                    })
                })
                .collect::<Vec<_>>(),
        )?;
        let mut columns = false;
        for block in &self.blocks {
            let next = block.axis == 1;
            if next != columns {
                s.reorder(gpu, if next { &to_cols } else { &to_rows }, h)?;
                columns = next;
            }
            block.run(
                gpu,
                c,
                &mut s,
                if columns { &col } else { &row },
                &angles,
                rows,
            )?;
        }
        if columns {
            s.reorder(gpu, &to_rows, h)?;
        }
        let mut output = gpu.zeros(result)?;
        for at in (0..image.tokens).step_by(CHUNK / unit) {
            let n = (CHUNK / unit).min(image.tokens - at);
            status(
                unsafe {
                    ampweave_vl_norm(
                        gpu.raw(),
                        gpu.read(&s.x).wrapping_byte_add(4 * at * m),
                        gpu.read(&self.merge_gain),
                        gpu.read(&self.merge_zero),
                        gpu.write(&mut s.input),
                        (n * unit).try_into()?,
                        h.try_into()?,
                        1e-6,
                    )
                },
                "MiMo vision merger normalization",
            )?;
            gpu.gemm(&s.input, &self.merge_up, &mut s.act, (n, m, m), true, true)?;
            status(
                unsafe {
                    ampweave_glm5_vision_gelu(
                        gpu.raw(),
                        gpu.write(&mut s.act),
                        n.try_into()?,
                        m.try_into()?,
                    )
                },
                "MiMo vision merger GELU",
            )?;
            gpu.gemm(
                &s.act,
                &self.merge_down,
                &mut s.input,
                (n, m, text),
                true,
                true,
            )?;
            gpu.stream.memcpy_dtod(
                &s.input.slice(..n * text),
                &mut output.slice_mut(at * text..(at + n) * text),
            )?;
        }
        gpu.synchronize()?;
        Ok(output)
    }
}

pub(super) fn expand(gpu: &Gpu, input: Const, out: Ptr, rows: usize, width: usize) -> Result<()> {
    status(
        unsafe {
            ampweave_glm5_vision_expand(
                gpu.raw(),
                input,
                out,
                rows.try_into()?,
                width.try_into()?,
                1,
            )
        },
        "MiMo image embedding",
    )
}
