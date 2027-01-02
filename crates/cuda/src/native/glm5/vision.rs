//! Native GLM5 image encoder. Text KV and recurrent state remain on its own path.
use super::{
    super::{Const, Gpu, Ptr, status},
    linear::{Matrix, Projections, floats, half_words, normalize},
};
use ampweave_core::{
    ampweave::vision::{ImageInput, ImageRejection},
    glm5::{
        Checkpoint,
        vision::{Config, Layout, VISUAL},
    },
    model::WeightArchive,
};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;
use std::ptr::null;

type Half = CudaSlice<u16>;
type Float = CudaSlice<f32>;

const CHUNK: usize = 512;

unsafe extern "C" {
    fn ampweave_vision_attention_64(
        stream: Ptr,
        q: Const,
        k: Const,
        v: Const,
        out: Ptr,
        rows: i32,
        heads: i32,
        scale: f32,
    ) -> i32;
    fn ampweave_glm5_vision_epilogue(
        stream: Ptr,
        x: Const,
        bias: Const,
        out: Ptr,
        rows: i32,
        width: i32,
        mode: i32,
    ) -> i32;
    fn ampweave_glm5_vision_rotate(
        stream: Ptr,
        x: Ptr,
        norm: Const,
        rotation: Const,
        rows: i32,
        heads: i32,
        grid_width: i32,
        eps: f32,
    ) -> i32;
    fn ampweave_glm5_vision_group(stream: Ptr, x: Const, out: Ptr, rows: i32, width: i32) -> i32;
    fn ampweave_glm5_vision_expand(
        stream: Ptr,
        image: Const,
        residual: Ptr,
        rows: i32,
        width: i32,
        streams: i32,
    ) -> i32;
    fn ampweave_glm5_vision_gelu(stream: Ptr, x: Ptr, rows: i32, width: i32) -> i32;
    fn ampweave_glm5_vision_merger_glu(
        stream: Ptr,
        gate: Ptr,
        up: Const,
        rows: i32,
        width: i32,
        cap: f32,
    ) -> i32;
    fn ampweave_glm5_swiglu(
        stream: Ptr,
        gate: Ptr,
        up: Const,
        rows: i32,
        width: i32,
        cap: f32,
    ) -> i32;
    fn ampweave_vl_norm(
        stream: Ptr,
        x: Const,
        scale: Const,
        bias: Const,
        out: Ptr,
        rows: i32,
        width: i32,
        eps: f32,
    ) -> i32;
}

pub(super) fn expand(
    gpu: &Gpu,
    input: Const,
    output: Ptr,
    rows: usize,
    width: usize,
    streams: usize,
) -> Result<()> {
    status(
        unsafe {
            ampweave_glm5_vision_expand(
                gpu.raw(),
                input,
                output,
                rows.try_into()?,
                width.try_into()?,
                streams.try_into()?,
            )
        },
        "GLM5 image embeddings in target residual",
    )
}

#[derive(Clone, Copy)]
enum Finish {
    Add = 0,
    Half = 1,
    Round = 2,
}

fn finish(
    gpu: &Gpu,
    input: Const,
    bias: Option<&Half>,
    output: Ptr,
    rows: usize,
    width: usize,
    mode: Finish,
) -> Result<()> {
    status(
        unsafe {
            ampweave_glm5_vision_epilogue(
                gpu.raw(),
                input,
                bias.map_or(null(), |b| gpu.read(b)),
                output,
                rows.try_into()?,
                width.try_into()?,
                mode as i32,
            )
        },
        "GLM5 vision projection epilogue",
    )
}

struct Projection {
    matrix: Matrix,
    bias: Option<Half>,
    width: usize,
}

impl Projection {
    fn load(
        gpu: &Gpu,
        w: &WeightArchive,
        name: &str,
        input: usize,
        output: usize,
        bias: bool,
    ) -> Result<Self> {
        Ok(Self {
            matrix: if w.tensors.contains_key(&format!("{name}.trellis")) {
                Matrix::packed_tensor(gpu, w, name, input, output)?
            } else {
                Matrix::dense_tensor(gpu, w, &format!("{name}.weight"), input, output)?
            },
            bias: bias
                .then(|| gpu.upload(&half_words(w, &format!("{name}.bias"), &[output])?))
                .transpose()?,
            width: output,
        })
    }

    fn output(&self, gpu: &Gpu, x: &Half, s: &mut Project, rows: usize) -> Result<()> {
        self.matrix.float(gpu, &mut s.weights, x, &mut s.tmp, rows)
    }

    fn finish(&self, gpu: &Gpu, s: &Project, out: Ptr, rows: usize, mode: Finish) -> Result<()> {
        finish(
            gpu,
            gpu.read(&s.tmp),
            self.bias.as_ref(),
            out,
            rows,
            self.width,
            mode,
        )
    }
}

struct Ffn {
    gate: Projection,
    up: Projection,
    down: Projection,
}

impl Ffn {
    fn load(
        gpu: &Gpu,
        w: &WeightArchive,
        name: &str,
        width: usize,
        inner: usize,
        bias: bool,
    ) -> Result<Self> {
        let pair = |part| Projection::load(gpu, w, &format!("{name}.{part}"), width, inner, bias);
        Ok(Self {
            gate: pair("gate_proj")?,
            up: pair("up_proj")?,
            down: Projection::load(gpu, w, &format!("{name}.down_proj"), inner, width, bias)?,
        })
    }

    fn matrices(&self) -> [&Matrix; 3] {
        [&self.gate.matrix, &self.up.matrix, &self.down.matrix]
    }

    fn forward(
        &self,
        gpu: &Gpu,
        s: &mut Scratch,
        rows: usize,
        cap: f32,
        merger: bool,
    ) -> Result<()> {
        self.gate.output(gpu, &s.chunk, &mut s.project, rows)?;
        self.gate
            .finish(gpu, &s.project, gpu.write(&mut s.gate), rows, Finish::Half)?;
        self.up.output(gpu, &s.chunk, &mut s.project, rows)?;
        self.up
            .finish(gpu, &s.project, gpu.write(&mut s.up), rows, Finish::Half)?;
        let glu = if merger {
            ampweave_glm5_vision_merger_glu
        } else {
            ampweave_glm5_swiglu
        };
        status(
            unsafe {
                glu(
                    gpu.raw(),
                    gpu.write(&mut s.gate),
                    gpu.read(&s.up),
                    rows.try_into()?,
                    self.up.width.try_into()?,
                    cap,
                )
            },
            "GLM5 vision SwiGLU",
        )?;
        self.down.output(gpu, &s.gate, &mut s.project, rows)
    }
}

struct Block {
    norms: [Float; 2],
    head_norms: [Float; 2],
    qkv: [Projection; 3],
    out: Projection,
    ffn: Ffn,
}

impl Block {
    fn load(gpu: &Gpu, w: &WeightArchive, cfg: &Config, i: usize, fused: bool) -> Result<Self> {
        let name = format!("{VISUAL}.blocks.{i}");
        let h = cfg.hidden_size;
        let norm =
            |part, width| gpu.upload(&floats(w, &format!("{name}.{part}.weight"), &[width])?);
        let proj = |part| Projection::load(gpu, w, &format!("{name}.attn.{part}"), h, h, true);
        let qkv = if fused {
            let weight = half_words(w, &format!("{name}.attn.qkv.weight"), &[3 * h, h])?;
            let bias = half_words(w, &format!("{name}.attn.qkv.bias"), &[3 * h])?;
            let split = |i: usize| -> Result<_> {
                Ok(Projection {
                    matrix: Matrix::dense_values(gpu, &weight[i * h * h..(i + 1) * h * h], h, h)?,
                    bias: Some(gpu.upload(&bias[i * h..(i + 1) * h])?),
                    width: h,
                })
            };
            [split(0)?, split(1)?, split(2)?]
        } else {
            [proj("q_proj")?, proj("k_proj")?, proj("v_proj")?]
        };
        Ok(Self {
            norms: [norm("norm1", h)?, norm("norm2", h)?],
            head_norms: [norm("attn.q_norm", 64)?, norm("attn.k_norm", 64)?],
            qkv,
            out: proj("proj")?,
            ffn: Ffn::load(
                gpu,
                w,
                &format!("{name}.mlp"),
                h,
                cfg.intermediate_size,
                true,
            )?,
        })
    }

    fn forward(
        &self,
        gpu: &Gpu,
        cfg: &Config,
        s: &mut Scratch,
        grid: [usize; 2],
        angles: &Float,
    ) -> Result<()> {
        let rows = grid[0] * grid[1];
        let h = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        normalize(gpu, &s.x, &self.norms[0], None, &mut s.norm, rows, eps)?;
        for (proj, output) in self.qkv.iter().zip(&mut s.qkv) {
            proj.output(gpu, &s.norm, &mut s.project, rows)?;
            proj.finish(gpu, &s.project, gpu.write(output), rows, Finish::Half)?;
        }
        for (n, qk) in self.head_norms.iter().zip(&mut s.qkv[..2]) {
            status(
                unsafe {
                    ampweave_glm5_vision_rotate(
                        gpu.raw(),
                        gpu.write(qk),
                        gpu.read(n),
                        gpu.read(angles),
                        rows.try_into()?,
                        cfg.num_heads.try_into()?,
                        grid[1].try_into()?,
                        eps,
                    )
                },
                "GLM5 vision Q/K normalization and rotary positions",
            )?;
        }
        status(
            unsafe {
                ampweave_vision_attention_64(
                    gpu.raw(),
                    gpu.read(&s.qkv[0]),
                    gpu.read(&s.qkv[1]),
                    gpu.read(&s.qkv[2]),
                    gpu.write(&mut s.attn),
                    rows.try_into()?,
                    cfg.num_heads.try_into()?,
                    0.125,
                )
            },
            "GLM5 vision attention",
        )?;
        self.out.output(gpu, &s.attn, &mut s.project, rows)?;
        self.out
            .finish(gpu, &s.project, gpu.write(&mut s.x), rows, Finish::Add)?;
        normalize(gpu, &s.x, &self.norms[1], None, &mut s.norm, rows, eps)?;
        for start in (0..rows).step_by(CHUNK) {
            let n = CHUNK.min(rows - start);
            let elements = start * h..(start + n) * h;
            gpu.stream
                .memcpy_dtod(&s.norm.slice(elements.clone()), &mut s.chunk)?;
            self.ffn.forward(gpu, s, n, cfg.swiglu_limit, false)?;
            self.ffn.down.finish(
                gpu,
                &s.project,
                gpu.write(&mut s.x.slice_mut(elements)),
                n,
                Finish::Add,
            )?;
        }
        Ok(())
    }
}

struct Project {
    weights: Projections,
    tmp: Float,
}

struct Scratch {
    x: Float,
    norm: Half,
    qkv: [Half; 3],
    attn: Half,
    project: Project,
    chunk: Half,
    gate: Half,
    up: Half,
}

pub struct Encoder {
    cfg: Config,
    patch: Half,
    patch_bias: Half,
    blocks: Vec<Block>,
    post: Float,
    downsample: Half,
    downsample_bias: Half,
    merger_proj: Projection,
    merger_scale: Half,
    merger_bias: Half,
    merger: Ffn,
    max_tokens: usize,
}

impl Encoder {
    pub fn load(gpu: &Gpu, pack: &Checkpoint, layout: &Layout) -> Result<Self> {
        let cfg = layout.config.clone();
        let (h, text) = (cfg.hidden_size, cfg.out_hidden_size);
        let w = &pack.weights;
        let half = |suffix, dims: &[usize]| {
            gpu.upload(&half_words(w, &format!("{VISUAL}.{suffix}"), dims)?)
        };
        Ok(Self {
            patch: half(
                "patch_embed.proj.weight",
                &[
                    h,
                    cfg.in_channels,
                    cfg.temporal_patch_size,
                    cfg.patch_size,
                    cfg.patch_size,
                ],
            )?,
            patch_bias: half("patch_embed.proj.bias", &[h])?,
            blocks: (0..cfg.depth)
                .map(|i| Block::load(gpu, w, &cfg, i, layout.fused_qkv[i]))
                .collect::<Result<_>>()?,
            post: gpu.upload(&floats(
                w,
                &format!("{VISUAL}.post_layernorm.weight"),
                &[h],
            )?)?,
            downsample: half("downsample.weight", &[text, h, 2, 2])?,
            downsample_bias: half("downsample.bias", &[text])?,
            merger_proj: Projection::load(
                gpu,
                w,
                &format!("{VISUAL}.merger.proj"),
                text,
                text,
                false,
            )?,
            merger_scale: half("merger.post_projection_norm.weight", &[text])?,
            merger_bias: half("merger.post_projection_norm.bias", &[text])?,
            merger: Ffn::load(
                gpu,
                w,
                &format!("{VISUAL}.merger"),
                text,
                cfg.projection_intermediate_size,
                false,
            )?,
            max_tokens: layout.processor.max_tokens(),
            cfg,
        })
    }

    pub fn encode(&self, gpu: &Gpu, image: &ImageInput, memory: usize) -> Result<Half> {
        let cfg = &self.cfg;
        let (h, text) = (cfg.hidden_size, cfg.out_hidden_size);
        let (gh, gw) = (image.patch_rows, image.patch_cols);
        let rows = gh
            .checked_mul(gw)
            .filter(|&n| (4..=self.max_tokens * 4).contains(&n));
        let rows = rows.unwrap_or(0);
        ensure!(
            rows != 0
                && gh.is_multiple_of(2)
                && gw.is_multiple_of(2)
                && rows == image.tokens * 4
                && image.patches.len() == rows * cfg.patch_values(),
            "invalid GLM5 image patch span"
        );
        let matrices = self
            .blocks
            .iter()
            .flat_map(|b| {
                b.qkv
                    .iter()
                    .map(|p| &p.matrix)
                    .chain([&b.out.matrix])
                    .chain(b.ffn.matrices())
            })
            .chain([&self.merger_proj.matrix])
            .chain(self.merger.matrices())
            .collect::<Vec<_>>();
        let chunk_rows = rows.min(CHUNK);
        let (dense, partial) = Projections::need(&matrices, chunk_rows, false);
        let core = rows * h;
        let inner = cfg.intermediate_size.max(cfg.projection_intermediate_size);
        let tmp = core.max(chunk_rows * inner.max(text));
        let chunk = chunk_rows * (4 * h).max(text);
        let ff = chunk_rows * inner;
        let out = image.tokens * text;
        let angles = gh.max(gw) * 32;
        let bytes = 4 * (core + tmp + partial + angles)
            + 2 * (5 * core + chunk + 2 * ff + dense + out + image.patches.len());
        if bytes > memory.min(gpu.free_for_image()?) {
            return Err(ImageRejection::DeviceMemory.into());
        }
        let mut s = Scratch {
            x: gpu.zeros(core)?,
            norm: gpu.zeros(core)?,
            qkv: [gpu.zeros(core)?, gpu.zeros(core)?, gpu.zeros(core)?],
            attn: gpu.zeros(core)?,
            project: Project {
                weights: Projections::new(gpu, &matrices, chunk_rows, false)?,
                tmp: gpu.zeros(tmp)?,
            },
            chunk: gpu.zeros(chunk)?,
            gate: gpu.zeros(ff)?,
            up: gpu.zeros(ff)?,
        };
        let patches = gpu.upload(&image.patches)?;
        gpu.gemm(
            &patches,
            &self.patch,
            &mut s.project.tmp,
            (rows, cfg.patch_values(), h),
            true,
            true,
        )?;
        finish(
            gpu,
            gpu.read(&s.project.tmp),
            Some(&self.patch_bias),
            gpu.write(&mut s.x),
            rows,
            h,
            Finish::Add,
        )?;
        drop(patches);
        let angles = gpu.upload(
            &(0..gh.max(gw))
                .flat_map(|position| {
                    (0..16).flat_map(move |d| {
                        let (sin, cos) =
                            (position as f32 * 10_000f32.powf(-(d as f32) / 16.)).sin_cos();
                        [cos, sin]
                    })
                })
                .collect::<Vec<_>>(),
        )?;
        for block in &self.blocks {
            block.forward(gpu, cfg, &mut s, [gh, gw], &angles)?;
        }
        normalize(
            gpu,
            &s.x,
            &self.post,
            None,
            &mut s.norm,
            rows,
            cfg.rms_norm_eps,
        )?;
        let mut output = gpu.zeros(out)?;
        for start in (0..image.tokens).step_by(CHUNK) {
            let n = CHUNK.min(image.tokens - start);
            let merged = gpu.read(&s.norm).wrapping_byte_add(start * 4 * h * 2);
            status(
                unsafe {
                    ampweave_glm5_vision_group(
                        gpu.raw(),
                        merged,
                        gpu.write(&mut s.chunk),
                        n.try_into()?,
                        h.try_into()?,
                    )
                },
                "GLM5 vision convolution layout",
            )?;
            gpu.gemm(
                &s.chunk,
                &self.downsample,
                &mut s.project.tmp,
                (n, 4 * h, text),
                true,
                true,
            )?;
            finish(
                gpu,
                gpu.read(&s.project.tmp),
                Some(&self.downsample_bias),
                gpu.write(&mut s.chunk),
                n,
                text,
                Finish::Half,
            )?;
            self.merger_proj.output(gpu, &s.chunk, &mut s.project, n)?;
            let tmp = gpu.write(&mut s.project.tmp);
            self.merger_proj
                .finish(gpu, &s.project, tmp, n, Finish::Round)?;
            status(
                unsafe {
                    ampweave_vl_norm(
                        gpu.raw(),
                        gpu.read(&s.project.tmp),
                        gpu.read(&self.merger_scale),
                        gpu.read(&self.merger_bias),
                        gpu.write(&mut s.chunk),
                        n.try_into()?,
                        text.try_into()?,
                        1e-6,
                    )
                },
                "GLM5 vision merger normalization",
            )?;
            status(
                unsafe {
                    ampweave_glm5_vision_gelu(
                        gpu.raw(),
                        gpu.write(&mut s.chunk),
                        n.try_into()?,
                        text.try_into()?,
                    )
                },
                "GLM5 vision merger GELU",
            )?;
            self.merger
                .forward(gpu, &mut s, n, cfg.swiglu_limit, true)?;
            self.merger.down.finish(
                gpu,
                &s.project,
                gpu.write(&mut output.slice_mut(start * text..(start + n) * text)),
                n,
                Finish::Half,
            )?;
        }
        Ok(output)
    }
}
