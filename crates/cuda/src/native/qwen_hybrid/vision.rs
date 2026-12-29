use super::{Gpu, Plane};
use crate::native::{Const, Ptr, exl3::PackedLinear, status};
use ampweave_core::{
    ampweave::vision::{ImageInput, ImageRejection},
    model::WeightArchive,
    qwen_hybrid::vision::{Config, Image, ImageSpan, Layout},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;

unsafe extern "C" {
    fn ampweave_vision_attention_128(
        stream: Ptr,
        q: Const,
        k: Const,
        v: Const,
        out: Ptr,
        rows: i32,
        heads: i32,
        scale: f32,
    ) -> i32;
    fn ampweave_vl_position(
        stream: Ptr,
        x: Ptr,
        bias: Const,
        pos: Const,
        hidden: i32,
        h: i32,
        w: i32,
        merge: i32,
        grid: i32,
    ) -> i32;
    fn ampweave_vl_norm(
        stream: Ptr,
        x: Const,
        w: Const,
        b: Const,
        out: Ptr,
        rows: i32,
        hidden: i32,
        eps: f32,
    ) -> i32;
    fn ampweave_vl_qkv(
        stream: Ptr,
        x: Const,
        bias: Const,
        out: Ptr,
        rows: i32,
        heads: i32,
        dim: i32,
        w: i32,
        merge: i32,
        rope: i32,
    ) -> i32;
    fn ampweave_vl_trim(stream: Ptr, x: Const, out: Ptr, n: i32, dim: i32) -> i32;
    fn ampweave_vl_finish(
        stream: Ptr,
        src: Const,
        bias: Const,
        out: Ptr,
        rows: i32,
        cols: i32,
        logical: i32,
        mode: i32,
    ) -> i32;
}

const PREFIX: &str = "model.visual";
const ATTENTION_WIDTH: usize = 128;

struct Norm(Plane, Plane);

impl Norm {
    fn load(gpu: &Gpu, w: &WeightArchive, name: &str) -> Result<Self> {
        let plane = |suffix| gpu.upload(&w.read_f16(&format!("{name}.{suffix}"))?);
        Ok(Self(plane("weight")?, plane("bias")?))
    }

    fn forward(
        &self,
        gpu: &Gpu,
        x: &CudaSlice<f32>,
        out: &mut Plane,
        rows: usize,
        h: usize,
    ) -> Result<()> {
        status(
            unsafe {
                ampweave_vl_norm(
                    gpu.raw(),
                    gpu.read(x),
                    gpu.read(&self.0),
                    gpu.read(&self.1),
                    gpu.write(out),
                    rows.try_into()?,
                    h.try_into()?,
                    1e-6,
                )
            },
            "SenseNova vision normalization",
        )
    }
}

enum ProjectionWeights {
    Packed(PackedLinear),
    Dense(CudaSlice<u16>),
}

struct Projection {
    weights: ProjectionWeights,
    bias: Plane,
    input: usize,
    output: usize,
}

impl Projection {
    fn load(
        gpu: &Gpu,
        w: &WeightArchive,
        layout: &Layout,
        name: &str,
        input: usize,
        output: usize,
    ) -> Result<Self> {
        let (weights, input, output) = if layout.dense.contains(name) {
            (
                ProjectionWeights::Dense(gpu.upload(&w.read_f16(&format!("{name}.weight"))?)?),
                input,
                output,
            )
        } else if layout.projections.contains_key(name) {
            let spec = layout.projections.get(name).unwrap();
            (
                ProjectionWeights::Packed(PackedLinear::load(
                    gpu,
                    w,
                    name,
                    spec.input,
                    spec.output,
                )?),
                spec.input,
                spec.output,
            )
        } else {
            // Qwen4 stores attention Q/K/V as one dense fused matrix. Split it
            // once on the host so the existing three projection kernels remain
            // unchanged.
            let fused = name
                .strip_suffix("q_proj")
                .or_else(|| name.strip_suffix("k_proj"))
                .or_else(|| name.strip_suffix("v_proj"))
                .map(|prefix| format!("{prefix}qkv"))
                .context("missing verified vision projection")?;
            ensure!(layout.dense.contains(&fused));
            let index = if name.ends_with("q_proj") {
                0
            } else if name.ends_with("k_proj") {
                1
            } else {
                2
            };
            let mut matrix = w.read_f16(&format!("{fused}.weight"))?;
            let row = input * output;
            matrix = matrix[index * row..(index + 1) * row].to_vec();
            (
                ProjectionWeights::Dense(gpu.upload(&matrix)?),
                input,
                output,
            )
        };
        let bias_name = if layout.dense.contains(name) {
            name.to_owned()
        } else if layout.projections.contains_key(name) {
            name.to_owned()
        } else {
            let prefix = name
                .strip_suffix("q_proj")
                .or_else(|| name.strip_suffix("k_proj"))
                .or_else(|| name.strip_suffix("v_proj"))
                .unwrap();
            format!("{prefix}qkv")
        };
        let bias = if bias_name.ends_with("qkv") {
            let full = w.read_f16(&format!("{bias_name}.bias"))?;
            let row = output;
            let index = if name.ends_with("q_proj") {
                0
            } else if name.ends_with("k_proj") {
                1
            } else {
                2
            };
            gpu.upload(&full[index * row..(index + 1) * row])?
        } else {
            gpu.upload(&w.read_f16(&format!("{name}.bias"))?)?
        };
        Ok(Self {
            weights,
            bias,
            input,
            output,
        })
    }

    fn multiply(
        &self,
        gpu: &Gpu,
        x: &Plane,
        dense: &mut Plane,
        tmp: &mut CudaSlice<f32>,
        rows: usize,
    ) -> Result<()> {
        match &self.weights {
            ProjectionWeights::Packed(weights) => {
                weights.reconstruct(gpu, dense, 0..self.output)?;
                gpu.gemm(x, dense, tmp, (rows, self.input, self.output), true, false)
            }
            ProjectionWeights::Dense(weights) => {
                gpu.gemm(x, weights, tmp, (rows, self.input, self.output), true, true)
            }
        }
    }

    fn finish(
        &self,
        gpu: &Gpu,
        tmp: &CudaSlice<f32>,
        out: Ptr,
        rows: usize,
        logical: usize,
        mode: i32,
    ) -> Result<()> {
        status(
            unsafe {
                ampweave_vl_finish(
                    gpu.raw(),
                    gpu.read(tmp),
                    gpu.read(&self.bias),
                    out,
                    rows.try_into()?,
                    self.output.try_into()?,
                    logical.try_into()?,
                    mode,
                )
            },
            "SenseNova vision projection epilogue",
        )
    }
}

struct Block {
    norm1: Norm,
    norm2: Norm,
    qkv: [Projection; 3],
    output: Projection,
    up: Projection,
    down: Projection,
}

impl Block {
    fn load(
        gpu: &Gpu,
        w: &WeightArchive,
        layout: &Layout,
        cfg: &Config,
        index: usize,
    ) -> Result<Self> {
        let prefix = format!("{PREFIX}.blocks.{index}");
        let h = cfg.hidden_size;
        let inner = cfg.intermediate_size;
        let proj = |name, input, output| {
            Projection::load(gpu, w, layout, &format!("{prefix}.{name}"), input, output)
        };
        Ok(Self {
            norm1: Norm::load(gpu, w, &format!("{prefix}.norm1"))?,
            norm2: Norm::load(gpu, w, &format!("{prefix}.norm2"))?,
            qkv: [
                proj("attn.q_proj", h, h)?,
                proj("attn.k_proj", h, h)?,
                proj("attn.v_proj", h, h)?,
            ],
            output: proj("attn.proj", h, h)?,
            up: proj("mlp.linear_fc1", h, inner)?,
            down: proj("mlp.linear_fc2", inner, h)?,
        })
    }

    fn forward(&self, gpu: &Gpu, cfg: &Config, grid: [usize; 3], s: &mut Scratch) -> Result<()> {
        let [_, gh, gw] = grid;
        let rows = gh * gw;
        let h = cfg.hidden_size;
        let head = h / cfg.num_heads;
        self.norm1.forward(gpu, &s.x, &mut s.normalized, rows, h)?;
        for (i, (p, plane)) in self.qkv.iter().zip(s.qkv.iter_mut()).enumerate() {
            p.multiply(gpu, &s.normalized, &mut s.dense, &mut s.tmp, rows)?;
            status(
                unsafe {
                    ampweave_vl_qkv(
                        gpu.raw(),
                        gpu.read(&s.tmp),
                        gpu.read(&p.bias),
                        gpu.write(plane),
                        rows.try_into()?,
                        cfg.num_heads.try_into()?,
                        head.try_into()?,
                        gw.try_into()?,
                        cfg.spatial_merge_size.try_into()?,
                        i32::from(i < 2),
                    )
                },
                "SenseNova vision QKV and two-axis RoPE",
            )?;
        }
        status(
            unsafe {
                ampweave_vision_attention_128(
                    gpu.raw(),
                    gpu.read(&s.qkv[0]),
                    gpu.read(&s.qkv[1]),
                    gpu.read(&s.qkv[2]),
                    gpu.write(&mut s.attention),
                    rows.try_into()?,
                    cfg.num_heads.try_into()?,
                    (head as f32).sqrt().recip(),
                )
            },
            "SenseNova vision attention",
        )?;
        status(
            unsafe {
                ampweave_vl_trim(
                    gpu.raw(),
                    gpu.read(&s.attention),
                    gpu.write(&mut s.normalized),
                    (rows * h).try_into()?,
                    head.try_into()?,
                )
            },
            "SenseNova vision attention output",
        )?;
        self.output
            .multiply(gpu, &s.normalized, &mut s.dense, &mut s.tmp, rows)?;
        self.output
            .finish(gpu, &s.tmp, gpu.write(&mut s.x), rows, h, 0)?;
        self.norm2.forward(gpu, &s.x, &mut s.normalized, rows, h)?;
        self.up
            .multiply(gpu, &s.normalized, &mut s.dense, &mut s.tmp, rows)?;
        self.up.finish(
            gpu,
            &s.tmp,
            gpu.write(&mut s.mlp),
            rows,
            cfg.intermediate_size,
            1,
        )?;
        self.down
            .multiply(gpu, &s.mlp, &mut s.dense, &mut s.tmp, rows)?;
        self.down
            .finish(gpu, &s.tmp, gpu.write(&mut s.x), rows, h, 0)
    }
}

struct Scratch {
    x: CudaSlice<f32>,
    tmp: CudaSlice<f32>,
    normalized: Plane,
    mlp: Plane,
    dense: Plane,
    qkv: [Plane; 3],
    attention: Plane,
}

pub struct Encoder {
    config: Config,
    max_image_tokens: usize,
    patch: Plane,
    patch_bias: Plane,
    position: Plane,
    layers: Vec<Block>,
    merger_norm: Norm,
    merge_up: Projection,
    merge_down: Projection,
    dense_elements: usize,
}

pub(in crate::native) struct StoredImage {
    pub span: ImageSpan,
    pub values: Option<Plane>,
}

impl StoredImage {
    pub(in crate::native) fn from_host(
        gpu: &Gpu,
        image: ImageInput,
        merge: usize,
        width: usize,
        available: usize,
    ) -> Result<Self> {
        ensure!(
            image.tokens > 0
                && image.patches.is_empty()
                && image.patch_rows.is_multiple_of(merge)
                && image.patch_cols.is_multiple_of(merge),
            "invalid host vision payload"
        );
        let span = ImageSpan {
            first: image.first_token,
            rows: image.patch_rows / merge,
            cols: image.patch_cols / merge,
        };
        ensure!(
            span.rows.checked_mul(span.cols) == Some(image.tokens),
            "invalid host vision grid"
        );
        let values = image
            .embeddings
            .map(|host| -> Result<_> {
                ensure!(
                    image.tokens.checked_mul(width) == Some(host.len()),
                    "invalid host vision width"
                );
                if host.len() * 2 > available {
                    return Err(ImageRejection::DeviceMemory.into());
                }
                gpu.upload(&host)
            })
            .transpose()?;
        Ok(Self { span, values })
    }
}

impl Encoder {
    pub fn load(gpu: &Gpu, weights: &WeightArchive, layout: Layout) -> Result<Self> {
        let cfg = &layout.config;
        ensure!(
            cfg.hidden_size / cfg.num_heads <= ATTENTION_WIDTH && cfg.merged_width() <= 32768,
            "vision attention or merger width is not supported by this build"
        );
        let projection = |suffix, input, output| {
            Projection::load(
                gpu,
                weights,
                &layout,
                &format!("{PREFIX}.{suffix}"),
                input,
                output,
            )
        };
        let h = cfg.hidden_size;
        let inner = cfg.intermediate_size;
        let m = cfg.merged_width();
        let dense_elements = layout
            .projections
            .values()
            .map(|spec| spec.input * spec.output)
            .max()
            .unwrap_or(0)
            .max(h * h * 3)
            .max(h * inner)
            .max(inner * h)
            .max(m * m)
            .max(m * cfg.out_hidden_size);
        let layers = (0..cfg.depth)
            .map(|i| Block::load(gpu, weights, &layout, cfg, i))
            .collect::<Result<_>>()?;
        Ok(Self {
            layers,
            patch: gpu.upload(&weights.read_f16(&format!("{PREFIX}.patch_embed.proj.weight"))?)?,
            patch_bias: gpu
                .upload(&weights.read_f16(&format!("{PREFIX}.patch_embed.proj.bias"))?)?,
            // The interpolation kernel consumes BF16, unlike the FP16 projections.
            position: {
                let name = format!("{PREFIX}.pos_embed.weight");
                let mut values = weights.read_u16(&name)?;
                if weights.tensor(&name)?.dtype == ampweave_core::model::Dtype::F16 {
                    for word in &mut values {
                        *word =
                            half::bf16::from_f32(half::f16::from_bits(*word).to_f32()).to_bits();
                    }
                }
                gpu.upload(&values)?
            },
            merger_norm: Norm::load(gpu, weights, &format!("{PREFIX}.merger.norm"))?,
            merge_up: projection("merger.linear_fc1", m, m)?,
            merge_down: projection("merger.linear_fc2", m, cfg.out_hidden_size)?,
            dense_elements,
            max_image_tokens: layout
                .processor
                .max_tokens()
                .min(65536 / cfg.spatial_merge_size.pow(2)),
            config: layout.config,
        })
    }

    pub fn encode(&self, gpu: &Gpu, image: &Image) -> Result<Plane> {
        self.encode_limited(gpu, image, usize::MAX)
    }

    pub(in crate::native) fn store(
        &self,
        gpu: &Gpu,
        image: ImageInput,
        limit: usize,
    ) -> Result<StoredImage> {
        let merge = self.config.spatial_merge_size;
        ensure!(
            image.patch_rows > 0
                && image.patch_cols > 0
                && image.patch_rows.is_multiple_of(merge)
                && image.patch_cols.is_multiple_of(merge),
            "invalid vision placeholder geometry"
        );
        let span = ImageSpan {
            first: image.first_token,
            rows: image.patch_rows / merge,
            cols: image.patch_cols / merge,
        };
        ensure!(
            span.rows.checked_mul(span.cols) == Some(image.tokens),
            "vision placeholder extent differs from its patches"
        );
        let values = if image.patches.is_empty() {
            None
        } else {
            Some(self.encode_limited(
                gpu,
                &Image {
                    patches: image.patches,
                    grid: [1, image.patch_rows, image.patch_cols],
                    text_tokens: image.tokens,
                },
                limit,
            )?)
        };
        Ok(StoredImage { span, values })
    }

    // Scratch is reused serially; embeddings stay live for each admitted lane.
    pub(in crate::native) fn serving_bytes(&self, slots: usize) -> u64 {
        let output = self.max_image_tokens * self.config.out_hidden_size * 2;
        (self.encode_bytes(self.max_image_tokens) + slots.saturating_sub(1) * output) as u64
    }

    fn encode_bytes(&self, tokens: usize) -> usize {
        let cfg = &self.config;
        let rows = tokens * cfg.spatial_merge_size.pow(2);
        let hidden = rows * cfg.hidden_size;
        let mlp = (rows * cfg.padded_intermediate()).max(hidden);
        let output = tokens * cfg.out_hidden_size;
        let padded = rows * cfg.num_heads * ATTENTION_WIDTH;
        4 * (hidden + mlp.max(output))
            + 2 * (hidden
                + mlp
                + self.dense_elements
                + 4 * padded
                + rows * cfg.patch_width()
                + output)
    }

    fn encode_limited(&self, gpu: &Gpu, image: &Image, limit: usize) -> Result<Plane> {
        let cfg = &self.config;
        let [t, gh, gw] = image.grid;
        let rows = gh.checked_mul(gw).context("image grid overflows")?;
        let merge = cfg.spatial_merge_size;
        ensure!(
            t == 1
                && (1..=65536).contains(&rows)
                && gh.is_multiple_of(merge)
                && gw.is_multiple_of(merge)
                && rows * cfg.patch_width() == image.patches.len()
                && image.text_tokens == rows / merge.pow(2),
            "invalid SenseNova image patch span"
        );
        let h = cfg.hidden_size;
        let patch_width = cfg.patch_width();
        let rows_hidden = rows * h;
        let mlp_elements = (rows * cfg.padded_intermediate()).max(rows_hidden);
        let output_elements = image.text_tokens * cfg.out_hidden_size;
        let tmp_elements = mlp_elements.max(output_elements);
        let padded = rows * cfg.num_heads * ATTENTION_WIDTH;
        let bytes = self.encode_bytes(image.text_tokens);
        if bytes > gpu.memory()?.0.min(limit) {
            return Err(ImageRejection::DeviceMemory.into());
        }
        let mut s = Scratch {
            x: gpu.zeros(rows_hidden)?,
            tmp: gpu.zeros(tmp_elements)?,
            normalized: gpu.zeros(rows_hidden)?,
            mlp: gpu.zeros(mlp_elements)?,
            dense: gpu.zeros(self.dense_elements)?,
            qkv: [gpu.zeros(padded)?, gpu.zeros(padded)?, gpu.zeros(padded)?],
            attention: gpu.zeros(padded)?,
        };
        let input = gpu.upload(&image.patches)?;
        gpu.gemm(
            &input,
            &self.patch,
            &mut s.x,
            (rows, patch_width, h),
            true,
            true,
        )?;
        status(
            unsafe {
                ampweave_vl_position(
                    gpu.raw(),
                    gpu.write(&mut s.x),
                    gpu.read(&self.patch_bias),
                    gpu.read(&self.position),
                    h.try_into()?,
                    gh.try_into()?,
                    gw.try_into()?,
                    merge.try_into()?,
                    cfg.num_position_embeddings.isqrt().try_into()?,
                )
            },
            "SenseNova vision position embeddings",
        )?;
        drop(input);
        for block in &self.layers {
            block.forward(gpu, cfg, image.grid, &mut s)?;
        }
        self.merger_norm
            .forward(gpu, &s.x, &mut s.normalized, rows, h)?;
        let n = image.text_tokens;
        let mut output = gpu.zeros(output_elements)?;
        self.merge_up
            .multiply(gpu, &s.normalized, &mut s.dense, &mut s.tmp, n)?;
        self.merge_up
            .finish(gpu, &s.tmp, gpu.write(&mut s.mlp), n, cfg.merged_width(), 1)?;
        self.merge_down
            .multiply(gpu, &s.mlp, &mut s.dense, &mut s.tmp, n)?;
        self.merge_down.finish(
            gpu,
            &s.tmp,
            gpu.write(&mut output),
            n,
            cfg.out_hidden_size,
            2,
        )?;
        Ok(output)
    }
}
