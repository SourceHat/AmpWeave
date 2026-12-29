use super::*;
use crate::glm5::vision::{Config, Layout, VISUAL};

pub struct Glm {
    cfg: Config,
    max_tokens: usize,
    patch: Linear,
    blocks: Vec<Block>,
    post: Vec<f32>,
    sample: Linear,
    projection: Linear,
    norm: Norm,
    merger: Ffn,
}

struct Block {
    norm: [Vec<f32>; 2],
    head_norm: [Vec<f32>; 2],
    qkv: Linear,
    output: Linear,
    ffn: Ffn,
}

struct Ffn {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Ffn {
    fn run(&self, x: &[f32], limit: f32, merger: bool) -> Vec<f32> {
        let mut gate = self.gate.run(x);
        let up = self.up.run(x);
        gate.par_iter_mut().zip(up.par_iter()).for_each(|(g, &v)| {
            let mut a = fp16(*g);
            let mut b = fp16(v);
            if limit > 0. {
                b = b.clamp(-limit, limit);
            }
            if merger {
                if limit > 0. {
                    a = a.min(limit);
                }
                a = fp16(a / (1. + (-a).exp()));
            } else {
                a = fp16(a * fp16(1. / fp16(1. + fp16((-a).exp()))));
                if limit > 0. {
                    a = a.min(limit);
                }
            }
            *g = fp16(a * b);
        });
        self.down.run(&gate)
    }
}

impl Glm {
    pub fn load(
        w: &WeightArchive,
        layout: &Layout,
        mut reconstruct: impl FnMut(&str, usize, usize) -> Result<Vec<u16>>,
    ) -> Result<Self> {
        let cfg = &layout.config;
        let h = cfg.hidden_size;
        let text = cfg.out_hidden_size;
        let mut linear = |name: &str, input, output, bias| {
            Linear::load_visual(w, name, input, output, bias, &mut reconstruct)
        };
        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            let name = format!("{VISUAL}.blocks.{i}");
            let norm = |part| read(w, &format!("{name}.{part}.weight"));
            let qkv = if layout.fused_qkv[i] {
                linear(&format!("{name}.attn.qkv"), h, 3 * h, true)?
            } else {
                let mut weights = Vec::with_capacity(h * 3 * h);
                let mut bias = Vec::with_capacity(3 * h);
                for plane in ["q", "k", "v"] {
                    let projection = linear(&format!("{name}.attn.{plane}_proj"), h, h, true)?;
                    weights.extend(projection.weights);
                    bias.extend(projection.bias);
                }
                Linear {
                    input: h,
                    output: 3 * h,
                    weights,
                    bias,
                }
            };
            let inner = cfg.intermediate_size;
            blocks.push(Block {
                norm: [norm("norm1")?, norm("norm2")?],
                head_norm: [norm("attn.q_norm")?, norm("attn.k_norm")?],
                qkv,
                output: linear(&format!("{name}.attn.proj"), h, h, true)?,
                ffn: Ffn {
                    gate: linear(&format!("{name}.mlp.gate_proj"), h, inner, true)?,
                    up: linear(&format!("{name}.mlp.up_proj"), h, inner, true)?,
                    down: linear(&format!("{name}.mlp.down_proj"), inner, h, true)?,
                },
            });
        }
        let inner = cfg.projection_intermediate_size;
        Ok(Self {
            cfg: cfg.clone(),
            max_tokens: layout.processor.max_tokens(),
            patch: linear("model.visual.patch_embed.proj", cfg.patch_values(), h, true)?,
            blocks,
            post: read(w, "model.visual.post_layernorm.weight")?,
            sample: linear("model.visual.downsample", 4 * h, text, true)?,
            projection: linear("model.visual.merger.proj", text, text, false)?,
            norm: Norm::load(w, "model.visual.merger.post_projection_norm", text, 1e-6)?,
            merger: Ffn {
                gate: linear("model.visual.merger.gate_proj", text, inner, false)?,
                up: linear("model.visual.merger.up_proj", text, inner, false)?,
                down: linear("model.visual.merger.down_proj", inner, text, false)?,
            },
        })
    }
}

fn rms(v: &mut [f32], gain: &[f32], eps: f32) {
    let inv = (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32 + eps)
        .sqrt()
        .recip();
    for (x, w) in v.iter_mut().zip(gain) {
        *x = fp16(*x * inv * w);
    }
}

pub(super) fn normalized(x: &[f32], gain: &[f32], eps: f32) -> Vec<f32> {
    let mut out = x.to_vec();
    out.par_chunks_exact_mut(gain.len())
        .for_each(|v| rms(v, gain, eps));
    out
}

impl Tower for Glm {
    fn project(&self, image: &ImageInput) -> Result<Vec<u16>> {
        self.project_checked(image, &|| Ok(()))
    }

    fn project_checked(
        &self,
        image: &ImageInput,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Vec<u16>> {
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let (gh, gw) = (image.patch_rows, image.patch_cols);
        let n = gh.checked_mul(gw).context("invalid GLM image geometry")?;
        ensure!(
            (4..=4 * self.max_tokens).contains(&n)
                && gh.is_multiple_of(2)
                && gw.is_multiple_of(2)
                && n / 4 == image.tokens
                && image.patches.len() == n * cfg.patch_values(),
            "invalid GLM patch span"
        );
        let patches = image
            .patches
            .iter()
            .map(|&v| f16::from_bits(v).to_f32())
            .collect::<Vec<_>>();
        let mut x = self.patch.run(&patches);
        let angles: Vec<_> = (0..n)
            .flat_map(|i| {
                let (y, x) = coordinates(i, gw, 2);
                (0..32).map(move |j| {
                    let coord = if j < 16 { y } else { x };
                    (coord as f32 * 10000f32.powf(-((j % 16) as f32) / 16.)).sin_cos()
                })
            })
            .collect();
        for b in &self.blocks {
            check()?;
            let mut qkv = b.qkv.run(&normalized(&x, &b.norm[0], eps));
            qkv.par_chunks_exact_mut(3 * h)
                .enumerate()
                .for_each(|(i, row)| {
                    for x in &mut *row {
                        *x = fp16(*x);
                    }
                    let freq = &angles[i * 32..(i + 1) * 32];
                    for (qk, scale) in row.chunks_exact_mut(h).zip(&b.head_norm) {
                        for head in qk.chunks_exact_mut(64) {
                            rms(head, scale, eps);
                            let (a, z) = head.split_at_mut(32);
                            for ((x, y), &(sin, cos)) in a.iter_mut().zip(z).zip(freq) {
                                (*x, *y) = (fp16(*x * cos - *y * sin), fp16(*y * cos + *x * sin));
                            }
                        }
                    }
                });
            let attended = attention(&qkv, cfg.num_heads, h, fp16, false);
            drop(qkv);
            for (v, y) in x.iter_mut().zip(b.output.run(&attended)) {
                *v += y;
            }
            let ffn = b
                .ffn
                .run(&normalized(&x, &b.norm[1], eps), cfg.swiglu_limit, false);
            for (v, y) in x.iter_mut().zip(ffn) {
                *v += y;
            }
        }
        let z = normalized(&x, &self.post, eps);
        x.par_chunks_mut(4 * h)
            .zip(z.par_chunks(4 * h))
            .for_each(|(out, src)| {
                for (channel, group) in out.chunks_exact_mut(4).enumerate() {
                    for (j, v) in group.iter_mut().enumerate() {
                        *v = src[j * h + channel];
                    }
                }
            });
        let mut down = self.sample.run(&x);
        for v in &mut down {
            *v = fp16(*v);
        }
        let mut projected = self.projection.run(&down);
        for v in &mut projected {
            *v = fp16(*v);
        }
        let mut out = self.norm.apply(&projected, fp16);
        for v in &mut out {
            *v = fp16(0.5 * *v * (1. + libm::erff(*v * std::f32::consts::FRAC_1_SQRT_2)));
        }
        let out: Vec<_> = self
            .merger
            .run(&out, cfg.swiglu_limit, true)
            .into_iter()
            .map(f16::from_f32)
            .collect();
        ensure!(
            out.iter().all(|x| x.is_finite()),
            "nonfinite GLM CPU image embedding"
        );
        Ok(out.into_iter().map(f16::to_bits).collect())
    }
}
