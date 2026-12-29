use super::*;
use crate::ampweave::vision::Vision;

#[cfg(test)]
#[test]
#[ignore = "requires Inkling GGUF, its tokenizer and a matching vision companion"]
fn gguf_companion_matches_geometry_tokenizer_and_template() -> Result<()> {
    use std::path::PathBuf;
    let model = PathBuf::from(std::env::var("AMPWEAVE_INKLING_GGUF")?);
    let tokenizer = PathBuf::from(std::env::var("AMPWEAVE_INKLING_TOKENIZER_DIR")?);
    let donor = PathBuf::from(std::env::var("AMPWEAVE_INKLING_VISION_DIR")?);
    let archive = crate::gguf::Archive::open(&model)?;
    let target = archive.inkling_config()?;
    let mut chat = crate::chat::ChatTokenizer::load_inkling_gguf(&tokenizer, &archive)?;
    let mut different = target.clone();
    different.text_config.loop_config.num_passes += 1;
    assert!(Inkling::load_gguf_companion(&donor, &different, &chat).is_err());
    let tokenizer = std::mem::take(&mut chat.tokenizer_sha256);
    assert!(Inkling::load_gguf_companion(&donor, &target, &chat).is_err());
    chat.tokenizer_sha256 = tokenizer;
    let template = std::mem::take(&mut chat.template_sha256);
    assert!(Inkling::load_gguf_companion(&donor, &target, &chat).is_err());
    chat.template_sha256 = template;
    let (vision, encoder) = Inkling::load_gguf_companion(&donor, &target, &chat)?;
    chat.with_inkling_vision(vision, Encoder::new(encoder, 1)?)?;
    Ok(())
}

pub struct Inkling {
    cfg: Vision,
    patch: Linear,
    cls: Vec<f32>,
    pos: Vec<f32>,
    pre: Norm,
    blocks: Vec<Block>,
    up: Linear,
    down: Linear,
}

struct Block {
    qkv: Linear,
    out: Linear,
    up: Linear,
    down: Linear,
    norm: [Norm; 2],
    scale: [Vec<f32>; 2],
}

fn activate(x: &mut [f32]) {
    x.par_chunks_mut(4096).for_each(|chunk| {
        for v in chunk {
            let t = bf(*v);
            *v = bf(0.5 * t * (1. + libm::erff(t * std::f32::consts::FRAC_1_SQRT_2)));
        }
    });
}

impl Inkling {
    /// A text-only GGUF needs the original tower, tokenizer and prompt layout.
    pub fn load_gguf_companion(
        dir: &std::path::Path,
        target: &crate::ampweave::Inkling,
        chat: &crate::chat::ChatTokenizer,
    ) -> Result<(Vision, Self)> {
        let donor = crate::ampweave::Inkling::read(dir)?;
        ensure!(
            donor.text_config == target.text_config && donor.eos_token_id == target.eos_token_id,
            "Inkling vision companion does not match GGUF text geometry or EOS"
        );
        let source = crate::chat::ChatTokenizer::load_inkling(dir)?;
        ensure!(
            source.tokenizer_sha256 == chat.tokenizer_sha256
                && source.template_sha256 == chat.template_sha256,
            "Inkling vision companion must match the GGUF tokenizer and chat template"
        );
        let vision = donor
            .vision_config
            .context("missing Inkling vision tower")?;
        vision.validate(target.text_config.hidden_size)?;
        let encoder = Self::load(&WeightArchive::open(dir)?, &vision)?;
        Ok((vision, encoder))
    }

    pub fn load(w: &WeightArchive, cfg: &Vision) -> Result<Self> {
        cfg.validate(cfg.text_hidden_size)?;
        let h = cfg.hidden_size;
        let inner = (cfg.mlp_ratio * h as f32) as usize;
        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let name = format!("model.visual.backbone.layers.{i}");
            let linear =
                |suffix: &str, k, n| Linear::load(w, &format!("{name}.{suffix}"), k, n, true);
            let mut weights = Vec::with_capacity(3 * h * h);
            let mut bias = Vec::with_capacity(3 * h);
            for p in ["q", "k", "v"] {
                let plane = linear(&format!("self_attn.{p}_proj"), h, h)?;
                weights.extend(plane.weights);
                bias.extend(plane.bias);
            }
            let norm = |n| Norm::load(w, &format!("{name}.ln_{n}"), h, cfg.layer_norm_eps);
            let scale = |n| read(w, &format!("{name}.ls_{n}.gamma"));
            let scale = [scale(1)?, scale(2)?];
            ensure!(
                scale.iter().all(|s| s.len() == h),
                "invalid Inkling layer scale"
            );
            blocks.push(Block {
                qkv: Linear {
                    weights,
                    bias,
                    input: h,
                    output: 3 * h,
                },
                out: linear("self_attn.out_proj", h, h)?,
                up: linear("mlp.c_fc", h, inner)?,
                down: linear("mlp.c_proj", inner, h)?,
                norm: [norm(1)?, norm(2)?],
                scale,
            });
        }
        let embedding = |name| read(w, &format!("model.visual.backbone.embeddings.{name}"));
        let pos = embedding("position_embedding")?;
        let mut cls = embedding("class_embedding")?;
        let cls_pos = embedding("cls_position_embedding")?;
        ensure!(
            pos.len() == cfg.posemb_grid_size.pow(2) * h && cls.len() == h && cls_pos.len() == h,
            "invalid Inkling positions"
        );
        for (x, v) in cls.iter_mut().zip(cls_pos) {
            *x = bf(*x + v);
        }
        Ok(Self {
            cfg: cfg.clone(),
            patch: Linear::load(
                w,
                "model.visual.backbone.embeddings.patch_embedding",
                3 * cfg.native_patch_size.pow(2),
                h,
                false,
            )?,
            cls,
            pos,
            pre: Norm::load(w, "model.visual.backbone.ln_pre", h, cfg.layer_norm_eps)?,
            blocks,
            up: Linear::load(
                w,
                "model.visual.proj_in",
                h * cfg.adapter_merge_size.pow(2),
                cfg.projection_hidden_dim,
                false,
            )?,
            down: Linear::load(
                w,
                "model.visual.proj_out",
                cfg.projection_hidden_dim,
                cfg.text_hidden_size,
                false,
            )?,
        })
    }
}

impl Tower for Inkling {
    fn project(&self, image: &ImageInput) -> Result<Vec<u16>> {
        self.project_checked(image, &|| Ok(()))
    }

    fn project_checked(
        &self,
        image: &ImageInput,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Vec<u16>> {
        let (r, c) = (image.patch_rows, image.patch_cols);
        let n = r.checked_mul(c).context("invalid Inkling patch grid")?;
        let cfg = &self.cfg;
        let (h, merge, g) = (
            cfg.hidden_size,
            cfg.adapter_merge_size,
            cfg.posemb_grid_size,
        );
        ensure!(
            (1..cfg.max_patch_rows()).contains(&n)
                && r.is_multiple_of(merge)
                && c.is_multiple_of(merge)
                && image.tokens == n / merge.pow(2)
                && image.patches.len() == n * self.patch.input,
            "invalid Inkling vision input"
        );
        let mut x = Vec::with_capacity((n + 1) * h);
        x.extend_from_slice(&self.cls);
        let patches = image
            .patches
            .iter()
            .map(|&v| bf16::from_bits(v).to_f32())
            .collect::<Vec<_>>();
        x.extend(self.patch.run(&patches));
        x[h..].par_chunks_mut(h).enumerate().for_each(|(i, row)| {
            let (a, b) = coordinates(i, c, merge);
            let coord = |p: usize, total: usize| {
                ((p as f32 + 0.5) * g as f32 / total as f32 - 0.5).clamp(0., (g - 1) as f32)
            };
            let (y, x) = (coord(a, r), coord(b, c));
            let (y0, x0) = (y as usize, x as usize);
            let (y1, x1) = ((y0 + 1).min(g - 1), (x0 + 1).min(g - 1));
            for (j, v) in row.iter_mut().enumerate() {
                let pos = |y: usize, x: usize| self.pos[(y * g + x) * h + j];
                let line = |y| (1. - x.fract()) * pos(y, x0) + x.fract() * pos(y, x1);
                *v = bf(bf(*v) + bf((1. - y.fract()) * line(y0) + y.fract() * line(y1)));
            }
        });
        let angles: Vec<_> = (0..n)
            .flat_map(|i| {
                let (y, x) = coordinates(i, c, merge);
                (0..32).map(move |pair| {
                    let pos = 1 + if pair < 16 { x } else { y };
                    (pos as f32 / 10000f32.powf((pair % 16) as f32 / 16.)).sin_cos()
                })
            })
            .collect();
        x = self.pre.apply(&x, bf);
        let residual = |x: &mut [f32], y: Vec<f32>, gamma: &[f32]| {
            x.par_chunks_mut(h)
                .zip(y.par_chunks(h))
                .for_each(|(out, src)| {
                    for ((a, &b), &scale) in out.iter_mut().zip(src).zip(gamma) {
                        *a = bf(*a + bf(bf(b) * scale));
                    }
                });
        };
        for b in &self.blocks {
            check()?;
            let mut qkv = b.qkv.run(&b.norm[0].apply(&x, bf));
            qkv.par_chunks_mut(h * 3).enumerate().for_each(|(i, row)| {
                for v in &mut *row {
                    *v = bf(*v);
                }
                if i == 0 {
                    return;
                }
                for head in row[..h * 2].chunks_exact_mut(64) {
                    for (p, &(sin, cos)) in
                        head.chunks_exact_mut(2).zip(&angles[(i - 1) * 32..i * 32])
                    {
                        (p[0], p[1]) = (bf(p[0] * cos - p[1] * sin), bf(p[1] * cos + p[0] * sin));
                    }
                }
            });
            let attended = attention(&qkv, cfg.num_attention_heads, h, bf, true);
            drop(qkv);
            residual(&mut x, b.out.run(&attended), &b.scale[0]);
            let mut hidden = b.up.run(&b.norm[1].apply(&x, bf));
            activate(&mut hidden);
            residual(&mut x, b.down.run(&hidden), &b.scale[1]);
        }
        let mut hidden = self.up.run(&x[h..]);
        activate(&mut hidden);
        let out: Vec<_> = self
            .down
            .run(&hidden)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        ensure!(
            out.iter().all(|x| x.is_finite()),
            "nonfinite Inkling CPU embedding"
        );
        Ok(out.into_iter().map(bf16::to_bits).collect())
    }
}
