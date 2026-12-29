use super::*;
use crate::qwen_hybrid::vision::Layout;

pub struct Qwen {
    hidden: usize,
    heads: usize,
    grid: usize,
    merge: usize,
    patch: Linear,
    positions: Vec<f32>,
    blocks: Vec<Block>,
    norm: Norm,
    up: Linear,
    down: Linear,
}

struct Block {
    norm1: Norm,
    qkv: Linear,
    output: Linear,
    norm2: Norm,
    up: Linear,
    down: Linear,
}

impl Qwen {
    pub fn load(
        w: &WeightArchive,
        layout: &Layout,
        mut reconstruct: impl FnMut(&str, usize, usize) -> Result<Vec<u16>>,
    ) -> Result<Self> {
        let mut projection = |name: &str, input, output| {
            Linear::load_visual(w, name, input, output, true, &mut reconstruct)
        };
        let cfg = &layout.config;
        let h = cfg.hidden_size;
        let m = cfg.merged_width();
        let grid = cfg.num_position_embeddings.isqrt();
        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            let base = format!("model.visual.blocks.{i}");
            let mut linear =
                |part: &str, input, output| projection(&format!("{base}.{part}"), input, output);
            let qkv = if layout.dense.contains(&format!("{base}.attn.qkv")) {
                linear("attn.qkv", h, 3 * h)?
            } else {
                let mut weights = Vec::with_capacity(3 * h * h);
                let mut bias = Vec::with_capacity(3 * h);
                for id in ["q", "k", "v"] {
                    let p = linear(&format!("attn.{id}_proj"), h, h)?;
                    weights.extend(p.weights);
                    bias.extend(p.bias);
                }
                Linear {
                    weights,
                    bias,
                    input: h,
                    output: 3 * h,
                }
            };
            let fc1 = format!("{base}.mlp.linear_fc1");
            let inner = match layout.projections.get(&fc1) {
                Some(spec) => spec.output,
                None => w.tensor(&format!("{fc1}.weight"))?.shape[0],
            };
            blocks.push(Block {
                norm1: Norm::load(w, &format!("{base}.norm1"), h, 1e-6)?,
                qkv,
                output: linear("attn.proj", h, h)?,
                norm2: Norm::load(w, &format!("{base}.norm2"), h, 1e-6)?,
                up: linear("mlp.linear_fc1", h, inner)?,
                down: linear("mlp.linear_fc2", inner, h)?,
            });
        }
        Ok(Self {
            hidden: h,
            heads: cfg.num_heads,
            grid,
            merge: cfg.spatial_merge_size,
            patch: Linear::load(
                w,
                "model.visual.patch_embed.proj",
                cfg.patch_width(),
                h,
                true,
            )?,
            positions: read(w, "model.visual.pos_embed.weight")?,
            blocks,
            norm: Norm::load(w, "model.visual.merger.norm", h, 1e-6)?,
            up: projection("model.visual.merger.linear_fc1", m, m)?,
            down: projection("model.visual.merger.linear_fc2", m, cfg.out_hidden_size)?,
        })
    }

    fn position(&self, x: &mut [f32], rows: usize, cols: usize) {
        let g = self.grid;
        let h = self.hidden;
        x.par_chunks_mut(h).enumerate().for_each(|(i, row)| {
            let (r, c) = coordinates(i, cols, self.merge);
            let y = (r * (g - 1)) as f32 / (rows - 1).max(1) as f32;
            let x = (c * (g - 1)) as f32 / (cols - 1).max(1) as f32;
            let (x0, y0) = (x as usize, y as usize);
            let (x1, y1) = ((x0 + 1).min(g - 1), (y0 + 1).min(g - 1));
            let (dx, dy) = (x.fract(), y.fract());
            for (j, v) in row.iter_mut().enumerate() {
                let at =
                    |r: usize, c: usize, s: f32| bf(self.positions[(r * g + c) * h + j] * bf(s));
                let a = bf(at(y0, x0, (1. - dx) * (1. - dy)) + at(y0, x1, dx * (1. - dy)));
                *v += bf(bf(a + at(y1, x0, (1. - dx) * dy)) + at(y1, x1, dx * dy));
            }
        });
    }
}

impl Tower for Qwen {
    fn project(&self, image: &ImageInput) -> Result<Vec<u16>> {
        self.project_checked(image, &|| Ok(()))
    }

    fn project_checked(
        &self,
        image: &ImageInput,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Vec<u16>> {
        let (rows, cols) = (image.patch_rows, image.patch_cols);
        let n = rows.checked_mul(cols).context("invalid patch grid")?;
        let (h, merge) = (self.hidden, self.merge);
        ensure!(
            (1..=65536).contains(&n)
                && rows.is_multiple_of(merge)
                && cols.is_multiple_of(merge)
                && image.tokens == n / merge.pow(2)
                && image.patches.len() == n * self.patch.input,
            "invalid Qwen image geometry"
        );
        let patch: Vec<_> = image
            .patches
            .iter()
            .map(|&v| f16::from_bits(v).to_f32())
            .collect();
        let mut x = self.patch.run(&patch);
        self.position(&mut x, rows, cols);
        let d = h / self.heads;
        let angles: Vec<_> = (0..n)
            .flat_map(|i| {
                let (r, c) = coordinates(i, cols, merge);
                (0..d / 2).map(move |k| {
                    let a = if k < d / 4 { r } else { c };
                    (a as f32 * 10000f32.powf(-2. * (k % (d / 4)) as f32 / (d / 2) as f32))
                        .sin_cos()
                })
            })
            .collect();
        for block in &self.blocks {
            check()?;
            let mut qkv = block.qkv.run(&block.norm1.apply(&x, fp16));
            qkv.par_chunks_exact_mut(3 * h)
                .enumerate()
                .for_each(|(i, row)| {
                    for v in &mut *row {
                        *v = fp16(*v);
                    }
                    let freq = &angles[i * d / 2..(i + 1) * d / 2];
                    for head in row[..2 * h].chunks_exact_mut(d) {
                        let (a, b) = head.split_at_mut(d / 2);
                        for ((x, y), &(sin, cos)) in a.iter_mut().zip(b).zip(freq) {
                            (*x, *y) = (fp16(*x * cos - *y * sin), fp16(*y * cos + *x * sin));
                        }
                    }
                });
            let context = attention(&qkv, self.heads, h, fp16, false);
            drop(qkv);
            for (v, y) in x.iter_mut().zip(block.output.run(&context)) {
                *v += y;
            }
            drop(context);
            let mut mlp = block.up.run(&block.norm2.apply(&x, fp16));
            gelu(&mut mlp, fp16);
            for (v, y) in x.iter_mut().zip(block.down.run(&mlp)) {
                *v += y;
            }
        }
        let mut merged = self.up.run(&self.norm.apply(&x, fp16));
        gelu(&mut merged, fp16);
        let out: Vec<_> = self
            .down
            .run(&merged)
            .into_iter()
            .map(f16::from_f32)
            .collect();
        ensure!(
            out.iter().all(|x| x.is_finite()),
            "nonfinite CPU vision embedding"
        );
        Ok(out.into_iter().map(f16::to_bits).collect())
    }
}
