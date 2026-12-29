//! MiMo-ViT: grouped attention over alternating row and column windows.
use super::*;
use crate::mimo::vision::{Config, Grid, Layout};

pub struct Mimo {
    cfg: Config,
    max_tokens: usize,
    patch: Linear,
    blocks: Vec<Block>,
    norm: Norm,
    up: Linear,
    down: Linear,
}

struct Block {
    pre: Vec<f32>,
    post: Vec<f32>,
    qkv: Linear,
    out: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
    sinks: Option<Vec<f32>>,
    axis: i8,
}

impl Mimo {
    pub fn load(w: &WeightArchive, layout: &Layout) -> Result<Self> {
        let c = &layout.config;
        let (h, q, kv, inner, m) = (
            c.hidden_size,
            c.query_width(),
            c.kv_width(),
            c.intermediate_size,
            c.merged_width(),
        );
        let mut blocks = Vec::with_capacity(c.depth);
        for (i, &axis) in c.vit_window_attn_types.iter().enumerate() {
            let base = format!("visual.blocks.{i}");
            let linear = |part: &str, input, output| {
                Linear::load(w, &format!("{base}.{part}"), input, output, true)
            };
            blocks.push(Block {
                pre: read(w, &format!("{base}.norm1.weight"))?,
                post: read(w, &format!("{base}.norm2.weight"))?,
                qkv: linear("attn.qkv", h, q + 2 * kv)?,
                out: linear("attn.proj", q, h)?,
                gate: linear("mlp.gate_proj", h, inner)?,
                up: linear("mlp.up_proj", h, inner)?,
                down: linear("mlp.down_proj", inner, h)?,
                sinks: (axis >= 0 && c.use_sink)
                    .then(|| read(w, &format!("{base}.attn.sinks")))
                    .transpose()?,
                axis,
            });
        }
        Ok(Self {
            cfg: c.clone(),
            max_tokens: layout.processor.max_tokens(),
            patch: Linear::load(w, "visual.patch_embed.proj", c.patch_values(), h, false)?,
            blocks,
            norm: Norm {
                weight: read(w, "visual.merger.ln_q.weight")?,
                bias: vec![0.; h],
                eps: 1e-6,
            },
            up: Linear::load(w, "visual.merger.mlp.0", m, m, false)?,
            down: Linear::load(w, "visual.merger.mlp.2", m, c.out_hidden_size, false)?,
        })
    }
}

fn reorder(x: &[f32], order: &[i32], width: usize) -> Vec<f32> {
    let mut out = vec![0.; x.len()];
    out.par_chunks_exact_mut(width)
        .zip(order)
        .for_each(|(row, &id)| {
            let at = id as usize * width;
            row.copy_from_slice(&x[at..at + width]);
        });
    out
}

// The first real key receives the sink bias only if it lies inside the window.
fn grouped_attention(
    qkv: &[f32],
    heads: usize,
    kv_heads: usize,
    radius: usize,
    sinks: Option<&[f32]>,
) -> Vec<f32> {
    const D: usize = 64;
    const TILE: usize = 128;
    let (q, kv) = (heads * D, kv_heads * D);
    let stride = q + 2 * kv;
    let rows = qkv.len() / stride;
    let mut output = vec![0.; rows * q];
    output
        .par_chunks_mut(TILE * q)
        .enumerate()
        .for_each(|(tile, out)| {
            let i0 = tile * TILE;
            let n = out.len() / q;
            let start = i0.saturating_sub(radius);
            let end = rows.min(i0 + n + radius);
            let count = end - start;
            let mut query = vec![0.; n * D];
            let mut key = vec![0.; count * D];
            let mut value = vec![0.; count * D];
            let mut scores = vec![0.; n * count];
            let mut result = vec![0.; n * D];
            for head in 0..heads {
                let groups = heads / kv_heads;
                if head.is_multiple_of(groups) {
                    for (j, (k, v)) in key
                        .chunks_exact_mut(D)
                        .zip(value.chunks_exact_mut(D))
                        .enumerate()
                    {
                        let at = (start + j) * stride + q + head / groups * D;
                        k.copy_from_slice(&qkv[at..at + D]);
                        v.copy_from_slice(&qkv[at + kv..at + kv + D]);
                    }
                }
                for (i, x) in query.chunks_exact_mut(D).enumerate() {
                    let at = (i0 + i) * stride + head * D;
                    x.copy_from_slice(&qkv[at..at + D]);
                }
                product(&query, &key, &mut scores, D, count, true);
                for (i, row) in scores.chunks_exact_mut(count).enumerate() {
                    let query_row = i0 + i;
                    let low = query_row.saturating_sub(radius) - start;
                    let high = end.min(query_row + radius + 1) - start;
                    row[..low].fill(0.);
                    row[high..].fill(0.);
                    let visible = &mut row[low..high];
                    for x in &mut *visible {
                        *x /= 8.;
                    }
                    if start + low == 0
                        && let Some(s) = sinks
                    {
                        visible[0] += s[head];
                    }
                    let max = visible.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.;
                    for x in &mut *visible {
                        *x = (*x - max).exp();
                        sum += *x;
                    }
                    for x in visible {
                        *x /= sum;
                    }
                }
                product(&scores, &value, &mut result, count, D, false);
                for (row, v) in out.chunks_exact_mut(q).zip(result.chunks_exact(D)) {
                    for (y, &x) in row[head * D..][..D].iter_mut().zip(v) {
                        *y = fp16(x);
                    }
                }
            }
        });
    output
}

impl Tower for Mimo {
    fn project(&self, image: &ImageInput) -> Result<Vec<u16>> {
        self.project_checked(image, &|| Ok(()))
    }

    fn project_checked(
        &self,
        image: &ImageInput,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Vec<u16>> {
        let c = &self.cfg;
        let grid = Grid::new(image.patch_rows, image.patch_cols, c.spatial_merge_size)?;
        let rows = grid.row_positions.len();
        ensure!(
            rows / 4 == image.tokens
                && image.tokens <= self.max_tokens
                && image.patches.len() == rows * c.patch_values(),
            "invalid MiMo image geometry"
        );
        let (h, q, kv) = (c.hidden_size, c.query_width(), c.kv_width());
        let pixels = image
            .patches
            .iter()
            .map(|&v| f16::from_bits(v).to_f32())
            .collect::<Vec<_>>();
        let mut x = self.patch.run(&pixels);
        let mut columns = false;
        let angles: Vec<_> = (0..image.patch_rows.max(image.patch_cols))
            .map(|p| {
                std::array::from_fn::<_, 16, _>(|i| {
                    (p as f32 * 10000f32.powf(-(i as f32) / 16.)).sin_cos()
                })
            })
            .collect();
        for (i, b) in self.blocks.iter().enumerate() {
            check()?;
            let next = b.axis == 1;
            if next != columns {
                x = reorder(
                    &x,
                    if next {
                        &grid.to_columns
                    } else {
                        &grid.to_rows
                    },
                    h,
                );
                columns = next;
            }
            let mut qkv = b.qkv.run(&glm::normalized(&x, &b.pre, c.rms_norm_eps));
            qkv.par_chunks_exact_mut(q + 2 * kv)
                .enumerate()
                .for_each(|(i, row)| {
                    let pos = grid.row_positions[if columns {
                        grid.to_columns[i] as usize
                    } else {
                        i
                    }];
                    for v in &mut *row {
                        *v = fp16(*v);
                    }
                    for head in row[..q + kv].chunks_exact_mut(64) {
                        let (lo, hi) = head.split_at_mut(32);
                        for (j, (a, b)) in lo.iter_mut().zip(hi).enumerate() {
                            let (sin, cos) = angles[pos[j / 16] as usize][j % 16];
                            (*a, *b) = (fp16(*a * cos - *b * sin), fp16(*b * cos + *a * sin));
                        }
                    }
                });
            let radius = if b.axis < 0 {
                rows
            } else {
                c.visual_token_window_size
            };
            let context = grouped_attention(
                &qkv,
                c.num_heads,
                c.num_key_value_heads,
                radius,
                b.sinks.as_deref(),
            );
            drop(qkv);
            for (v, y) in x.iter_mut().zip(b.out.run(&context)) {
                *v += y;
            }
            let norm = glm::normalized(&x, &b.post, c.rms_norm_eps);
            let mut gate = b.gate.run(&norm);
            let up = b.up.run(&norm);
            let scale = if i + 1 == c.depth { 16. } else { 1. };
            gate.par_iter_mut()
                .zip(up.par_iter())
                .for_each(|(value, &up)| {
                    let (g, u) = if scale == 1. {
                        (fp16(*value), fp16(up))
                    } else {
                        (*value, up)
                    };
                    *value = fp16((g / (1. + (-g).exp())) * (u / scale));
                });
            for (v, y) in x.iter_mut().zip(b.down.run(&gate)) {
                *v += y * scale;
            }
        }
        if columns {
            x = reorder(&x, &grid.to_rows, h);
        }
        let mut y = self.up.run(&self.norm.apply(&x, fp16));
        for v in &mut y {
            let a = fp16(*v);
            *v = fp16(0.5 * a * (1. + libm::erff(a * std::f32::consts::FRAC_1_SQRT_2)));
        }
        let output = self
            .down
            .run(&y)
            .into_iter()
            .map(f16::from_f32)
            .collect::<Vec<_>>();
        ensure!(
            output.iter().all(|x| x.is_finite()),
            "nonfinite MiMo CPU image embedding"
        );
        Ok(output.into_iter().map(f16::to_bits).collect())
    }
}
