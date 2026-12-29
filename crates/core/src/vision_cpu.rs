//! Bounded host vision. Only the merged token embeddings cross to the decoder.
use crate::{
    ampweave::vision::ImageInput,
    model::{Dtype, WeightArchive},
};
use anyhow::{Context, Result, ensure};
use half::{bf16, f16};
use rayon::prelude::*;
use std::sync::Mutex;

pub mod deepseek;
mod glm;
pub mod mistral5;
pub use glm::Glm;
mod mimo;
pub use mimo::Mimo;
mod inkling;
pub use inkling::Inkling;
mod qwen;
pub use qwen::Qwen;

pub trait Tower: Send + Sync {
    fn project(&self, image: &ImageInput) -> Result<Vec<u16>>;

    /// Built-in towers poll between layers; external implementations may
    /// still implement just `project` and cancel between images.
    fn project_checked(
        &self,
        image: &ImageInput,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Vec<u16>> {
        check()?;
        self.project(image)
    }
}

pub struct Encoder {
    tower: Box<dyn Tower>,
    pool: rayon::ThreadPool,
    // Limit peak scratch across simultaneous requests, independently of HTTP intake.
    gate: Mutex<()>,
}

impl Encoder {
    pub fn new(tower: impl Tower + 'static, threads: usize) -> Result<Self> {
        ensure!(
            (1..=64).contains(&threads),
            "vision threads must be between 1 and 64"
        );
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("vision-{i}"))
            .build()?;
        Ok(Self {
            tower: Box::new(tower),
            pool,
            gate: Mutex::new(()),
        })
    }

    pub fn encode(&self, images: &mut [ImageInput]) -> Result<()> {
        self.encode_checked(images, &|| Ok(()))
    }

    pub fn encode_checked(
        &self,
        images: &mut [ImageInput],
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        check()?;
        let _guard = self
            .gate
            .lock()
            // The mutex only limits scratch use, it protects no mutable state.
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for image in images {
            check()?;
            image.embeddings = Some(
                self.pool
                    .install(|| self.tower.project_checked(image, check))?,
            );
            image.patches = Vec::new();
        }
        Ok(())
    }
}

fn read(w: &WeightArchive, name: &str) -> Result<Vec<f32>> {
    let values = match w.tensor(name)?.dtype {
        Dtype::F16 => w
            .read_u16(name)?
            .into_iter()
            .map(|v| f16::from_bits(v).to_f32())
            .collect(),
        Dtype::Bf16 => w
            .read_u16(name)?
            .into_iter()
            .map(|v| bf16::from_bits(v).to_f32())
            .collect(),
        Dtype::F32 => w
            .read(name)?
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect(),
        _ => anyhow::bail!("CPU vision needs a dense tensor: {name}"),
    };
    Ok(values)
}

#[inline]
fn fp16(x: f32) -> f32 {
    f16::from_f32(x).to_f32()
}
#[inline]
fn bf(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

struct Linear {
    weights: Vec<f32>,
    bias: Vec<f32>,
    input: usize,
    output: usize,
}

impl Linear {
    fn load(
        w: &WeightArchive,
        name: &str,
        input: usize,
        output: usize,
        bias: bool,
    ) -> Result<Self> {
        let weights = read(w, &format!("{name}.weight"))?;
        let bias = if bias {
            read(w, &format!("{name}.bias"))?
        } else {
            vec![0.; output]
        };
        ensure!(
            weights.len() == input * output && bias.len() == output,
            "invalid visual projection {name}"
        );
        Ok(Self {
            weights,
            bias,
            input,
            output,
        })
    }

    fn load_visual(
        w: &WeightArchive,
        name: &str,
        input: usize,
        output: usize,
        bias: bool,
        reconstruct: &mut impl FnMut(&str, usize, usize) -> Result<Vec<u16>>,
    ) -> Result<Self> {
        if !w.tensors.contains_key(&format!("{name}.trellis")) {
            return Linear::load(w, name, input, output, bias);
        }
        // EXL3 emits [input,output]. Repack once to match dense [output,input].
        let raw = reconstruct(name, input, output)?;
        ensure!(
            raw.len() == input * output,
            "short visual projection {name}"
        );
        let mut weights = vec![0.; raw.len()];
        for (i, row) in raw.chunks_exact(output).enumerate() {
            for (j, &v) in row.iter().enumerate() {
                weights[j * input + i] = f16::from_bits(v).to_f32();
            }
        }
        let bias = if bias {
            read(w, &format!("{name}.bias"))?
        } else {
            vec![0.; output]
        };
        ensure!(bias.len() == output, "wrong visual bias width");
        Ok(Linear {
            weights,
            bias,
            input,
            output,
        })
    }

    fn run(&self, x: &[f32]) -> Vec<f32> {
        let k = self.input;
        let n = self.output;
        assert!(x.len().is_multiple_of(k));
        let rows = x.len() / k;
        let mut out = vec![0.; rows * n];
        let chunk = rows.div_ceil(rayon::current_num_threads()).clamp(32, 256);
        out.par_chunks_mut(chunk * n)
            .zip(x.par_chunks(chunk * k))
            .for_each(|(y, part)| {
                product(part, &self.weights, y, k, n, true);
                for row in y.chunks_exact_mut(n) {
                    for (v, b) in row.iter_mut().zip(&self.bias) {
                        *v += b;
                    }
                }
            });
        out
    }
}

// All matrices are contiguous. B is either [N,K] (projection) or [K,N].
fn product(a: &[f32], b: &[f32], c: &mut [f32], k: usize, n: usize, transposed: bool) {
    assert!(k != 0 && n != 0 && a.len().is_multiple_of(k));
    let m = a.len() / k;
    assert_eq!(b.len(), k.checked_mul(n).unwrap());
    assert_eq!(c.len(), m.checked_mul(n).unwrap());
    let (rs, cs) = if transposed {
        (1, k as isize)
    } else {
        (n as isize, 1)
    };
    // SAFETY: lengths above cover the full products with these strides; c is exclusive.
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.,
            a.as_ptr(),
            k as isize,
            1,
            b.as_ptr(),
            rs,
            cs,
            0.,
            c.as_mut_ptr(),
            n as isize,
            1,
        );
    }
}

struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
    eps: f32,
}
impl Norm {
    fn load(w: &WeightArchive, name: &str, size: usize, eps: f32) -> Result<Self> {
        let weight = read(w, &format!("{name}.weight"))?;
        let bias = read(w, &format!("{name}.bias"))?;
        ensure!(
            weight.len() == size && bias.len() == size,
            "invalid visual norm {name}"
        );
        Ok(Self { weight, bias, eps })
    }

    fn apply(&self, x: &[f32], cast: fn(f32) -> f32) -> Vec<f32> {
        let width = self.weight.len();
        let mut y = x.to_vec();
        y.par_chunks_exact_mut(width).for_each(|row| {
            let mean = row.iter().sum::<f32>() / width as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / width as f32;
            let scale = (var + self.eps).sqrt().recip();
            for ((y, w), b) in row.iter_mut().zip(&self.weight).zip(&self.bias) {
                *y = cast((*y - mean) * scale * w + b);
            }
        });
        y
    }
}

fn gelu(values: &mut [f32], cast: fn(f32) -> f32) {
    values.par_chunks_mut(4096).for_each(|chunk| {
        for x in chunk {
            let v = cast(*x);
            *x = cast(0.5 * v * (1. + (0.797_884_6 * (v + 0.044715 * v * v * v)).tanh()));
        }
    });
}

fn coordinates(i: usize, cols: usize, merge: usize) -> (usize, usize) {
    let block = i / (merge * merge);
    (
        block / (cols / merge) * merge + i / merge % merge,
        block % (cols / merge) * merge + i % merge,
    )
}

// Keep one query tile per worker instead of materializing the attention matrix.
fn attention(
    qkv: &[f32],
    heads: usize,
    width: usize,
    cast: fn(f32) -> f32,
    bf16_scores: bool,
) -> Vec<f32> {
    let d = width / heads;
    let rows = qkv.len() / (width * 3);
    let scale = (d as f32).sqrt().recip();
    let mut by_head = vec![0.; rows * width];
    by_head
        .par_chunks_mut(rows * d)
        .enumerate()
        .for_each(|(head, out)| {
            let gather = |p| {
                let mut plane = Vec::with_capacity(rows * d);
                let index = width * p + head * d;
                for row in qkv.chunks_exact(width * 3) {
                    plane.extend_from_slice(&row[index..index + d]);
                }
                plane
            };
            let (q, k, v) = (gather(0), gather(1), gather(2));
            let mut scores = vec![0.; 128.min(rows) * rows];
            for (query, dest) in q.chunks(128 * d).zip(out.chunks_mut(128 * d)) {
                let tile = &mut scores[..query.len() / d * rows];
                product(query, &k, tile, d, rows, true);
                for r in tile.chunks_exact_mut(rows) {
                    if bf16_scores {
                        for s in &mut *r {
                            *s = bf(*s * scale);
                        }
                    }
                    let max = r.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.;
                    for s in &mut *r {
                        *s = ((*s - max) * if bf16_scores { 1. } else { scale }).exp();
                        sum += *s;
                    }
                    for s in r {
                        *s = if bf16_scores { bf(*s / sum) } else { *s / sum };
                    }
                }
                product(tile, &v, dest, rows, d, false);
            }
        });
    let mut out = vec![0.; rows * width];
    out.par_chunks_mut(width).enumerate().for_each(|(i, row)| {
        for (head, chunk) in row.chunks_mut(d).enumerate() {
            let start = (head * rows + i) * d;
            for (y, &v) in chunk.iter_mut().zip(&by_head[start..start + d]) {
                *y = cast(v);
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiled_attention_matches_scalar_reference_across_tile_boundary() {
        // Distinct heads, non-square strides and a short final query tile.
        let (rows, heads, d) = (131, 3, 4);
        let width = heads * d;
        let qkv: Vec<_> = (0..rows * 3 * width)
            .map(|i| ((i * 67 + i / 7) % 97) as f32 / 32. - 1.5)
            .collect();
        for rounded in [false, true] {
            let cast = |x| x;
            let actual = attention(&qkv, heads, width, cast, rounded);
            let round = |x| if rounded { bf(x) } else { x };
            let at =
                |r: usize, p: usize, h: usize, j: usize| qkv[r * 3 * width + p * width + h * d + j];
            for i in 0..rows {
                for h in 0..heads {
                    let weights: Vec<_> = (0..rows)
                        .map(|k| {
                            let dot: f32 = (0..d).map(|j| at(i, 0, h, j) * at(k, 1, h, j)).sum();
                            f64::from(round(dot / (d as f32).sqrt())).exp()
                        })
                        .collect();
                    let sum: f64 = weights.iter().sum();
                    for j in 0..d {
                        let expected: f32 = weights
                            .iter()
                            .enumerate()
                            .map(|(k, p)| round((p / sum) as f32) * at(k, 2, h, j))
                            .sum();
                        let error = (actual[i * width + h * d + j] - expected).abs();
                        assert!(
                            error < if rounded { 0.0002 } else { 0.00001 },
                            "row {i}, head {h}, dim {j}: {error}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn projection_error_does_not_poison_the_next_request() -> Result<()> {
        struct Mock;
        impl Tower for Mock {
            fn project(&self, image: &ImageInput) -> Result<Vec<u16>> {
                ensure!(rayon::current_num_threads() == 2);
                ensure!(image.patches.len() == 1, "invalid mock patch");
                Ok(vec![image.patches[0] + 1])
            }
        }
        assert!(Encoder::new(Mock, 0).is_err());
        assert!(Encoder::new(Mock, 65).is_err());
        let encoder = Encoder::new(Mock, 2)?;
        let mut image = ImageInput {
            patches: Vec::new(),
            embeddings: None,
            patch_rows: 1,
            patch_cols: 1,
            first_token: 0,
            tokens: 1,
            digest: [1; 32],
        };
        assert!(encoder.encode(std::slice::from_mut(&mut image)).is_err());
        assert!(image.embeddings.is_none());
        image.patches.push(41);
        let mut pair = [image.clone(), image];
        pair[1].patches[0] = 7;
        encoder.encode(&mut pair)?;
        assert_eq!(pair[0].embeddings.as_deref(), Some(&[42][..]));
        assert_eq!(pair[1].embeddings.as_deref(), Some(&[8][..]));
        assert!(pair.iter().all(|image| image.patches.is_empty()));
        Ok(())
    }
}
