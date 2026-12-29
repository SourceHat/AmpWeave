//! Mistral 5 Nano's embedded Pixtral tower. Load one projection at a time
//! so idle text replicas do not pin a second copy of the encoder in RAM.
use super::*;
use crate::gguf::{Archive, WeightType};
use base64::{Engine, engine::general_purpose::STANDARD};
use image::{ImageFormat, ImageReader};
use std::io::Cursor;

pub const IMAGE: u32 = 10;
pub const BREAK: u32 = 12;
pub const END: u32 = 13;
const PATCH: usize = 14;
const UNIT: usize = PATCH * 2;
const MAX_SIDE: usize = 1540;
const DIM: usize = 2048;
const HEADS: usize = 16;
const FF: usize = 6144;
const OUT: usize = 3072;
const DEPTH: usize = 30;
const PATCH_IN: usize = 3 * PATCH * PATCH;

pub fn append_tokens(ids: &mut Vec<u32>, image: &ImageInput) {
    let rows = image.patch_rows / 2;
    for row in 0..rows {
        ids.extend(std::iter::repeat_n(IMAGE, image.patch_cols / 2));
        ids.push(if row + 1 == rows { END } else { BREAK });
    }
}

pub fn inlined(url: &str, remaining: usize) -> Result<ImageInput> {
    let (mime, data) = url
        .split_once(";base64,")
        .context("expected inline image")?;
    let format = match mime {
        "data:image/png" => ImageFormat::Png,
        "data:image/jpeg" => ImageFormat::Jpeg,
        _ => anyhow::bail!("expected inline PNG or JPEG"),
    };
    let bytes = STANDARD.decode(data)?;
    let reader = || ImageReader::with_format(Cursor::new(&bytes), format);
    let (w, h) = reader().into_dimensions()?;
    ensure!(
        w > 0 && h > 0 && w <= 32768 && h <= 32768 && u64::from(w) * u64::from(h) <= 32 << 20,
        "invalid Mistral image dimensions"
    );
    let scale = (MAX_SIDE as f64 / w.max(h) as f64).min(1.);
    let units = |n: u32| {
        (((n as f64 * scale).round() as usize + UNIT / 2) / UNIT).clamp(1, MAX_SIDE / UNIT)
    };
    let (rows, cols) = (units(h), units(w));
    let tokens = rows * (cols + 1);
    ensure!(
        tokens <= remaining,
        "Mistral image exceeds the remaining token budget"
    );
    let rgb = reader().decode()?.into_rgb8();
    let axis = |n: u32, target: usize| {
        (0..target)
            .map(|i| {
                let x =
                    ((i as f64 + 0.5) * n as f64 / target as f64 - 0.5).clamp(0., (n - 1) as f64);
                (x as u32, (x as u32 + 1).min(n - 1), x.fract() as f32)
            })
            .collect::<Vec<_>>()
    };
    let ys = axis(h, rows * UNIT);
    let xs = axis(w, cols * UNIT);
    let mean = [0.48145466, 0.4578275, 0.40821073];
    let std = [0.26862954, 0.2613026, 0.2757771];
    let mut patches = Vec::with_capacity(rows * cols * 4 * PATCH_IN);
    for py in ys.chunks_exact(PATCH) {
        for px in xs.chunks_exact(PATCH) {
            for c in 0..3 {
                for &(y0, y1, dy) in py {
                    for &(x0, x1, dx) in px {
                        let pixel = |x, y| rgb.get_pixel(x, y)[c] as f32;
                        let line = |y| (1. - dx) * pixel(x0, y) + dx * pixel(x1, y);
                        let value = ((1. - dy) * line(y0) + dy * line(y1)) / 255.;
                        patches.push(f16::from_f32((value - mean[c]) / std[c]).to_bits());
                    }
                }
            }
        }
    }
    Ok(ImageInput {
        patches,
        embeddings: None,
        patch_rows: rows * 2,
        patch_cols: cols * 2,
        first_token: 0,
        tokens,
        digest: crate::sha_bytes(&bytes),
    })
}

pub struct Pixtral {
    archive: Archive,
}

fn rotate(qkv: &mut [f32], cols: usize) {
    const HEAD: usize = DIM / HEADS;
    const AXIS: usize = HEAD / 4;
    qkv.par_chunks_exact_mut(3 * DIM)
        .enumerate()
        .for_each(|(i, row)| {
            for j in 0..HEAD / 2 {
                let coord = if j < AXIS { i / cols } else { i % cols };
                let frequency = 2 * (j % AXIS) + j / AXIS;
                let rad = coord as f32 * 10000_f32.powf(-2. * frequency as f32 / HEAD as f32);
                let (s, c) = rad.sin_cos();
                for head in row[..2 * DIM].chunks_exact_mut(HEAD) {
                    let (a, b) = (head[2 * j], head[2 * j + 1]);
                    head[2 * j] = a * c - b * s;
                    head[2 * j + 1] = a * s + b * c;
                }
            }
        });
}

impl Tower for Pixtral {
    fn project(&self, image: &ImageInput) -> Result<Vec<u16>> {
        self.project_checked(image, &|| Ok(()))
    }

    fn project_checked(
        &self,
        image: &ImageInput,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Vec<u16>> {
        let (h, w) = (image.patch_rows, image.patch_cols);
        ensure!(
            (2..=MAX_SIDE / PATCH).contains(&h)
                && (2..=MAX_SIDE / PATCH).contains(&w)
                && h % 2 == 0
                && w % 2 == 0
                && image.patches.len() == h * w * PATCH_IN
                && image.tokens == h / 2 * (w / 2 + 1),
            "invalid Pixtral patch grid"
        );
        let patches = image
            .patches
            .iter()
            .map(|&x| f16::from_bits(x).to_f32())
            .collect::<Vec<_>>();
        let mut x = self.norm("ln_pre", &self.linear("patch_conv", &patches)?)?;
        drop(patches);
        for i in 0..DEPTH {
            check()?;
            let key = |s: &str| format!("blk.{i}.{s}");
            let a = self.norm(&key("attn_norm"), &x)?;
            let mut qkv = vec![0.; h * w * 3 * DIM];
            for (j, n) in ["attn_q", "attn_k", "attn_v"].iter().enumerate() {
                let part = self.linear(&key(n), &a)?;
                for (dst, src) in qkv.chunks_exact_mut(3 * DIM).zip(part.chunks_exact(DIM)) {
                    dst[j * DIM..(j + 1) * DIM].copy_from_slice(src);
                }
            }
            drop(a);
            rotate(&mut qkv, w);
            let y = attention(&qkv, HEADS, DIM, std::convert::identity, false);
            drop(qkv);
            for (v, delta) in x.iter_mut().zip(self.linear(&key("attn_out"), &y)?) {
                *v += delta;
            }
            drop(y);
            let a = self.norm(&key("ffn_norm"), &x)?;
            let mut g = self.linear(&key("ffn_gate"), &a)?;
            let up = self.linear(&key("ffn_up"), &a)?;
            g.par_iter_mut()
                .zip(up)
                .for_each(|(v, u)| *v = *v / (1. + (-*v).exp()) * u);
            for (v, delta) in x.iter_mut().zip(self.linear(&key("ffn_down"), &g)?) {
                *v += delta;
            }
        }
        let features = self.norm("pre_proj_norm", &x)?;
        // Each merger input is channel-major [C, 2, 2], in raster order.
        x.par_chunks_exact_mut(4 * DIM)
            .enumerate()
            .for_each(|(i, row)| {
                let at = (i / (w / 2) * 2 * w + i % (w / 2) * 2) * DIM;
                for (c, block) in row.chunks_exact_mut(4).enumerate() {
                    for (dst, delta) in block.iter_mut().zip([0, 1, w, w + 1]) {
                        *dst = features[at + delta * DIM + c];
                    }
                }
            });
        let merged = self.linear("patch_merger", &x)?;
        let mut projected = self.linear("proj.0", &merged)?;
        gelu(&mut projected, std::convert::identity);
        let y = self.linear("proj.2", &projected)?;
        ensure!(
            y.iter().all(|v| v.is_finite()),
            "non-finite Mistral vision projection"
        );
        Ok(y.into_iter().map(|x| bf16::from_f32(x).to_bits()).collect())
    }
}

impl Pixtral {
    pub fn load(model: &Archive, hidden: usize) -> Result<Self> {
        let archive = model.mistral5_vision()?;
        ensure!(hidden == OUT, "unexpected Mistral 5 projection width");
        for (key, value) in [
            ("embedding_length", DIM),
            ("feed_forward_length", FF),
            ("block_count", DEPTH),
            ("attention.head_count", HEADS),
            ("patch_size", PATCH),
            ("spatial_merge_size", 2),
            ("image_size", MAX_SIDE),
            ("projection_dim", OUT),
            ("gelu_tanh", 1),
            ("use_img_breaks", 1),
        ] {
            ensure!(
                archive.unsigned(&format!("mistral5.vision.{key}"))? == Some(value as u32),
                "unsupported Mistral vision {key}"
            );
        }
        ensure!(
            archive.float("mistral5.vision.rope_theta")? == Some(10000.)
                && archive.float("mistral5.vision.norm_eps")? == Some(1e-5),
            "unsupported Mistral vision normalization or rotation"
        );
        let check = |name: &str, shape: &[usize], ty: WeightType| -> Result<()> {
            let t = archive
                .tensors()
                .get(&format!("v.{name}.weight"))
                .with_context(|| format!("missing vision parameter {name}"))?;
            ensure!(
                t.ty == ty
                    && t.dimensions
                        .iter()
                        .copied()
                        .eq(shape.iter().map(|&n| n as u64)),
                "incompatible vision parameter {name}"
            );
            Ok(())
        };
        use WeightType::{Bf16, F32};
        check("patch_conv", &[PATCH_IN, DIM], F32)?;
        check("ln_pre", &[DIM], F32)?;
        check("pre_proj_norm", &[DIM], F32)?;
        for i in 0..DEPTH {
            for n in ["attn_norm", "ffn_norm"] {
                check(&format!("blk.{i}.{n}"), &[DIM], F32)?;
            }
            for n in ["attn_q", "attn_k", "attn_v", "attn_out"] {
                check(&format!("blk.{i}.{n}"), &[DIM, DIM], Bf16)?;
            }
            for n in ["ffn_gate", "ffn_up"] {
                check(&format!("blk.{i}.{n}"), &[DIM, FF], Bf16)?;
            }
            check(&format!("blk.{i}.ffn_down"), &[FF, DIM], Bf16)?;
        }
        check("patch_merger", &[DIM * 4, DIM], Bf16)?;
        check("proj.0", &[DIM, OUT], Bf16)?;
        check("proj.2", &[OUT, OUT], Bf16)?;
        ensure!(
            !["v.proj.0.bias", "v.proj.2.bias"]
                .iter()
                .any(|n| archive.tensors().contains_key(*n)),
            "unsupported biased Mistral vision projection"
        );
        Ok(Self { archive })
    }

    fn weights(&self, name: &str) -> Result<Vec<f32>> {
        let key = format!("v.{name}.weight");
        let t = self
            .archive
            .tensors()
            .get(&key)
            .context("missing vision weights")?;
        let mut bytes = vec![0; t.bytes.try_into()?];
        self.archive.read_range(&key, 0, &mut bytes)?;
        Ok(match t.ty {
            WeightType::F32 => bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect(),
            WeightType::Bf16 => bytes
                .chunks_exact(2)
                .map(|b| bf16::from_le_bytes(b.try_into().unwrap()).to_f32())
                .collect(),
            _ => anyhow::bail!("unsupported Mistral vision weight"),
        })
    }

    fn linear(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        let weights = self.weights(name)?;
        let dims = &self.archive.tensors()[&format!("v.{name}.weight")].dimensions;
        let (input, output) = (dims[0] as usize, dims[1] as usize);
        Ok(Linear {
            weights,
            bias: vec![0.; output],
            input,
            output,
        }
        .run(x))
    }

    fn norm(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        let gain = self.weights(name)?;
        let mut y = x.to_vec();
        y.par_chunks_exact_mut(DIM).for_each(|row| {
            let inv = (row.iter().map(|v| v * v).sum::<f32>() / DIM as f32 + 1e-5)
                .sqrt()
                .recip();
            for (v, g) in row.iter_mut().zip(&gain) {
                *v *= inv * g;
            }
        });
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_separators_count_against_context() -> Result<()> {
        let mut png = Cursor::new(Vec::new());
        image::RgbImage::new(84, 56).write_to(&mut png, ImageFormat::Png)?;
        let url = format!(
            "data:image/png;base64,{}",
            STANDARD.encode(png.into_inner())
        );
        assert!(inlined(&url, 7).is_err());
        let image = inlined(&url, 8)?;
        let mut ids = vec![];
        append_tokens(&mut ids, &image);
        assert_eq!(ids, [10, 10, 10, 12, 10, 10, 10, 13]);
        assert_eq!(image.tokens, ids.len());
        Ok(())
    }

    #[test]
    #[ignore = "requires the Nano Balanced GGUF and a reference projector output"]
    fn compare_nano_projection() -> Result<()> {
        let model = Archive::open(std::path::Path::new(&std::env::var(
            "AMPWEAVE_MISTRAL5_MODEL",
        )?))?;
        let png = std::fs::read(std::env::var("AMPWEAVE_MISTRAL5_IMAGE")?)?;
        let reference = std::fs::read(std::env::var("AMPWEAVE_MISTRAL5_REFERENCE")?)?;
        let mut images = [inlined(
            &format!("data:image/png;base64,{}", STANDARD.encode(png)),
            4096,
        )?];
        let encoder = Encoder::new(Pixtral::load(&model, OUT)?, 4)?;
        let chat = crate::chat::ChatTokenizer::load_mistral5_gguf(&model)?
            .with_mistral5_vision(encoder)?;
        chat.cpu_vision.as_ref().unwrap().encode(&mut images)?;
        let output = images[0].embeddings.as_ref().unwrap();
        assert_eq!(output.len() * 4, reference.len());
        let mut minimum = 1_f64;
        for (a, b) in output
            .chunks_exact(OUT)
            .zip(reference.chunks_exact(4 * OUT))
        {
            let (mut aa, mut ab, mut bb) = (0., 0., 0.);
            for (&v, r) in a.iter().zip(b.chunks_exact(4)) {
                let x = bf16::from_bits(v).to_f32() as f64;
                let y = f32::from_le_bytes(r.try_into()?) as f64;
                aa += x * x;
                ab += x * y;
                bb += y * y;
            }
            let cosine = ab / (aa * bb).sqrt();
            assert!(cosine > 0.99, "projection cosine {cosine}");
            minimum = minimum.min(cosine);
        }
        eprintln!("rows={} minimum cosine={minimum}", output.len() / OUT);
        Ok(())
    }
}
