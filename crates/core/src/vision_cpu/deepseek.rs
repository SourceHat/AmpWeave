//! CPU image path for the DeepSeek V4.1 Flash 1214 vision tower.
use super::*;
use base64::{Engine, engine::general_purpose::STANDARD};
use image::{ImageFormat, ImageReader, Rgb, RgbImage, imageops};
use std::{io::Cursor, path::Path};

const PATCH: usize = 14;
const MERGE: usize = 3;
const WIDTH: usize = 1024;
const HEADS: usize = 16;
const INTERMEDIATE: usize = 2816;
const TEXT: usize = 5120;
const IMAGE_LIMIT: usize = 1024;
pub const IMAGE_ID: u32 = 129264;
pub const IMAGE_TAG: &str = "<｜deepseek_image｜>";

fn tokens(h: usize, w: usize) -> usize {
    h.div_ceil(MERGE) * (w.div_ceil(MERGE) + 1) + 2
}

// Grid dimensions are in ViT patches, before the 3x3 spatial merge.
fn grid(h: usize, w: usize) -> Result<(usize, usize)> {
    ensure!(
        h > 0 && w > 0 && h <= 32768 && w <= 32768 && h * w <= 32 * 1024 * 1024,
        "invalid DeepSeek image dimensions"
    );
    let scale = (295936. / (w * h) as f64).sqrt().max(1.);
    let h = ((h as f64 * scale) as usize).max(1);
    let w = ((w as f64 * scale) as usize).max(1);
    let (rows, cols) = (h.div_ceil(PATCH), w.div_ceil(PATCH));
    if tokens(rows, cols) <= IMAGE_LIMIT {
        return Ok((rows, cols));
    }
    let ratio = h as f64 / w as f64;
    let max_w = ((IMAGE_LIMIT - 2) as f64 / ratio + 0.25).sqrt() - 0.5;
    let max_h = max_w * ratio;
    if max_w < 1. {
        return Ok(((IMAGE_LIMIT - 2) / 2 * MERGE, MERGE));
    }
    if max_h < 1. {
        return Ok((MERGE, (IMAGE_LIMIT - 3) * MERGE));
    }
    let scale = (max_w.floor() / w as f64).min(max_h.floor() / h as f64) * MERGE as f64;
    let shape = ((h as f64 * scale) as usize, (w as f64 * scale) as usize);
    ensure!(
        shape.0 > 0 && shape.1 > 0 && tokens(shape.0, shape.1) <= IMAGE_LIMIT,
        "DeepSeek image exceeds grid budget"
    );
    Ok(shape)
}

pub fn inlined(uri: &str, remaining: usize) -> Result<ImageInput> {
    let (media, encoded) = uri
        .split_once(";base64,")
        .context("expected an inline image")?;
    let format = match media {
        "data:image/png" => ImageFormat::Png,
        "data:image/jpeg" => ImageFormat::Jpeg,
        _ => anyhow::bail!("expected an inline PNG or JPEG"),
    };
    let bytes = STANDARD.decode(encoded)?;
    let reader = || ImageReader::with_format(Cursor::new(&bytes), format);
    let (w, h) = reader().into_dimensions()?;
    let (rows, cols) = grid(h as usize, w as usize)?;
    let count = tokens(rows, cols);
    ensure!(
        count <= remaining,
        "request exceeds the DeepSeek image token budget"
    );
    let rgb = reader().decode()?.into_rgb8();
    let (width, height) = ((cols * PATCH) as u32, (rows * PATCH) as u32);
    let fit = (width as f64 / w as f64).min(height as f64 / h as f64);
    let rw = ((w as f64 * fit).round_ties_even() as u32).clamp(1, width);
    let rh = ((h as f64 * fit).round_ties_even() as u32).clamp(1, height);
    let mut padded = RgbImage::from_pixel(width, height, Rgb([127; 3]));
    imageops::replace(
        &mut padded,
        &imageops::resize(&rgb, rw, rh, imageops::FilterType::CatmullRom),
        ((width - rw) as f64 / 2.).round_ties_even() as i64,
        ((height - rh) as f64 / 2.).round_ties_even() as i64,
    );
    let mut patches = Vec::with_capacity(rows * cols * 3 * PATCH * PATCH);
    for y in 0..rows {
        for x in 0..cols {
            for c in 0..3 {
                for dy in 0..PATCH {
                    for dx in 0..PATCH {
                        let pixel =
                            padded.get_pixel((x * PATCH + dx) as u32, (y * PATCH + dy) as u32)[c];
                        patches.push(bf16::from_f32(pixel as f32 / 127.5 - 1.).to_bits());
                    }
                }
            }
        }
    }
    Ok(ImageInput {
        patches,
        embeddings: None,
        patch_rows: rows,
        patch_cols: cols,
        first_token: 0,
        tokens: count,
        digest: crate::sha_bytes(&bytes),
    })
}

struct Block {
    norm1: Vec<f32>,
    norm2: Vec<f32>,
    qkv: Linear,
    output: Linear,
    gate_up: Linear,
    down: Linear,
}

pub struct DeepSeek {
    patch: Linear,
    layers: Vec<Block>,
    norm: Vec<f32>,
    merge: Linear,
    projection: Linear,
    start: Vec<u16>,
    newline: Vec<u16>,
    end: Vec<u16>,
}

impl DeepSeek {
    pub fn load(target: &Path, source: &Path) -> Result<Self> {
        let config = |p: &Path| -> Result<serde_json::Value> {
            Ok(serde_json::from_slice(&std::fs::read(
                p.join("config.json"),
            )?)?)
        };
        let text = config(target)?;
        let tower = config(source)?;
        let v = &tower["vision_config"];
        ensure!(
            v == &text["vision_config"]
                && v["model_type"] == "deepseek_v41_vision"
                && v["num_hidden_layers"] == 32
                && v["hidden_size"] == WIDTH
                && v["num_attention_heads"] == HEADS
                && v["intermediate_size"] == INTERMEDIATE
                && v["patch_size"] == PATCH
                && v["downsample_ratio"] == MERGE
                && v["rope_theta"] == 10000
                && v["max_image_tokens"] == IMAGE_LIMIT
                && v["min_pixels"] == 295936
                && v["max_wh_ratio"].is_null()
                && [text, tower]
                    .iter()
                    .all(|c| c["text_config"]["hidden_size"] == TEXT
                        && c["image_token_id"] == IMAGE_ID),
            "expected matching DeepSeek 1214 text and vision configurations"
        );
        let w = WeightArchive::open(source)?;
        let vector = |name: &str, size| -> Result<Vec<f32>> {
            let data = read(&w, name)?;
            ensure!(
                data.len() == size,
                "unexpected DeepSeek vision vector {name}"
            );
            Ok(data)
        };
        let delimiter = |name| -> Result<Vec<u16>> {
            Ok(vector(name, TEXT)?
                .into_iter()
                .map(|x| bf16::from_f32(x).to_bits())
                .collect())
        };
        let mut layers = Vec::new();
        for i in 0..32 {
            let p = format!("vision.blocks.{i}");
            layers.push(Block {
                norm1: vector(&format!("{p}.norm1.weight"), WIDTH)?,
                norm2: vector(&format!("{p}.norm2.weight"), WIDTH)?,
                qkv: Linear::load(&w, &format!("{p}.attn.wqkv"), WIDTH, 3 * WIDTH, true)?,
                output: Linear::load(&w, &format!("{p}.attn.wo"), WIDTH, WIDTH, true)?,
                gate_up: Linear::load(&w, &format!("{p}.mlp.w1"), WIDTH, 2 * INTERMEDIATE, false)?,
                down: Linear::load(&w, &format!("{p}.mlp.w2"), INTERMEDIATE, WIDTH, false)?,
            });
        }
        Ok(Self {
            patch: Linear::load(
                &w,
                "vision.patch_embed.proj",
                3 * PATCH * PATCH,
                WIDTH,
                true,
            )?,
            layers,
            norm: vector("vision.norm.weight", WIDTH)?,
            merge: Linear::load(&w, "aligner.w1", MERGE * MERGE * WIDTH, TEXT, true)?,
            projection: Linear::load(&w, "aligner.w2", TEXT, TEXT, true)?,
            start: delimiter("image_start")?,
            newline: delimiter("image_newline")?,
            end: delimiter("image_end")?,
        })
    }
}

fn norm(x: &[f32], weight: &[f32]) -> Vec<f32> {
    let mut out = x.to_owned();
    out.par_chunks_exact_mut(WIDTH).for_each(|row| {
        let scale = (row.iter().map(|v| v * v).sum::<f32>() / WIDTH as f32 + 1e-6)
            .sqrt()
            .recip();
        for (value, w) in row.iter_mut().zip(weight) {
            *value = bf(*value * scale * w);
        }
    });
    out
}

const DIM: usize = WIDTH / HEADS;

fn rope(rows: usize, cols: usize) -> Vec<[(f32, f32); DIM / 2]> {
    (0..rows * cols)
        .map(|i| {
            std::array::from_fn(|j| {
                let pos = if j < DIM / 4 { i / cols } else { i % cols };
                let frequency = 10000.0f32.powf(-((j % (DIM / 4)) as f32) / (DIM / 4) as f32);
                (pos as f32 * frequency).sin_cos()
            })
        })
        .collect()
}

fn add(x: &mut [f32], delta: &[f32]) {
    x.par_iter_mut()
        .zip(delta)
        .for_each(|(v, d)| *v = bf(*v + bf(*d)));
}

fn unfold(x: &[f32], rows: usize, cols: usize, width: usize) -> Vec<f32> {
    let (r, c) = (rows.div_ceil(MERGE), cols.div_ceil(MERGE));
    let mut out = vec![0.; r * c * width * MERGE * MERGE];
    for y in 0..rows {
        for j in 0..cols {
            let block = (y / MERGE) * c + j / MERGE;
            let offset = (y % MERGE) * MERGE + j % MERGE;
            for ch in 0..width {
                out[(block * width + ch) * MERGE * MERGE + offset] = x[(y * cols + j) * width + ch];
            }
        }
    }
    out
}

impl Tower for DeepSeek {
    fn project(&self, image: &ImageInput) -> Result<Vec<u16>> {
        self.project_checked(image, &|| Ok(()))
    }

    fn project_checked(
        &self,
        image: &ImageInput,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Vec<u16>> {
        let (rows, cols) = (image.patch_rows, image.patch_cols);
        ensure!(
            rows > 0
                && cols > 0
                && rows <= 3 * IMAGE_LIMIT
                && cols <= 3 * IMAGE_LIMIT
                && image.tokens == tokens(rows, cols)
                && image.tokens <= IMAGE_LIMIT
                && image.patches.len() == rows * cols * 3 * PATCH * PATCH,
            "invalid DeepSeek patch geometry"
        );
        let pixels: Vec<_> = image
            .patches
            .iter()
            .map(|v| bf16::from_bits(*v).to_f32())
            .collect();
        let mut x = self.patch.run(&pixels);
        x.par_iter_mut().for_each(|v| *v = bf(*v));
        let trig = rope(rows, cols);
        for layer in &self.layers {
            check()?;
            let mut qkv = layer.qkv.run(&norm(&x, &layer.norm1));
            qkv.par_chunks_exact_mut(3 * WIDTH)
                .zip(&trig)
                .for_each(|(row, xy)| {
                    row.iter_mut().for_each(|v| *v = bf(*v));
                    for head in row[..2 * WIDTH].chunks_exact_mut(DIM) {
                        for (j, &(sin, cos)) in xy.iter().enumerate() {
                            let (a, b) = (head[j], head[j + DIM / 2]);
                            head[j] = bf(a * cos - b * sin);
                            head[j + DIM / 2] = bf(b * cos + a * sin);
                        }
                    }
                });
            let a = attention(&qkv, HEADS, WIDTH, bf, false);
            add(&mut x, &layer.output.run(&a));
            let pair = layer.gate_up.run(&norm(&x, &layer.norm2));
            let mut activated = vec![0.; rows * cols * INTERMEDIATE];
            activated
                .par_chunks_exact_mut(INTERMEDIATE)
                .zip(pair.par_chunks_exact(2 * INTERMEDIATE))
                .for_each(|(out, src)| {
                    for (j, v) in out.iter_mut().enumerate() {
                        let gate = bf(src[j]);
                        *v = bf(bf(gate / (1. + (-gate).exp())) * bf(src[j + INTERMEDIATE]));
                    }
                });
            add(&mut x, &layer.down.run(&activated));
        }
        let merged = unfold(&norm(&x, &self.norm), rows, cols, WIDTH);
        let mut hidden = self.merge.run(&merged);
        gelu(&mut hidden, bf);
        let projected = self.projection.run(&hidden);
        ensure!(
            projected.iter().all(|v| v.is_finite()),
            "non-finite DeepSeek image projection"
        );
        let mut words = Vec::with_capacity(image.tokens * TEXT);
        words.extend_from_slice(&self.start);
        for line in projected.chunks_exact(cols.div_ceil(MERGE) * TEXT) {
            words.extend(line.iter().map(|&v| bf16::from_f32(v).to_bits()));
            words.extend_from_slice(&self.newline);
        }
        words.extend_from_slice(&self.end);
        ensure!(
            words.len() == image.tokens * TEXT,
            "DeepSeek image span length mismatch"
        );
        Ok(words)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectangular_grids_include_delimiters_and_pad_partial_merge_blocks() -> Result<()> {
        assert_eq!(grid(112, 112)?, (39, 39));
        assert_eq!(tokens(39, 39), 184);
        for (h, w) in [(8000, 1000), (1000, 8000), (1, 32768), (1024, 1536)] {
            let (r, c) = grid(h, w)?;
            assert!(tokens(r, c) <= IMAGE_LIMIT);
        }
        assert!(grid(0, 1).is_err());
        let packed = unfold(&[1., 11., 2., 12., 3., 13., 4., 14.], 1, 4, 2);
        assert_eq!(&packed[..9], &[1., 2., 3., 0., 0., 0., 0., 0., 0.]);
        assert_eq!(&packed[9..12], &[11., 12., 13.]);
        assert_eq!(packed[18], 4.);
        assert_eq!(packed[27], 14.);
        Ok(())
    }

    #[test]
    #[ignore = "requires 1214 BF16 vision weights and a reference projection"]
    fn compare_1214_projection() -> Result<()> {
        let dir = std::env::var("AMPWEAVE_DEEPSEEK_VISION_DIR")?;
        let image = std::fs::read(std::env::var("AMPWEAVE_DEEPSEEK_IMAGE")?)?;
        let reference = std::fs::read(std::env::var("AMPWEAVE_DEEPSEEK_IMAGE_REFERENCE")?)?;
        let url = format!("data:image/png;base64,{}", STANDARD.encode(image));
        let mut images = [inlined(&url, IMAGE_LIMIT)?];
        let model = DeepSeek::load(Path::new(&dir), Path::new(&dir))?;
        Encoder::new(model, 6)?.encode(&mut images)?;
        let projected = images[0].embeddings.as_ref().unwrap();
        assert_eq!(projected.len() * 4, reference.len());
        let mut cosine = Vec::new();
        for (a, b) in projected
            .chunks_exact(TEXT)
            .zip(reference.chunks_exact(TEXT * 4))
        {
            let (mut aa, mut ab, mut bb) = (0f64, 0f64, 0f64);
            for (&x, y) in a.iter().zip(b.chunks_exact(4)) {
                let x = bf16::from_bits(x).to_f32() as f64;
                let y = f32::from_le_bytes(y.try_into()?) as f64;
                aa += x * x;
                ab += x * y;
                bb += y * y;
            }
            cosine.push(ab / (aa * bb).sqrt());
        }
        let mean = cosine.iter().sum::<f64>() / cosine.len() as f64;
        eprintln!(
            "rows={} mean cosine={mean} min={}",
            cosine.len(),
            cosine.iter().copied().fold(1., f64::min)
        );
        assert!(mean > 0.99 && cosine.iter().all(|&x| x > 0.95));
        Ok(())
    }
}
