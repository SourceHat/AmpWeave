//! Compare both CUDA attention phases to a dense FP64 reference.
use ampweave_core::qwen_image::{JointLayout, LatentShape};
use ampweave_cuda::native::{
    Gpu,
    qwen_image::{DenoiserAttention, Phase},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::json;
use std::fs::OpenOptions;

const HEAD: usize = 128;
const HEADS: usize = 32;
const WIDTH: usize = HEAD * HEADS;

fn vector(len: usize, mut state: u32) -> Vec<u16> {
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            bf16::from_f32((state as i32) as f32 / i32::MAX as f32).to_bits()
        })
        .collect()
}

fn reference(layout: &JointLayout, rows: &[usize], q: &[u16], k: &[u16], v: &[u16]) -> Vec<f64> {
    let real = |x| f64::from(bf16::from_bits(x).to_f32());
    let mut output = Vec::with_capacity(rows.len() * WIDTH);
    for (row, &source) in rows.iter().enumerate() {
        let visible = rows.partition_point(|&i| i < layout.tokens()[source].key_end);
        for head in 0..HEADS {
            let start = head * HEAD;
            let query = &q[row * WIDTH + start..row * WIDTH + start + HEAD];
            let mut scores: Vec<f64> = (0..visible)
                .map(|j| {
                    let s = j * WIDTH + start;
                    query
                        .iter()
                        .zip(&k[s..s + HEAD])
                        .map(|(&x, &y)| real(x) * real(y))
                        .sum::<f64>()
                        / (HEAD as f64).sqrt()
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for score in &mut scores {
                *score = (*score - max).exp();
            }
            let sum = scores.iter().sum::<f64>();
            for i in start..start + HEAD {
                let expected = scores
                    .iter()
                    .enumerate()
                    .map(|(j, &weight)| weight * real(v[j * WIDTH + i]))
                    .sum::<f64>()
                    / sum;
                output.push(expected);
            }
        }
    }
    output
}

fn main() -> Result<()> {
    let receipt = std::env::args_os().nth(1).context("receipt path")?;
    let refs = [LatentShape::new(4, 4)?, LatentShape::new(2, 4)?];
    let target = LatentShape::new(4, 10)?;
    let layout = JointLayout::new(
        &[
            false, false, true, true, true, true, true, true, false, false, false,
        ],
        Some(&[
            true, true, true, true, true, true, true, true, false, true, false,
        ]),
        &refs,
        target,
    )?;
    let attention = DenoiserAttention::new(layout.attention_layout(), HEADS)?;
    let rows = attention.layout().rows();
    let suffix = attention.layout().target();
    let q = vector(rows.len() * WIDTH, 131);
    let k = vector(q.len(), 521);
    let v = vector(q.len(), 3911);
    let expected = reference(&layout, rows, &q, &k, &v);
    let gpu = Gpu::open_ampweave(&std::env::var("CUDA_VISIBLE_DEVICES")?)?;
    let queries = gpu.upload(&q)?;
    let keys = gpu.upload(&k)?;
    let values = gpu.upload(&v)?;
    let mut joint = gpu.zeros(q.len())?;
    let suffix_words = suffix.start * WIDTH..suffix.end * WIDTH;
    let target_query = gpu.upload(&q[suffix_words.clone()])?;
    let mut cached = gpu.zeros(suffix.len() * WIDTH)?;
    attention.forward(&gpu, &queries, &keys, &values, &mut joint, Phase::Joint)?;
    attention.forward(
        &gpu,
        &target_query,
        &keys,
        &values,
        &mut cached,
        Phase::TargetOnly,
    )?;
    let joint = gpu.download(&joint)?;
    let cached = gpu.download(&cached)?;
    let mut max_absolute = 0.0_f64;
    let mut error_square = 0.0;
    let mut ref_square = 0.0;
    for (&want, &got) in expected.iter().zip(&joint) {
        let got = bf16::from_bits(got).to_f32() as f64;
        ensure!(got.is_finite());
        let error = want - got;
        max_absolute = max_absolute.max(error.abs());
        error_square += error * error;
        ref_square += want * want;
    }
    let relative_rms = (error_square / ref_square).sqrt();
    let target_exact = joint[suffix_words] == cached;
    let passed = target_exact && relative_rms < 0.005 && max_absolute < 0.004;
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(receipt)?;
    serde_json::to_writer_pretty(
        file,
        &json!({
            "passed": passed, "values": joint.len(), "target_exact": target_exact,
            "retained_tokens": rows.len(), "masked_tokens": layout.tokens().len() - rows.len(),
            "spans": attention.layout().spans().len(), "relative_rms": relative_rms,
            "max_absolute": max_absolute,
        }),
    )?;
    ensure!(passed, "Qwen Image attention parity failed");
    Ok(())
}
