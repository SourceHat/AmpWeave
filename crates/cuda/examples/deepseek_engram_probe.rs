//! Compare the Engram gate with FP64 equations and exercise real packed weights.

use ampweave_core::{
    deepseek::{EngramHash, EngramTable},
    model::WeightArchive,
};
use ampweave_cuda::native::{
    Gpu,
    deepseek::{Engram, EngramBatch, EngramGate},
};
use anyhow::{Result, ensure};
use half::{bf16, f16};
use serde_json::json;
use std::{env, path::Path};

fn sample(random: &mut u32) -> f32 {
    *random = random.wrapping_mul(1664525).wrapping_add(1013904223);
    ((*random >> 16) as f32 - 32768.0) / 32768.0
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [model, store] = args.as_slice() else {
        anyhow::bail!("expected MODEL_DIR ENGRAM_DIR");
    };
    let model = Path::new(model);
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one admitted GPU"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    let weights = WeightArchive::open(model)?;
    let hash = EngramHash::open(model)?;
    let tables = EngramTable::open(model, Path::new(store))?;
    let tokens = [Some(11), Some(280), None, Some(35)];
    let active = [1_u8, 1, 0, 1];
    let mut out = Vec::new();
    for table in tables {
        let layer = Engram::load(&gpu, model, &weights, table.geometry.layer)?;
        let dim = layer.layout.hidden;
        let streams = layer.layout.streams;
        let width = dim * streams;
        let height = tokens.len();
        let mut seed = 901_u32;
        let x = (0..height * width)
            .map(|_| bf16::from_f32(sample(&mut seed)).to_bits())
            .collect::<Vec<_>>();
        let wkv = (0..height * (width + dim))
            .map(|_| f16::from_f32(sample(&mut seed)).to_bits())
            .collect::<Vec<_>>();
        let q = (0..width)
            .map(|_| 2.0 * sample(&mut seed))
            .collect::<Vec<_>>();
        let k = (0..width)
            .map(|_| 2.0 * sample(&mut seed))
            .collect::<Vec<_>>();
        let gate = EngramGate::load(&gpu, dim, streams, layer.layout.eps, &q, &k)?;
        let mut input = gpu.upload(&x)?;
        let packed = gpu.upload(&wkv)?;
        gate.apply(
            &gpu,
            &mut input,
            &packed,
            Some(&gpu.upload(&active)?),
            height,
        )?;
        let observed = gpu.download(&input)?;
        let projected = |i| bf16::from_f32(f16::from_bits(wkv[i]).to_f32()).to_f32() as f64;
        let (mut sum, mut scale, mut max_abs, mut exact) = (0.0_f64, 0.0_f64, 0.0_f64, 0_usize);
        for (r, enabled) in active.into_iter().enumerate() {
            let base = r * (width + dim);
            for s in 0..streams {
                let at = r * width + s * dim;
                if enabled == 0 {
                    ensure!(
                        observed[at..at + dim] == x[at..at + dim],
                        "masked Engram state changed"
                    );
                    continue;
                }
                let mut h2 = 0.0_f64;
                let mut k2 = 0.0_f64;
                let mut dot = 0.0_f64;
                for i in 0..dim {
                    let h = bf16::from_bits(x[at + i]).to_f32() as f64;
                    let a = projected(base + s * dim + i);
                    h2 += h * h;
                    k2 += a * a;
                    dot += h * f64::from(q[s * dim + i]) * f64::from(k[s * dim + i]) * a;
                }
                let eps = f64::from(layer.layout.eps);
                let score =
                    dot / ((h2 / dim as f64 + eps) * (k2 / dim as f64 + eps) * dim as f64).sqrt();
                let logit = score.abs().max(1e-6).sqrt().copysign(score);
                let gate = 1.0 / (1.0 + (-logit).exp());
                for i in 0..dim {
                    let h = bf16::from_bits(x[at + i]).to_f32() as f64;
                    let want = bf16::from_f32((h + gate * projected(base + width + i)) as f32);
                    let achieved = bf16::from_bits(observed[at + i]);
                    let diff = f64::from(achieved.to_f32()) - f64::from(want.to_f32());
                    sum += diff * diff;
                    scale += f64::from(want.to_f32()).powi(2);
                    max_abs = max_abs.max(diff.abs());
                    exact += usize::from(want.to_bits() == achieved.to_bits());
                }
            }
        }
        let rms = (sum / scale).sqrt();
        ensure!(
            rms <= 2e-4 && max_abs <= 0.015625,
            "DeepSeek Engram gate differs from CPU reference"
        );

        let mut scratch = layer.scratch(&gpu, height)?;
        let mut residual = gpu.upload(&x)?;
        layer.apply(
            &gpu,
            &mut scratch,
            EngramBatch {
                table: &table,
                hash: &hash,
                preceding: &[],
                tokens: &tokens,
                active: Some(&active),
            },
            &mut residual,
        )?;
        let values = gpu.download(&residual)?;
        ensure!(
            values.iter().all(|&v| bf16::from_bits(v).is_finite()),
            "nonfinite output from original DeepSeek Engram weights"
        );
        ensure!(
            values[2 * width..3 * width] == x[2 * width..3 * width],
            "real Engram changed the masked row"
        );
        let changed = values.iter().zip(&x).filter(|(a, b)| a != b).count();
        ensure!(
            changed > 0,
            "original Engram projection produced a zero update"
        );
        out.push(
            json!({"layout":layer.layout, "gate_relative_rms":rms, "gate_max_abs":max_abs,
                       "gate_bitwise_exact":exact, "gate_active_values":3*width,
                       "real_changed_values":changed, "masked_exact":true}),
        );
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"passed":true, "layers":out}))?
    );
    Ok(())
}
