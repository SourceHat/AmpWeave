use crate::native::{Gpu, PageDims, PagePlan, Sequence};
use anyhow::{Context, Result, ensure};
use half::{bf16, f16};
use meshify_core::model::{Dtype, Layout, Snapshot};
use serde::Serialize;

const Q_PROJ: &str = "model.layers.0.self_attn.q_proj";
const AWQ_UNDO: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];
const MARLIN_INTERLEAVE: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];

pub(crate) fn words16(raw: Vec<u8>) -> Vec<u16> {
    raw.chunks_exact(2)
        .map(|b| u16::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

pub(crate) fn words32(raw: Vec<u8>) -> Vec<u32> {
    raw.chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

// vLLM marlin_utils.py scale and zero-point layouts (Apache-2.0).
pub(crate) fn scale_order(index: usize) -> usize {
    index / 64 * 64 + index % 8 * 8 + (index % 64) / 8
}

pub(crate) fn marlin_scales(scales: &[u16], scale_dtype: Dtype) -> Vec<u16> {
    (0..scales.len())
        .map(|i| {
            let word = scales[scale_order(i)];
            if scale_dtype == Dtype::F16 {
                bf16::from_f32(f16::from_bits(word).to_f32()).to_bits()
            } else {
                word
            }
        })
        .collect()
}

pub(crate) fn marlin_zeros(zeros: &[u32]) -> Vec<u32> {
    (0..zeros.len())
        .map(|word| {
            MARLIN_INTERLEAVE
                .into_iter()
                .enumerate()
                .map(|(i, column)| {
                    let ordered = scale_order(word * 8 + column);
                    ((zeros[ordered / 8] >> (4 * AWQ_UNDO[ordered % 8])) & 15) << (4 * i)
                })
                .fold(0, |a, b| a | b)
        })
        .collect()
}

#[derive(Debug, Serialize)]
pub struct Accuracy {
    pub compared: usize,
    pub max_absolute_error: f32,
    pub normalized_rmse: f64,
    pub bit_matches: usize,
}

fn compare(
    got: impl Iterator<Item = f32>,
    target: impl Iterator<Item = f32>,
    relative: f64,
) -> Result<Accuracy> {
    let (mut e, mut sum, mut max, mut n, mut bit_matches) = (0_f64, 0_f64, 0_f32, 0, 0);
    for (a, b) in got.zip(target) {
        ensure!(
            a.is_finite() && b.is_finite(),
            "non-finite native or reference output"
        );
        let diff = (a - b).abs();
        e += (diff as f64).powi(2);
        sum += (b as f64).powi(2);
        max = max.max(diff);
        n += 1;
        bit_matches += usize::from(a.to_bits() == b.to_bits());
    }
    let rmse = (e / sum).sqrt();
    ensure!(
        n > 0 && sum > 0. && rmse.is_finite() && rmse <= relative,
        "native projection or attention diverged: normalized RMSE {rmse:.6}, max absolute error {max:.6}"
    );
    Ok(Accuracy {
        compared: n,
        max_absolute_error: max,
        normalized_rmse: rmse,
        bit_matches,
    })
}

#[derive(Debug, Serialize)]
pub struct AwqAccuracy {
    #[serde(flatten)]
    marlin_vs_eager: Accuracy,
    marlin_vs_fp32: Accuracy,
    eager_vs_fp32: Accuracy,
    full_reduce_vs_fp32: Accuracy,
    marlin_vs_full_reduce: Accuracy,
    dequant_bits_checked: usize,
}

pub fn awq_rows(gpu: &Gpu, pack: &Snapshot, m: usize, weight: Option<&str>) -> Result<AwqAccuracy> {
    ensure!(pack.layout == Layout::Awq, "expected AWQ");
    ensure!((1..=1028).contains(&m), "unsupported probe row count");
    let weight = weight.unwrap_or(Q_PROJ);
    let qw = format!("{weight}.qweight");
    let [k, packed_n] = *pack
        .tensors
        .get(&qw)
        .context("AWQ projection weight not found")?
        .shape
        .as_slice()
    else {
        anyhow::bail!("AWQ projection weight must have two dimensions");
    };
    let n = packed_n
        .checked_mul(8)
        .context("projection width overflow")?;
    let sw = format!("{weight}.scales");
    let scales = words16(pack.read_tensor(&sw)?);
    let zeros = words32(pack.read_tensor(&format!("{weight}.qzeros"))?);
    let scale_dtype = pack.tensors[&sw].dtype;
    let packed = words32(pack.read_tensor(&qw)?);
    let w = gpu.upload(&packed)?;
    let s = gpu.upload(&scales)?;
    let z = gpu.upload(&zeros)?;
    let a = gpu.upload(
        &(0..m * k)
            .map(|i| bf16::from_f32(value(i, 0.6)).to_bits())
            .collect::<Vec<_>>(),
    )?;
    let ms = gpu.upload(&marlin_scales(&scales, scale_dtype))?;
    let mz = gpu.upload(&marlin_zeros(&zeros))?;
    let mw = gpu.marlin_repack(&w, k, n)?;
    let mut got = gpu.zeros::<u16>(m * n)?;
    let mut reference = gpu.zeros::<u16>(m * n)?;
    let mut full_reduce = gpu.zeros::<u16>(m * n)?;
    let mut fp32 = gpu.zeros::<f32>(m * n)?;
    let mut dense = gpu.zeros(k * n)?;
    let mut locks = gpu.zeros(gpu.sm_count)?;
    let mut reduction = gpu.zeros(gpu.sm_count * 64 * 256)?;
    gpu.marlin(
        &a,
        &mw,
        &mz,
        &ms,
        &mut got,
        &mut reduction,
        &mut locks,
        (m, k, n),
    )?;
    gpu.dequant_awq(&w, &z, &s, &mut dense, (k, n), scale_dtype == Dtype::F16)?;
    let restored = gpu.download(&dense)?;
    for (i, &bits) in restored.iter().enumerate() {
        let col = i % n;
        let scale_at = i / (128 * n) * n + col;
        let shift = 4 * AWQ_UNDO[col % 8];
        let q = ((packed[i / 8] >> shift) & 15) as i32;
        let zero = ((zeros[scale_at / 8] >> shift) & 15) as i32;
        let scale = if scale_dtype == Dtype::F16 {
            f16::from_bits(scales[scale_at]).to_f32()
        } else {
            bf16::from_bits(scales[scale_at]).to_f32()
        };
        ensure!(
            bits == bf16::from_f32((q - zero) as f32 * scale).to_bits(),
            "eager AWQ dequantization differs at row {}, column {col}",
            i / n
        );
    }
    gpu.gemm(&a, &dense, &mut reference, (m, k, n), false, false)?;
    gpu.gemm(&a, &dense, &mut fp32, (m, k, n), false, false)?;
    gpu.full_precision_reduction(true)?;
    gpu.gemm(&a, &dense, &mut full_reduce, (m, k, n), false, false)?;
    gpu.full_precision_reduction(false)?;
    let got = gpu.download(&got)?;
    let reference = gpu.download(&reference)?;
    let full_reduce = gpu.download(&full_reduce)?;
    let rounded = gpu
        .download(&fp32)?
        .into_iter()
        .map(|v| bf16::from_f32(v).to_bits())
        .collect::<Vec<_>>();
    let cmp = |lhs: &[u16], rhs: &[u16]| -> Result<Accuracy> {
        let to_float = |v| bf16::from_bits(v).to_f32();
        compare(
            lhs.iter().copied().map(to_float),
            rhs.iter().copied().map(to_float),
            0.02,
        )
    };
    Ok(AwqAccuracy {
        marlin_vs_eager: cmp(&got, &reference)?,
        marlin_vs_fp32: cmp(&got, &rounded)?,
        eager_vs_fp32: cmp(&reference, &rounded)?,
        full_reduce_vs_fp32: cmp(&full_reduce, &rounded)?,
        marlin_vs_full_reduce: cmp(&got, &full_reduce)?,
        dequant_bits_checked: restored.len(),
    })
}

pub fn exl3(gpu: &Gpu, pack: &Snapshot) -> Result<Accuracy> {
    ensure!(pack.layout == Layout::Exl3, "expected EXL3");
    let k = pack.config.hidden_size;
    let n = pack.config.q_width();
    let su = words16(pack.read_tensor(&format!("{Q_PROJ}.suh"))?);
    let sv = words16(pack.read_tensor(&format!("{Q_PROJ}.svh"))?);
    let p = gpu.upload(&words16(pack.read_tensor(&format!("{Q_PROJ}.trellis"))?))?;
    let s_u = gpu.upload(&su)?;
    let s_v = gpu.upload(&sv)?;
    let input = (0..k)
        .map(|i| f16::from_f32(value(i, 0.5)).to_bits())
        .collect::<Vec<_>>();
    let a = gpu.upload(&input)?;
    let mut dense = gpu.zeros(k * n)?;
    let mut got = gpu.zeros::<f32>(n)?;
    gpu.exl3_reconstruct(&p, &s_u, &s_v, &mut dense, (k, n, 4))?;
    gpu.gemm(&a, &dense, &mut got, (1, k, n), true, false)?;
    // Compare the first output block against separate reconstruction and CPU
    // Hadamards, including both sign/scale vectors from the real checkpoint.
    let rotated = gpu.exl3_rotated_prefix(&p, k, n)?;
    let half_val = |v| f16::from_bits(v).to_f32();
    let mut x = input
        .into_iter()
        .zip(su)
        .map(|(a, s)| half_val(a) * half_val(s))
        .collect::<Vec<_>>();
    for block in x.chunks_exact_mut(128) {
        hadamard(block);
    }
    let mut y = vec![0_f32; 128];
    for (input, row) in x.into_iter().zip(rotated.chunks_exact(128)) {
        for (sum, &w) in y.iter_mut().zip(row) {
            *sum += input * half_val(w);
        }
    }
    hadamard(&mut y);
    for (v, s) in y.iter_mut().zip(sv) {
        *v *= half_val(s);
    }
    compare(
        gpu.download(&got)?.into_iter().take(128),
        y.into_iter(),
        0.02,
    )
}

fn hadamard(x: &mut [f32]) {
    for step in [1, 2, 4, 8, 16, 32, 64] {
        for pair in x.chunks_exact_mut(2 * step) {
            for j in 0..step {
                let (a, b) = (pair[j], pair[j + step]);
                pair[j] = a + b;
                pair[j + step] = a - b;
            }
        }
    }
    for a in x {
        *a *= 1. / 128_f32.sqrt();
    }
}

fn value(i: usize, scale: f32) -> f32 {
    ((i.wrapping_mul(13_349).wrapping_add(17) % 1_021) as f32 - 510.) * (scale / 510.)
}

#[allow(clippy::needless_range_loop)]
pub fn attention(gpu: &Gpu, q_heads: usize, kv_heads: usize, fp16: bool) -> Result<Accuracy> {
    let page_size = if fp16 { 256 } else { 16 };
    let page_capacity = 8;
    let seqs = [
        Sequence {
            pages: &[6, 1],
            kv_len: page_size + 3,
            q_len: 2,
        },
        Sequence {
            pages: &[4],
            kv_len: 5,
            q_len: 1,
        },
        Sequence {
            pages: &[6, 7],
            kv_len: page_size + 2,
            q_len: 2,
        },
        Sequence {
            pages: &[2],
            kv_len: 10,
            q_len: 3,
        },
    ];
    let plan = PagePlan::new(
        PageDims {
            page_size,
            page_capacity,
            q_heads,
            kv_heads,
        },
        &seqs,
    )?;
    let encode = |v| {
        if fp16 {
            f16::from_f32(v).to_bits()
        } else {
            bf16::from_f32(v).to_bits()
        }
    };
    let decode = |v| {
        if fp16 {
            f16::from_bits(v).to_f32()
        } else {
            bf16::from_bits(v).to_f32()
        }
    };
    let q = (0..plan.rows * q_heads * 128)
        .map(|i| encode(value(i, 0.59)))
        .collect::<Vec<_>>();
    let k = (0..page_capacity * page_size * kv_heads * 128)
        .map(|i| encode(value(i + 357, 0.31)))
        .collect::<Vec<_>>();
    let v = (0..k.len())
        .map(|i| encode(value(i + 49, 0.4)))
        .collect::<Vec<_>>();
    let mut reference = vec![0_f32; q.len()];
    let mut row = 0;
    for seq in &seqs {
        for step in 0..seq.q_len {
            let keys = seq.kv_len - seq.q_len + step + 1;
            for head in 0..q_heads {
                let kv_head = head / (q_heads / kv_heads);
                let qo = (row * q_heads + head) * 128;
                let base = |i: usize| {
                    ((seq.pages[i / page_size] as usize * page_size + i % page_size) * kv_heads
                        + kv_head)
                        * 128
                };
                let weights = (0..keys)
                    .map(|pos| {
                        ((0..128)
                            .map(|d| decode(q[qo + d]) * decode(k[base(pos) + d]))
                            .sum::<f32>()
                            / 128_f32.sqrt())
                        .exp()
                    })
                    .collect::<Vec<_>>();
                let sum = weights.iter().sum::<f32>();
                for d in 0..128 {
                    reference[qo + d] = weights
                        .iter()
                        .enumerate()
                        .map(|(pos, w)| decode(v[base(pos) + d]) * w / sum)
                        .sum();
                }
            }
            row += 1;
        }
    }
    let gd = plan.upload(gpu)?;
    let q = gpu.upload(&q)?;
    let k = gpu.upload(&k)?;
    let v = gpu.upload(&v)?;
    let mut out = gpu.zeros(reference.len())?;
    gpu.paged_attention(&gd, &q, &k, &v, &mut out, fp16)?;
    compare(
        gpu.download(&out)?.into_iter().map(decode),
        reference.into_iter(),
        0.02,
    )
}

#[derive(Debug, Serialize)]
pub struct Calibration {
    pub read_plus_write_gb_s: f64,
    pub bf16_gemm_tflop_s: f64,
    pub copy_bytes_per_iteration: usize,
    pub gemm_extent: usize,
    pub iterations: usize,
}

pub fn calibrate(gpu: &Gpu) -> Result<Calibration> {
    let bytes = 256 * 1024 * 1024;
    let extent = 4096;
    let iterations = 32;
    let source = gpu.zeros::<u8>(bytes)?;
    let mut dest = gpu.zeros::<u8>(bytes)?;
    let a = gpu.upload(&vec![bf16::from_f32(0.25).to_bits(); extent * extent])?;
    let b = gpu.upload(&vec![bf16::from_f32(0.125).to_bits(); extent * extent])?;
    let mut c = gpu.zeros::<u16>(extent * extent)?;
    gpu.copy(&source, &mut dest)?;
    let copy_ms = gpu.elapsed_ms(|| {
        for _ in 0..iterations {
            gpu.copy(&source, &mut dest)?;
        }
        Ok(())
    })?;
    let shape = (extent, extent, extent);
    gpu.gemm(&a, &b, &mut c, shape, false, false)?;
    let gemm_ms = gpu.elapsed_ms(|| {
        for _ in 0..iterations {
            gpu.gemm(&a, &b, &mut c, shape, false, false)?;
        }
        Ok(())
    })?;
    ensure!(copy_ms > 0. && gemm_ms > 0., "invalid CUDA event duration");
    Ok(Calibration {
        read_plus_write_gb_s: 2. * (bytes * iterations) as f64 / (1e6 * copy_ms),
        bf16_gemm_tflop_s: 2. * (extent.pow(3) * iterations) as f64 / (1e9 * gemm_ms),
        copy_bytes_per_iteration: bytes,
        gemm_extent: extent,
        iterations,
    })
}
