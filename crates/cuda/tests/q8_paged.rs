#![cfg(feature = "native")]

use ampweave_cuda::native::{
    Gpu,
    inkling_q8::{AttentionScratch, PageTable, Q8},
};
use anyhow::{Result, ensure};
use half::{bf16, f16};

fn dequantize(input: &[u16]) -> Vec<f32> {
    input
        .chunks_exact(32)
        .flat_map(|group| {
            let max = group
                .iter()
                .map(|&w| bf16::from_bits(w).to_f32().abs())
                .fold(0.0, f32::max);
            let scale = f16::from_f32(if max == 0.0 {
                1.0
            } else {
                (max / 127.0).max(2f32.powi(-24))
            })
            .to_f32();
            group.iter().map(move |&w| {
                let q = (bf16::from_bits(w).to_f32() / scale)
                    .round_ties_even()
                    .clamp(-127.0, 127.0);
                bf16::from_f32(q * scale).to_f32()
            })
        })
        .collect()
}

#[test]
#[ignore = "needs one Meshify-admitted CUDA device"]
fn q8_head_256_matches_causal_reference_across_page_boundary() -> Result<()> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "one admitted UUID required"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    let (rows, d, q_heads, kv_heads, capacity) = (257, 256, 4, 2, 1024);
    let (qw, kw) = (q_heads * d, kv_heads * d);
    let fixture = |n, seed| {
        (0..n)
            .map(|i| {
                let word = (i as u32).wrapping_mul(29943829).wrapping_add(seed);
                bf16::from_f32(((word >> 16) as f32 / 32768.0 - 1.0) * 3.0).to_bits()
            })
            .collect::<Vec<_>>()
    };
    let q = fixture(rows * qw, 0);
    let k = fixture(rows * kw, 604612);
    let v = fixture(rows * kw, 23848);
    let (q_gpu, k_gpu, v_gpu) = (gpu.upload(&q)?, gpu.upload(&k)?, gpu.upload(&v)?);
    let mut out = gpu.zeros(rows * qw)?;
    let mut cache = Q8::with_head_dim(&gpu, kv_heads, d, capacity)?;
    let mut workspace = AttentionScratch::with_head_dim(&gpu, q_heads, kv_heads, d, 256)?;
    let pages = PageTable::new(&gpu, &[2, 1], capacity)?;
    assert!(PageTable::new(&gpu, &[4], capacity).is_err());
    workspace.forward_paged(
        &gpu,
        &mut cache,
        &q_gpu,
        &k_gpu,
        &v_gpu,
        &mut out,
        0..256,
        0,
        q_heads,
        &pages,
    )?;
    workspace.forward_paged(
        &gpu,
        &mut cache,
        &q_gpu,
        &k_gpu,
        &v_gpu,
        &mut out,
        256..257,
        256,
        q_heads,
        &pages,
    )?;
    let output = gpu.download(&out)?;
    let mut append_only = Q8::with_head_dim(&gpu, kv_heads, d, capacity)?;
    workspace.append_paged(&gpu, &mut append_only, &k_gpu, &v_gpu, 0..256, 0, &pages)?;
    workspace.forward_paged(
        &gpu,
        &mut append_only,
        &q_gpu,
        &k_gpu,
        &v_gpu,
        &mut out,
        256..257,
        256,
        q_heads,
        &pages,
    )?;
    assert_eq!(gpu.download(&out)?[256 * qw..], output[256 * qw..]);
    let (k, v) = (dequantize(&k), dequantize(&v));
    for row in [0, 1, 15, 31, 239, 255, 256] {
        for head in 0..q_heads {
            let kv = head / (q_heads / kv_heads);
            let offset = row * qw + head * d;
            let query = &q[offset..offset + d];
            let scores = (0..=row)
                .map(|pos| {
                    let at = pos * kw + kv * d;
                    query
                        .iter()
                        .zip(&k[at..at + d])
                        .map(|(&x, y)| bf16::from_bits(x).to_f32() * y)
                        .sum::<f32>()
                        / (d as f32).sqrt()
                })
                .collect::<Vec<_>>();
            let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weight = scores.iter().map(|x| (x - best).exp()).collect::<Vec<_>>();
            let denom = weight.iter().sum::<f32>();
            for col in 0..d {
                let expected = weight
                    .iter()
                    .enumerate()
                    .map(|(pos, w)| w * v[pos * kw + kv * d + col])
                    .sum::<f32>()
                    / denom;
                let actual = bf16::from_bits(output[offset + col]).to_f32();
                assert!(
                    (expected - actual).abs() < 0.025,
                    "Q8 attention discrepancy at row {row} head {head} column {col}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "needs one Meshify-admitted CUDA device"]
fn flash_q8_prefill_handles_segments_and_leaves_the_same_cache() -> Result<()> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "one admitted UUID required"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    let (d, qh, kh, capacity, prefix, rows) = (256, 12, 2, 1536, 513, 128);
    let (qw, kw) = (qh * d, kh * d);
    let fixture = |n, freq: f32| {
        (0..n)
            .map(|i| bf16::from_f32((i as f32 * freq).sin() * 1.75).to_bits())
            .collect::<Vec<_>>()
    };
    let q = gpu.upload(&fixture((rows + 1) * qw, 0.039))?;
    let k = gpu.upload(&fixture((prefix + rows + 1) * kw, 0.161))?;
    let v = gpu.upload(&fixture((prefix + rows + 1) * kw, 0.081))?;
    let new_k = gpu.upload(&fixture((rows + 1) * kw, 0.271))?;
    let new_v = gpu.upload(&fixture((rows + 1) * kw, 0.062))?;
    let mut reference = Q8::with_head_dim(&gpu, kh, d, capacity)?;
    let mut candidate = Q8::with_head_dim(&gpu, kh, d, capacity)?;
    let pages = PageTable::new(&gpu, &[4, 1, 3], capacity)?;
    let mut s = AttentionScratch::with_head_dim(&gpu, qh, kh, d, 256)?;
    for start in [0, 256, 512] {
        let end = (start + 256).min(prefix);
        for cache in [&mut reference, &mut candidate] {
            s.append_paged(&gpu, cache, &k, &v, start..end, start, &pages)?;
        }
    }
    let mut expected = gpu.zeros((rows + 1) * qw)?;
    let mut observed = gpu.zeros((rows + 1) * qw)?;
    let positions = rows * qh;
    let fixed = 6 * positions * d + 8 * positions.next_multiple_of(32);
    let mut tile = gpu.zeros((fixed + 4 * 256 * kw) / 2)?;
    s.forward_paged(
        &gpu,
        &mut reference,
        &q,
        &new_k,
        &new_v,
        &mut expected,
        0..rows,
        prefix,
        qh,
        &pages,
    )?;
    assert!(s.try_flash_prefill(
        &gpu,
        &mut candidate,
        &q,
        &new_k,
        &new_v,
        &mut observed,
        0..rows,
        prefix,
        qh,
        &pages,
        &mut tile,
    )?);
    for (cache, out) in [
        (&mut reference, &mut expected),
        (&mut candidate, &mut observed),
    ] {
        s.forward_paged(
            &gpu,
            cache,
            &q,
            &new_k,
            &new_v,
            out,
            rows..rows + 1,
            prefix + rows,
            qh,
            &pages,
        )?;
    }
    let want = gpu.download(&expected)?;
    let got = gpu.download(&observed)?;
    assert_eq!(&want[rows * qw..], &got[rows * qw..]);
    let (error, norm) = want[..rows * qw]
        .iter()
        .zip(&got)
        .fold((0.0, 0.0), |(e, s), (&a, &b)| {
            let a = bf16::from_bits(a).to_f32();
            let b = bf16::from_bits(b).to_f32();
            (e + (a - b).powi(2), s + a.powi(2))
        });
    assert!(
        error < 0.0001 * norm,
        "segmented Q8 vs original attention error"
    );
    Ok(())
}

#[test]
#[ignore = "needs one Meshify-admitted CUDA device"]
fn four_row_long_prefix_verification_preserves_the_causal_mask() -> Result<()> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "one admitted UUID required"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    let (prefix, query_rows, d, heads, kh) = (8192usize, 4, 256, 4, 1);
    let capacity = (prefix + query_rows).next_multiple_of(256usize);
    let mapping: Vec<_> = (0..u32::try_from(capacity / 256)?).rev().collect();
    let pages = PageTable::new(&gpu, &mapping, capacity)?;
    let mut cache = Q8::with_head_dim(&gpu, kh, d, capacity)?;
    let mut scratch = AttentionScratch::with_head_dim(&gpu, heads, kh, d, 256)?;
    let values = (0..(prefix + query_rows) * d)
        .map(|i| {
            bf16::from_f32(if i / d < prefix {
                0.125
            } else {
                (i / d - prefix + 1) as f32 * 32.0
            })
            .to_bits()
        })
        .collect::<Vec<_>>();
    let v = gpu.upload(&values)?;
    let k = gpu.zeros((prefix + query_rows) * d)?;
    let zeros = gpu.zeros((prefix + query_rows) * d * heads)?;
    let mut output = gpu.zeros((prefix + query_rows) * d * heads)?;
    for start in (0..prefix).step_by(256) {
        scratch.append_paged(&gpu, &mut cache, &k, &v, start..start + 256, start, &pages)?;
    }
    scratch.forward_paged(
        &gpu,
        &mut cache,
        &zeros,
        &k,
        &v,
        &mut output,
        prefix..prefix + query_rows,
        prefix,
        heads,
        &pages,
    )?;
    let dequantized = dequantize(&values);
    let result = gpu.download(&output)?;
    for query in 0..query_rows {
        let visible = prefix + query + 1;
        let actual = bf16::from_bits(result[(visible - 1) * d * heads]).to_f32();
        let expected = dequantized[..visible * d].iter().step_by(d).sum::<f32>() / visible as f32;
        assert!((actual - expected).abs() < 0.001);
    }
    Ok(())
}
