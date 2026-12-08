#![cfg(feature = "native")]

use ampweave_core::exl3::{Codebook, LinearSpec};
use ampweave_cuda::native::{Gpu, exl3::PackedLinear};
use anyhow::{Context, Result, ensure};
use half::f16;

#[test]
#[ignore = "needs one Meshify-admitted CUDA device"]
fn sliced_modern_exl3_reconstructs_the_same_columns() -> Result<()> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "one admitted UUID required"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    for (words, codebook) in [
        (64, Codebook::Default),
        (48, Codebook::Mcg),
        (40, Codebook::Mul1),
        (96, Codebook::Mul1),
        (128, Codebook::Mul1),
    ] {
        let (k, n) = (256, 384);
        let spec = LinearSpec::new(k, n, words, codebook)?;
        let mut seed = 42u32;
        let packed = (0..spec.words().context("checked fixture size")?)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 16) as u16
            })
            .collect::<Vec<_>>();
        let scales = |len| {
            (0..len)
                .map(|i| f16::from_f32(0.5 + 0.002 * i as f32).to_bits())
                .collect::<Vec<_>>()
        };
        let upload = PackedLinear::upload(&gpu, spec, &packed, &scales(k), &scales(n))?;
        let mut all = gpu.zeros(k * n)?;
        let mut span = gpu.zeros(k * 128)?;
        upload.reconstruct(&gpu, &mut all, 0..n)?;
        let all = gpu.download(&all)?;
        assert!(all.iter().all(|&word| f16::from_bits(word).is_finite()));
        assert!(
            all.iter()
                .any(|&word| f16::from_bits(word).to_f32().abs() > 0.01)
        );
        for offset in [0, 128, 256] {
            upload.reconstruct(&gpu, &mut span, offset..offset + 128)?;
            let actual = gpu.download(&span)?;
            for (source, decoded) in all.chunks_exact(n).zip(actual.chunks_exact(128)) {
                assert_eq!(&source[offset..offset + 128], decoded);
            }
        }
        if codebook == Codebook::Default {
            let mut legacy = gpu.zeros(k * n)?;
            gpu.exl3_reconstruct(
                &gpu.upload(&packed)?,
                &gpu.upload(&scales(k))?,
                &gpu.upload(&scales(n))?,
                &mut legacy,
                (k, n, words / 16),
            )?;
            assert_eq!(all, gpu.download(&legacy)?);
        }
        if codebook == Codebook::Mul1 && words >= 80 {
            let input = gpu.upload(&scales(k))?;
            let mut scores = gpu.zeros(n)?;
            let dense = gpu.upload(&all)?;
            gpu.gemm(&input, &dense, &mut scores, (1, k, n), true, false)?;
            let want = gpu.download(&scores)?;
            let mut partial = gpu.zeros(k / 128 * n)?;
            assert!(upload.try_decode(&gpu, &input, &mut scores, &mut partial)?);
            let actual = gpu.download(&scores)?;
            let (error, norm) =
                actual
                    .into_iter()
                    .zip(want)
                    .fold((0.0f32, 0.0f32), |(e, n), (a, w)| {
                        let (actual, expected) =
                            (f16::from_bits(a).to_f32(), f16::from_bits(w).to_f32());
                        (e + (actual - expected).powi(2), n + expected.powi(2))
                    });
            assert!(error < 0.0001 * norm, "EXL3 fused projection error");

            // A packed vocabulary head must retain FP32 scores, including across row panels.
            let values = (0..7 * k)
                .map(|i| f16::from_f32((i as f32 * 0.031).sin()).to_bits())
                .collect::<Vec<_>>();
            let input = gpu.upload(&values)?;
            let mut want = gpu.zeros::<f32>(7 * n)?;
            let mut got = gpu.zeros::<f32>(7 * n)?;
            let mut partial = gpu.zeros(PackedLinear::logit_workspace(spec, 7))?;
            gpu.gemm(&input, &dense, &mut want, (7, k, n), true, false)?;
            let want = gpu.download(&want)?;
            for rows in [1, 2, 4, 7] {
                upload.score_mul1(&gpu, &input, &mut got, &mut partial, rows)?;
                let actual = gpu.download(&got)?;
                let (error, norm) = actual[..rows * n]
                    .iter()
                    .zip(&want)
                    .fold((0.0, 0.0), |(e, s), (a, w)| {
                        (e + (a - w).powi(2), s + w.powi(2))
                    });
                assert!(error < 1e-9 * norm, "EXL3 packed FP32 logits differ");
            }
        }
    }
    Ok(())
}
