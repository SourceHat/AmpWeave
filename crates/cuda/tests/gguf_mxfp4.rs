#![cfg(feature = "native")]

use ampweave_core::gguf::WeightType;
use ampweave_cuda::native::{Gpu, gguf::PackedLinear};
use anyhow::{Result, ensure};
use half::f16;

#[test]
#[ignore = "needs one Meshify-admitted CUDA device"]
fn gguf_mxfp4_dequant_and_dot_match_reference() -> Result<()> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','), "one admitted UUID required");
    let gpu = Gpu::open_ampweave(&uuid)?;
    let (k, n) = (32, 3);
    let codes = [0x10u8; 16];
    let mut packed = Vec::with_capacity(n * 17);
    for col in 0..n {
        packed.push(127 + col as u8);
        packed.extend(codes);
    }
    let weight = PackedLinear::upload(&gpu, WeightType::MxFp4, k, n, &packed)?;
    let mut dense = gpu.zeros(k * n)?;
    weight.dequant(&gpu, &mut dense)?;
    let dense_host = gpu.download(&dense)?;
    let scale = [1.0f32, 2.0, 4.0];
    for col in 0..n {
        for row in 0..16 {
            assert_eq!(dense_host[col * k + row], f16::from_f32(0.).to_bits());
            assert_eq!(dense_host[col * k + 16 + row], f16::from_f32(scale[col] * 0.5).to_bits());
        }
    }
    let input: Vec<u16> = (0..k).map(|i| f16::from_f32((i as f32) * 0.125).to_bits()).collect();
    let x = gpu.upload(&input)?;
    let mut out = gpu.zeros::<f32>(n)?;
    weight.apply(&gpu, &x, &mut out, 1, &mut dense)?;
    let actual = gpu.download(&out)?;
    let sum: f32 = (16..32).map(|i| (i as f32 * 0.125) * 0.5).sum();
    for (col, &got) in actual.iter().enumerate() {
        assert!((got - sum * scale[col]).abs() < 0.01, "column {col}: {got} vs {}", sum * scale[col]);
    }
    Ok(())
}
