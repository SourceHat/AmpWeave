use super::*;
use crate::native::deepseek::draft::{context_norm, norm};

#[test]
#[ignore = "requires one Meshify-admitted GPU"]
fn draft_rows_preserve_range_and_rms_epsilon() -> Result<()> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    let gpu = Gpu::open_ampweave(&uuid)?;
    let peaks = [
        0.,
        65280.,
        -65536.,
        274432.,
        bf16::MAX.to_f32(),
        f32::INFINITY,
        f32::NAN,
    ];
    let expected = [1., 1., 0.5, 0.125, 2f32.powi(-112), 1., 1.];
    let width = 15360;
    let rows = peaks.len();
    let mut host = vec![bf16::from_f32(-0.625).to_bits(); rows * width];
    for (i, &peak) in peaks.iter().enumerate() {
        host[(i + 1) * width - 1] = bf16::from_f32(peak).to_bits();
    }
    let x = gpu.upload(&host)?;
    let mut work = PackedWorkspace::new(&gpu, &[], rows, width, 1)?;
    let mut scales = gpu.zeros::<f32>(rows)?;
    work.draft_input(&gpu, &x, &mut scales, rows, width)?;
    ensure!(
        gpu.download(&scales)? == expected,
        "incorrect DSpark row scales"
    );
    for (i, &actual) in gpu.download(&work.input)?.iter().enumerate() {
        let value = bf16::from_bits(host[i]).to_f32() * expected[i / width];
        let reference = f16::from_f32(value);
        ensure!(
            actual == reference.to_bits() || reference.is_nan() && f16::from_bits(actual).is_nan(),
            "incorrect range conversion"
        );
    }
    // With small projected values an unadjusted epsilon changes the answer.
    let gamma = gpu.upload(&[bf16::ONE.to_bits(); 4])?;
    let mut plain = Vec::new();
    let mut scaled = Vec::new();
    for s in expected[..4].iter().copied() {
        for x in [0., 0.00025, -0.0005, 0.001] {
            plain.push(bf16::from_f32(x).to_bits());
            scaled.push(bf16::from_f32(x * s).to_bits());
        }
    }
    let mut plain = gpu.upload(&plain)?;
    let mut scaled = gpu.upload(&scaled)?;
    norm(&gpu, &mut plain, &gamma, 4, 1e-6)?;
    context_norm(&gpu, &mut scaled, &gamma, &scales, 4, 1e-6)?;
    ensure!(
        gpu.download(&plain)? == gpu.download(&scaled)?,
        "incorrect RMS correction"
    );
    Ok(())
}
