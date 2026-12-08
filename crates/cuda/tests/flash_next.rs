#![cfg(feature = "native")]

use ampweave_core::flash_next::{NgramLayout, PackedRows};
use ampweave_cuda::native::{
    Gpu,
    flash_next::{ExpertRoutes, NgramExpand},
};
use anyhow::{Result, ensure};
use half::f16;

#[test]
#[ignore = "needs one Meshify-admitted CUDA device"]
fn expands_packed_ngram_rows_in_original_order() -> Result<()> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one GPU UUID"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    const WIDTH: usize = 160;
    let bias = (0..2 * WIDTH)
        .map(|i| f16::from_f32((i as f32 - 150.) * 0.0019).to_bits())
        .collect::<Vec<_>>();
    for bits in [3, 6] {
        let stride = 1 + WIDTH * bits / 16;
        let mut seed = 42_u32;
        let words = (0..3 * stride)
            .map(|i| {
                if i.is_multiple_of(stride) {
                    f16::from_f32(0.35 + 0.2 * (i / stride) as f32).to_bits()
                } else {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 16) as u16
                }
            })
            .collect::<Vec<_>>();
        let inverse = vec![0, 2, 1, 2, 0, 2];
        let layout = NgramLayout {
            layer: 0,
            rows: 3,
            channels_per_head: WIDTH,
            heads: 2,
            ngram_size: 2,
            bits_per_channel: bits,
            stored_bytes: (words.len() * 2) as u64,
        };
        let packed = PackedRows { words, inverse };
        let expand = NgramExpand::new(&gpu, &layout, &bias)?;
        let actual = gpu.download(&expand.expand(&gpu, &packed)?)?;
        let mut expected = Vec::new();
        for (request, &row) in packed.inverse.iter().enumerate() {
            let raw = &packed.words[row as usize * stride..][..stride];
            let scale = f16::from_bits(raw[0]).to_f32();
            for channel in 0..WIDTH {
                // Direct bit indexing is independent of the kernel's chunk extraction.
                let mut state = 0u16;
                for bit in 0..16 {
                    let source = ((WIDTH + channel - bit / bits) % WIDTH) * bits + bit % bits;
                    state |= ((raw[1 + source / 16] >> (source % 16)) & 1) << bit;
                }
                let bytes = u32::from(state).wrapping_mul(0x83dcd12d).to_le_bytes();
                let sum: u32 = bytes.into_iter().map(u32::from).sum();
                let code = f16::from_f32(
                    (1024 + sum) as f32 * f16::from_bits(0x1eee).to_f32()
                        + f16::from_bits(0xc931).to_f32(),
                );
                let add = f16::from_bits(bias[(request % 2) * WIDTH + channel]).to_f32();
                expected.push(f16::from_f32(code.to_f32() * scale + add).to_bits());
            }
        }
        ensure!(
            actual == expected,
            "Flash Next n-gram decoder differs at {bits} bits"
        );
    }
    Ok(())
}

#[test]
#[ignore = "needs one Meshify-admitted CUDA device"]
fn softmax_selects_and_normalizes_ten_of_512_experts() -> Result<()> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one GPU UUID"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    let (rows, experts, top) = (3, 512, 10);
    let mut data = (0..rows * experts)
        .map(|i| ((i * 239 % 1019) as f32) * 0.037 - (i / experts) as f32 * 9000.)
        .collect::<Vec<_>>();
    for i in [2, 15, 91] {
        data[i] = 50.;
    }
    let logits = gpu.upload(&data)?;
    let mut out = ExpertRoutes::new(&gpu, rows, experts, top)?;
    out.select(&gpu, &logits, rows)?;
    let ids = gpu.download(&out.ids)?;
    let weights = gpu.download(&out.weights)?;
    for (r, values) in data.chunks_exact(experts).enumerate() {
        let mut order = (0..experts).collect::<Vec<_>>();
        order.sort_by(|&a, &b| values[b].total_cmp(&values[a]).then(a.cmp(&b)));
        let want = &order[..top];
        let got = &ids[r * top..][..top];
        ensure!(
            got.iter().map(|&x| x as usize).eq(want.iter().copied()),
            "expert order differs"
        );
        let exp = |i| (f64::from(values[i]) - f64::from(values[want[0]])).exp();
        let sum = want.iter().map(|&i| exp(i)).sum::<f64>();
        let error = weights[r * top..][..top]
            .iter()
            .zip(want)
            .map(|(&p, &i)| (f64::from(p) - exp(i) / sum).abs())
            .fold(0., f64::max);
        ensure!(error < 1e-6, "expert probability error {error}");
    }
    Ok(())
}
