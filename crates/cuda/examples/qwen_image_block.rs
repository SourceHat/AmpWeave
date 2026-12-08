//! Execute one original Qwen Image transformer block for the numeric verifier.
use ampweave_core::qwen_image::{Checkpoint, JointLayout, LatentShape};
use ampweave_cuda::native::{
    Gpu,
    qwen_image::{DenoiserAttention, DenoiserBlock},
};
use anyhow::{Context, Result};
use half::bf16;
use std::{collections::BTreeMap, io, path::PathBuf};

fn data(words: usize, mul: usize, modulus: usize, scale: f32) -> Vec<u16> {
    (0..words)
        .map(|i| {
            bf16::from_f32(((i * mul % modulus) as f32 - (modulus / 2) as f32) / scale).to_bits()
        })
        .collect()
}

fn main() -> Result<()> {
    let root = PathBuf::from(std::env::args_os().nth(1).context("model directory")?);
    let model = Checkpoint::open(&root)?;
    let cfg = &model.geometry;
    let gpu = Gpu::open_ampweave(&std::env::var("CUDA_VISIBLE_DEVICES")?)?;
    gpu.full_precision_reduction(true)?;
    let block = DenoiserBlock::load(&gpu, &model.transformer, cfg, 0)?;
    let layout = JointLayout::new(
        &[
            false, false, true, true, true, true, true, true, false, false, false,
        ],
        Some(&[
            true, true, true, true, true, true, true, true, false, true, false,
        ]),
        &[LatentShape::new(4, 4)?, LatentShape::new(2, 4)?],
        LatentShape::new(4, 10)?,
    )?;
    let plan = DenoiserAttention::new(layout.attention_layout(), cfg.num_attention_heads)?;
    let all = layout.rotary(cfg.axes_dims_rope)?;
    let pairs = cfg.attention_head_dim / 2;
    let rotary = plan
        .layout()
        .rows()
        .iter()
        .flat_map(|&row| {
            all[row * pairs..(row + 1) * pairs]
                .iter()
                .flatten()
                .copied()
        })
        .collect::<Vec<_>>();
    let width = cfg.num_attention_heads * cfg.attention_head_dim;
    let mut x = gpu.upload(&data(plan.layout().rows().len() * width, 127, 1009, 512.))?;
    let modulation = gpu.upload(&data(8 * width, 149, 499, 512.))?;
    let rotary = gpu.upload(&rotary)?;
    let stdout = io::stdout().lock();
    if std::env::args().nth(2).as_deref() == Some("trace") {
        let mut stages = BTreeMap::new();
        block.observe_joint(&gpu, &plan, &mut x, &modulation, &rotary, |name, values| {
            stages.insert(name, gpu.download(values)?);
            Ok(())
        })?;
        stages.insert("output", gpu.download(&x)?);
        serde_json::to_writer(stdout, &stages)?;
    } else {
        block.forward_joint(&gpu, &plan, &mut x, &modulation, &rotary)?;
        serde_json::to_writer(stdout, &gpu.download(&x)?)?;
    }
    Ok(())
}
