use ampweave_core::ltx::{Checkpoint, TimeRole};
use ampweave_cuda::native::{
    Gpu,
    ltx_modulation::{AffineMode, BlockTables},
    ltx_time::{AvTime, ConditionedTime, TimeIndex},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::json;
use std::{env, path::Path};

fn fixture(n: usize, seed: usize) -> Vec<u16> {
    (0..n)
        .map(|i| bf16::from_f32((((i * 37 + i / 13 + seed) % 251) as f32 - 125.) / 128.).to_bits())
        .collect()
}

fn main() -> Result<()> {
    let device = env::var("CUDA_VISIBLE_DEVICES").context("select the admitted device")?;
    ensure!(
        device.starts_with("GPU-") && !device.contains(','),
        "select one GPU UUID"
    );
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [dit, video, audio] = args.as_slice() else {
        anyhow::bail!("expected denoiser, video VAE and audio VAE paths");
    };
    let p = Checkpoint::open(Path::new(dit), Path::new(video), Path::new(audio))?;
    let g = Gpu::open_ampweave(&device)?;
    let specs = p.timestep_blocks()?;
    use TimeRole::*;
    let video = TimeIndex {
        slots: Some(g.upload(&[0, 1, 0])?),
        stride: 4,
        rows: 12,
    };
    let audio = TimeIndex {
        slots: Some(g.upload(&[1, 0, 1, 0, 1])?),
        stride: 1,
        rows: 5,
    };
    let profile = |role| match role {
        VideoSelf | VideoCross => (2, 3, 5),
        AudioSelf | AudioCross => (2, 1, 3),
        _ => (1, 0, 4),
    };
    let clocks = specs
        .iter()
        .map(|spec| -> Result<_> {
            let (slots, _, _) = profile(spec.role);
            Ok(ConditionedTime {
                role: spec.role,
                embedded: None,
                modulation: g.upload(&fixture(spec.width * spec.parts * slots, 9))?,
            })
        })
        .collect::<Result<_>>()?;
    let time = AvTime {
        video,
        audio,
        clocks,
    };
    let mut blocks = Vec::new();
    for block in [0, p.layers - 1] {
        let weights = BlockTables::load(&g, &p, block)?;
        let mods = weights.prepare(&g, &time)?;
        let mut roles = Vec::new();
        for spec in &specs {
            let (slots, first, rows) = profile(spec.role);
            let m = mods.get(spec.role)?;
            let n = rows * spec.width;
            let (transform, residual) = match spec.role {
                VideoSelf => (Some(([6, 7], AffineMode::FusedRms)), Some((8, false))),
                AudioSelf => (Some(([0, 1], AffineMode::StagedRms)), Some((2, true))),
                VideoPrompt | AudioPrompt => (Some(([0, 1], AffineMode::NoNorm)), None),
                VideoCross => (
                    Some((
                        if block == 0 { [1, 0] } else { [3, 2] },
                        AffineMode::FusedRms,
                    )),
                    None,
                ),
                AudioCross => (
                    Some((
                        if block == 0 { [1, 0] } else { [3, 2] },
                        AffineMode::StagedRms,
                    )),
                    None,
                ),
                AudioToVideoGate | VideoToAudioGate => (None, Some((0, true))),
            };
            let mut source = g.upload(&fixture(n, 13))?;
            let normalized = if let Some((parts, mode)) = transform {
                let mut output = g.upload(&vec![0u16; n])?;
                m.transform(&g, first, &source, &mut output, parts, mode)?;
                Some(json!({"parts":parts,"mode":mode as u32,"values":g.download(&output)?}))
            } else {
                None
            };
            let gated = if let Some((part, fused)) = residual {
                let branch = g.upload(&fixture(n, 41))?;
                m.add_residual(&g, first, &mut source, &branch, part, fused)?;
                Some(json!({"part":part,"fused":fused,"values":g.download(&source)?}))
            } else {
                None
            };
            roles.push(json!({
                "role":spec.role,"width":spec.width,"parts":spec.parts,"slots":slots,
                "first":first,"rows":rows,"merged":g.download(m.compact())?,
                "normalized":normalized,"gated":gated,
            }));
        }
        blocks.push(json!({"layer":block,"roles":roles}));
    }
    println!("{}", json!({"blocks":blocks}));
    Ok(())
}
