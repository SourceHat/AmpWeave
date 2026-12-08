use ampweave_core::minimax_h3::DenoiseTime;
use ampweave_cuda::native::{
    Gpu,
    minimax_h3::{AudioCarry, FlowUpdate, flow_update, model_latents},
};
use anyhow::{Result, ensure};
use serde_json::json;
use std::{env, io};

fn words(seed: usize) -> Vec<f32> {
    (0..4097)
        .map(|i| (((i * 73 + i / 17 * 19 + seed) % 2053) as f32 - 1026.) * (1. / 768.))
        .collect()
}

fn main() -> Result<()> {
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some()
            && device.starts_with("GPU-")
            && !device.contains(','),
        "expected one managed GPU"
    );
    let g = Gpu::open_ampweave(&device)?;
    let y = g.upload(&words(53))?;
    let noise = g.upload(&words(71))?;
    let mut result = Vec::new();
    for (mode, sigma, next) in [
        ("euler", 1., 0.75),
        ("euler", 0.001938, 0.),
        ("video", 0.75, 0.38),
        ("video", 0.42, 0.),
        ("audio", 1., 0.75),
        ("audio", 0.75, 0.38),
        ("audio", 0.42, 0.),
    ] {
        let mut x = g.upload(&words(19))?;
        let carry = (mode == "audio")
            .then(|| {
                AudioCarry::at(DenoiseTime {
                    sigma,
                    video_shift: 12.,
                    audio_shift: 3.,
                    visual_reference: 0.999,
                    audio_reference: 1.,
                })
            })
            .transpose()?;
        let input = g.download(&model_latents(&g, &x, carry)?)?;
        let update = if mode == "euler" {
            FlowUpdate::Euler
        } else {
            FlowUpdate::Renoise {
                noise: (next > 0.).then_some(&noise),
                audio: carry,
            }
        };
        flow_update(&g, &mut x, &y, (sigma, next), update)?;
        result.push(json!({"mode":mode,"sigma":sigma,"next":next,
                           "input":input,"latent":g.download(&x)?}));
    }
    serde_json::to_writer(io::stdout().lock(), &result)?;
    Ok(())
}
