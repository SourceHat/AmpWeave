use ampweave_core::minimax_h3::{
    DenoiseLayout, DenoiseTime, DenoiserPack, Keyframe, LatentVideo, Mode, ReferenceLatents,
};
use ampweave_cuda::native::{
    Gpu,
    minimax_h3::{DenoiseGeometry, OutputHeads},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde::Serialize;
use std::{env, io, path::Path};

#[derive(Serialize)]
struct Case {
    sigma: f32,
    chunk: usize,
    masked: bool,
    video: Vec<f32>,
    audio: Option<Vec<f32>>,
}

fn main() -> Result<()> {
    let checkpoint = env::args_os().nth(1).context("expected CHECKPOINT")?;
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some()
            && device.starts_with("GPU-")
            && !device.contains(','),
        "expected one managed GPU"
    );
    let gpu = Gpu::open_ampweave(&device)?;
    gpu.full_precision_reduction(true)?;
    let pack = DenoiserPack::open(Path::new(&checkpoint))?;
    let geometry = DenoiseGeometry::load(&gpu, &pack)?;
    let output = OutputHeads::load(&gpu, &pack)?;
    let stereo = matches!(pack.mode, Mode::Video);
    let text = 19;
    let keyframes = [Keyframe {
        pixel_frame: 8,
        visual_frames: 1,
        audio_frames: 4,
    }];
    let video = LatentVideo {
        frames: if stereo { 3 } else { 1 },
        height: 12,
        width: 16,
    };
    let audio = if stereo { 17 } else { 0 };
    let layout = DenoiseLayout::new(
        text,
        video,
        audio,
        if stereo { &keyframes } else { &[] },
        &[ReferenceLatents::Image {
            height: 10,
            width: 8,
        }],
    )?;
    let tags: Vec<_> = (0..text).map(|i| u8::from(i % 5 != 0)).collect();
    let x = (0..layout.positions().len() * DenoiserPack::HIDDEN)
        .map(|i| {
            bf16::from_f32((((i * 113 + (i / 533) * 11) % 251) as f32 - 125.) / 128.).to_bits()
        })
        .collect::<Vec<_>>();
    let x = gpu.upload(&x)?;

    let image = pack.pdd_sigmas().unwrap_or(&[]);
    let mut schedules = Vec::new();
    let flow = [1., 0.5327739, 0.23, 0.];
    if stereo {
        schedules.extend([
            (flow[1], &flow[..], 2048, false),
            (flow[1], &flow[..], 13, true),
        ]);
    } else {
        ensure!(
            image.len() > 4,
            "fixture requires a PDD bank with multiple heads"
        );
    }
    let full = image.iter().map(|&s| s as f32).collect::<Vec<_>>();
    let coarse = if stereo {
        vec![]
    } else {
        vec![full[0], full[3], full[5], *full.last().unwrap()]
    };
    if !stereo {
        schedules.extend(
            full[..full.len() - 1]
                .iter()
                .map(|&s| (s, &full[..], 2048, false)),
        );
        schedules.extend(
            coarse[..coarse.len() - 1]
                .iter()
                .map(|&s| (s, &coarse[..], 13, false)),
        );
    }
    let video_mask = (0..video.frames * (video.height / 2) * (video.width / 2))
        .map(|i| [1., 0.75, 0., 0.5, 1.][i % 5])
        .collect::<Vec<_>>();
    let audio_mask = (0..audio * 2)
        .map(|i| [0.25, 1., 0.5, 0.][i % 4])
        .collect::<Vec<_>>();
    let mut cases = Vec::with_capacity(schedules.len());
    for (sigma, schedule, chunk, masked) in schedules {
        let time = DenoiseTime {
            sigma,
            video_shift: 12.,
            audio_shift: 3.,
            visual_reference: 0.999,
            audio_reference: 1.,
        };
        let plan = layout.time_plan(
            time,
            Some(&tags),
            masked.then_some(&video_mask[..]),
            masked.then_some(&audio_mask[..]),
        )?;
        let condition = geometry.prepare(&gpu, layout.positions(), &plan.times, &plan.rows)?;
        let predict = output.project(&gpu, &x, &condition, &layout, (time, schedule), chunk)?;
        cases.push(Case {
            sigma,
            chunk,
            masked,
            video: gpu.download(&predict.video)?,
            audio: predict
                .audio
                .as_ref()
                .map(|a| gpu.download(a))
                .transpose()?,
        });
    }
    serde_json::to_writer(io::stdout().lock(), &cases)?;
    Ok(())
}
