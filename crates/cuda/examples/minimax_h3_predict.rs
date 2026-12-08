use ampweave_core::{
    minimax_h3::{
        DenoiseLayout, DenoiseTime, DenoiserPack, Keyframe, LatentVideo, Mode, ReferenceLatents,
        image_sigmas, pika_sigmas,
    },
    model::WeightArchive,
};
use ampweave_cuda::native::{
    Gpu,
    minimax_h3::{
        LatentPacking, MediaDenoiser, MediaLatents, SamplingRequest, StaticRows, TargetRows,
    },
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use half::bf16;
use serde_json::json;
use std::{env, io, path::Path};

fn data(words: usize, seed: usize) -> Vec<f32> {
    (0..words)
        .map(|i| (((i * 43 + i / 29 * 13 + seed) % 241) as f32 - 120.) / 256.)
        .collect()
}

fn video(g: &Gpu, shape: LatentVideo, seed: usize) -> Result<CudaSlice<f32>> {
    let raw = g.upload(&data(24 * shape.frames * shape.height * shape.width, seed))?;
    LatentPacking::Video(shape).pack(g, &raw)
}

fn audio(g: &Gpu, frames: usize, seed: usize) -> Result<CudaSlice<f32>> {
    LatentPacking::Stereo { frames }.pack(g, &g.upload(&data(64 * frames, seed))?)
}

fn state_crc(data: &[u16]) -> u32 {
    let table: [u32; 256] =
        std::array::from_fn(|i| (0..8).fold(i as u32, |c, _| (c >> 1) ^ (0xedb8_8320 * (c & 1))));
    !data
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .fold(!0, |c, b| (c >> 8) ^ table[((c as u8) ^ b) as usize])
}

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    ensure!(
        (1..=2).contains(&args.len()),
        "expected CHECKPOINT [ADAPTER]"
    );
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some()
            && device.starts_with("GPU-")
            && !device.contains(','),
        "expected one managed GPU"
    );
    let mut g = Gpu::open_ampweave(&device)?;
    g.full_precision_reduction(true)?;
    let pack = DenoiserPack::open(Path::new(&args[0]))?;
    let stereo = matches!(pack.mode, Mode::Video);
    g.set_reference_image_attention(true)?;
    let adapter = args
        .get(1)
        .map(|file| {
            let file = Path::new(file);
            WeightArchive::open_shard(
                file.parent().context("missing adapter directory")?,
                file.file_name()
                    .and_then(|s| s.to_str())
                    .context("invalid adapter filename")?,
            )
        })
        .transpose()?;
    let denoiser = MediaDenoiser::load(&g, &pack, adapter.as_ref())?;
    let text = 19;
    let current = LatentVideo {
        frames: if stereo { 3 } else { 1 },
        height: 11,
        width: 15,
    };
    let shape = LatentPacking::padded_video(current)?;
    let still = LatentVideo {
        frames: 1,
        height: 10,
        width: 8,
    };
    let keyframe = LatentVideo { frames: 1, ..shape };
    let a = 17;
    let keys = [Keyframe {
        pixel_frame: 8,
        visual_frames: 1,
        audio_frames: 4,
    }];
    let layout = DenoiseLayout::new(
        text,
        shape,
        if stereo { a } else { 0 },
        if stereo { &keys } else { &[] },
        &[ReferenceLatents::Image {
            height: still.height,
            width: still.width,
        }],
    )?;
    let tags = (0..text).map(|n| u8::from(n % 5 != 0)).collect::<Vec<_>>();
    let time = |sigma| DenoiseTime {
        sigma,
        video_shift: 12.,
        audio_shift: 3.,
        visual_reference: if stereo { 1. } else { 0.999 },
        audio_reference: 1.,
    };
    let s = [1., 0.75];
    let plan = s.map(|s| layout.sampler_time_plan(time(s), Some(&tags), None, None));
    let [first, second] = plan;
    let (first, second) = (first?, second?);
    let chunk = 2048;
    let refined = denoiser.refine_text(&g, &g.upload(&data(text * 5120, 23))?, chunk)?;
    let mut refs = Vec::new();
    if stereo {
        refs.extend(g.download(&video(&g, keyframe, 31)?)?);
    }
    refs.extend(g.download(&video(&g, still, 41)?)?);
    let refs = g.upload(&refs)?;
    let audio_ref = stereo.then(|| audio(&g, 4, 47)).transpose()?;
    let mut session = denoiser.prepare(
        &g,
        layout,
        StaticRows {
            text: &refined,
            video: Some(&refs),
            audio: audio_ref.as_ref(),
        },
        &first.1,
        chunk,
    )?;
    let sigmas = pack
        .pdd_sigmas()
        .map(|g| g.iter().map(|&v| v as f32).collect())
        .unwrap_or_else(|| vec![1., 0.75, 0.37, 0.]);
    let mut cases = Vec::new();
    let tracing = env::var_os("AMPWEAVE_H3_TRACE").is_some();
    let mut saved = None;
    let mut repeat = false;
    for i in [0, 1, 0] {
        let vid = video(&g, current, 51 + i * 11)?;
        let aud = stereo.then(|| audio(&g, a, 71 + i * 7)).transpose()?;
        let mut start = None;
        let mut layers = Vec::new();
        let plan = if i == 0 { &first } else { &second };
        let result = session.predict_observed(
            TargetRows {
                video: &vid,
                audio: aud.as_ref(),
            },
            &plan.1,
            (plan.0, &sigmas),
            |stage, state| {
                if stage.is_none() {
                    start = Some(g.download(state)?);
                } else if tracing && i == 1 {
                    layers.push(state_crc(&g.download(state)?));
                }
                Ok(())
            },
        )?;
        let convert = |p: LatentPacking, rows: &CudaSlice<f32>| -> Result<Vec<f32>> {
            let data = p.unpack(&g, rows)?;
            Ok(g.download(&data)?
                .into_iter()
                .map(|x| -bf16::from_f32(x).to_f32())
                .collect())
        };
        let video_out = convert(LatentPacking::Video(current), &result.video)?;
        let audio_out = result
            .audio
            .as_ref()
            .map(|r| convert(LatentPacking::Stereo { frames: a }, r))
            .transpose()?;
        match &saved {
            Some((v, a)) if i == 0 => {
                repeat = v == &video_out && a == &audio_out;
            }
            _ => {
                if i == 0 {
                    saved = Some((video_out.clone(), audio_out.clone()));
                }
                cases.push(json!({"sigma":s[i],"assembled":start,"layers":layers,
                    "video":video_out,"audio":audio_out}));
            }
        }
    }
    let sampled = if env::var_os("AMPWEAVE_H3_SAMPLE").is_some() {
        let sigmas = if stereo {
            pika_sigmas(12.)?.to_vec()
        } else {
            image_sigmas(pack.pdd_sigmas().context("missing Image sigma grid")?, 6)?
        };
        let latent = |vseed, aseed| -> Result<MediaLatents> {
            Ok(MediaLatents {
                video: g.upload(&data(
                    24 * current.frames * current.height * current.width,
                    vseed,
                ))?,
                audio: stereo.then(|| g.upload(&data(64 * a, aseed))).transpose()?,
            })
        };
        let result = session.sample(
            latent(79, 91)?,
            SamplingRequest {
                video: current,
                time: time(1.),
                sigmas: &sigmas,
                text_tags: Some(&tags),
            },
            |i| latent(101 + i * 3, 111 + i * 5),
            || Ok(()),
        )?;
        Some(
            json!({"steps":sigmas.len()-1,"video":g.download(&result.video)?,
                    "audio":result.audio.as_ref().map(|x|g.download(x)).transpose()?}),
        )
    } else {
        None
    };
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({"refined":g.download(&refined)?,"cases":cases,"repeat":repeat,"sampled":sampled}),
    )?;
    Ok(())
}
