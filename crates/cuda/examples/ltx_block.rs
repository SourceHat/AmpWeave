use ampweave_core::ltx::{Checkpoint, Geometry, SplitRope, TimeRole};
use ampweave_cuda::native::{
    Gpu,
    ltx::{AttentionBias, AvBlock, AvBlockOptions, AvPrompt, HiddenLatents},
    ltx_time::{AvTime, ConditionedTime, TimeIndex},
    split_rope::DeviceAvRope,
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::json;
use std::{
    env,
    io::{self, BufWriter, Write},
    os::unix::net::UnixStream,
    path::Path,
};

fn fixture(n: usize, seed: usize, scale: f32) -> Vec<u16> {
    (0..n)
        .map(|i| bf16::from_f32((((i * 37 + i / 13 + seed) % 251) as f32 - 125.) * scale).to_bits())
        .collect()
}

fn rope_json(rotary: &SplitRope) -> serde_json::Value {
    json!({"layout": rotary.layout(), "pairs": rotary.pairs()})
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let compare_bias = args.first().is_some_and(|arg| arg == "--compare-bias");
    let (rope_only, socket, model) = match &args[usize::from(compare_bias)..] {
        [flag, models @ ..] if flag == "--rope-only" => (true, None, models),
        [flag, sock, models @ ..] if flag == "--socket" => (false, Some(sock), models),
        models => (false, None, models),
    };
    let [dit, video_vae, audio_vae] = model else {
        anyhow::bail!("expected denoiser, video VAE and audio VAE paths");
    };
    let pack = Checkpoint::open(Path::new(dit), Path::new(video_vae), Path::new(audio_vae))?;
    let video = Geometry::new(64, 64, 17)?;
    let audio = pack.audio_layout.geometry(17, 24)?;
    let vaudio = audio.shape[1];
    let rope = pack.rotary_tables(video, audio, 24)?;
    let rope_data = json!({
        "video": rope_json(&rope.video), "audio": rope_json(&rope.audio),
        "video_cross": rope_json(&rope.video_cross), "audio_cross": rope_json(rope.audio_cross()),
    });
    if rope_only {
        serde_json::to_writer(io::stdout().lock(), &rope_data)?;
        return Ok(());
    }
    let device = env::var("CUDA_VISIBLE_DEVICES").context("select the admitted device")?;
    ensure!(
        device.starts_with("GPU-") && !device.contains(','),
        "select one GPU UUID"
    );
    let g = Gpu::open_ampweave(&device)?;
    let device_rope = DeviceAvRope::upload(&g, &rope)?;
    let video_index = TimeIndex {
        slots: Some(g.upload(&[0, 1, 0])?),
        stride: 4,
        rows: video.video_tokens,
    };
    let audio_slots = (0..vaudio)
        .map(|r| u32::from(r % 3 == 1))
        .collect::<Vec<_>>();
    let audio_index = TimeIndex {
        slots: Some(g.upload(&audio_slots)?),
        stride: 1,
        rows: vaudio,
    };
    let clocks = pack
        .timestep_blocks()?
        .iter()
        .map(|spec| -> Result<_> {
            use TimeRole::*;
            let slots = if matches!(spec.role, VideoSelf | AudioSelf | VideoCross | AudioCross) {
                2
            } else {
                1
            };
            Ok(ConditionedTime {
                role: spec.role,
                embedded: None,
                modulation: g.upload(&fixture(spec.width * spec.parts * slots, 9, 1. / 1024.))?,
            })
        })
        .collect::<Result<_>>()?;
    let step = AvTime {
        video: video_index,
        audio: audio_index,
        clocks,
    };
    let vp = g.upload(&fixture(9 * pack.video_text_width, 19, 1. / 128.))?;
    let ap = g.upload(&fixture(6 * pack.audio_text_width, 23, 1. / 128.))?;
    let vp_mask = g.upload(&[0., 0., -1.5, 0., 0., 0., -6., 0., -100.])?;
    let ap_mask = g.upload(
        &(0..vaudio * 6)
            .map(|x| if x % 7 == 2 { -4. } else { 0. })
            .collect::<Vec<_>>(),
    )?;
    let guide = g.upload(&[-0.5f32, -100., -2.])?;
    let mut samples = Vec::new();
    let mut wide_samples = Vec::new();
    let mut audio_value_probe = Vec::new();
    for layer in [0, pack.layers - 1] {
        let mut block = AvBlock::load(&g, &pack, layer)?;
        let mut work = block.workspace(&g, 5)?;
        for wide in [false, true]
            .into_iter()
            .take(1 + usize::from(compare_bias))
        {
            if compare_bias {
                block.probe_wide_bias(wide);
            }
            for case in 0..4 {
                let mut state = HiddenLatents {
                    video: g.upload(&fixture(
                        video.video_tokens * pack.video.width,
                        13,
                        1. / 128.,
                    ))?,
                    audio: g.upload(&fixture(vaudio * pack.audio.width, 17, 1. / 128.))?,
                };
                let mut p = AvPrompt {
                    video: &vp,
                    audio: &ap,
                    video_bias: AttentionBias::None,
                    audio_bias: AttentionBias::None,
                };
                if !wide && layer == 0 && case == 2 {
                    for stage in block.probe_audio_value(&g, &state.audio, &step, &mut work)? {
                        audio_value_probe.push(g.download(&stage)?);
                    }
                }
                let mut opts = AvBlockOptions::default();
                match case {
                    1 => {
                        opts.video_self_bias = AttentionBias::Guide {
                            first: 7,
                            log_weights: &guide,
                        };
                        p.video_bias = AttentionBias::Keys(&vp_mask);
                        p.audio_bias = AttentionBias::Matrix(&ap_mask);
                    }
                    2 => {
                        opts.value_only_self_attention = true;
                        opts.video_to_audio = false;
                    }
                    3 => {
                        opts.audio = false;
                        opts.audio_to_video = false;
                    }
                    _ => (),
                }
                block.apply(&g, &mut state, p, &step, &device_rope, opts, &mut work)?;
                let arm = if wide {
                    &mut wide_samples
                } else {
                    &mut samples
                };
                arm.push(json!({"layer": layer, "case": case,
                             "video": g.download(&state.video)?, "audio": g.download(&state.audio)?}));
            }
        }
    }
    let output = json!({"samples": samples, "wide_samples": wide_samples, "audio_value_probe": audio_value_probe, "ropes": rope_data});
    if let Some(socket) = socket {
        let mut sink = BufWriter::new(UnixStream::connect(socket)?);
        serde_json::to_writer(&mut sink, &output)?;
        sink.flush()?;
    } else {
        serde_json::to_writer(io::stdout().lock(), &output)?;
    }
    Ok(())
}
