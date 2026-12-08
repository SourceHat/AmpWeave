//! Replay one MiniMax H3 Image step using the reference model's actual inputs.
use ampweave_core::minimax_h3::{
    DenoiseLayout, DenoiseTime, DenoiserPack, LatentVideo, Mode, TimePlan,
};
use ampweave_cuda::native::{
    Gpu,
    minimax_h3::{
        BlockKind, DenoiseGeometry, DenoiserBlock, DenoiserWorkspace, FlowUpdate, LatentPacking,
        MediaDenoiser, StaticRows, TargetRows, flow_update, model_latents,
    },
};
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::BTreeMap, env, io, path::Path};

#[derive(Deserialize)]
struct Fixture {
    latent_size: [usize; 2],
    sigmas: Vec<f32>,
    timestep: f32,
    tags: Option<Vec<u8>>,
    text: Vec<u16>,
    input: Vec<f32>,
    packed: Vec<u16>,
    layers: Vec<u32>,
    prediction: Vec<f32>,
    state: Vec<f32>,
    updated: Vec<f32>,
    probe: Option<BlockProbe>,
}

#[derive(Deserialize)]
struct BlockProbe {
    index: usize,
    initial: Vec<u16>,
    stages: BTreeMap<String, Vec<u16>>,
}

fn crc(words: &[u16]) -> u32 {
    let table: [u32; 256] =
        std::array::from_fn(|i| (0..8).fold(i as u32, |c, _| (c >> 1) ^ (0xedb8_8320 * (c & 1))));
    !words
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .fold(!0, |c, byte| (c >> 8) ^ table[((c as u8) ^ byte) as usize])
}

fn metrics(x: &[f32], y: &[f32]) -> Result<Value> {
    ensure!(
        x.len() == y.len() && x.iter().chain(y).all(|v| v.is_finite()),
        "incompatible MiniMax predictions"
    );
    let (mut err, mut norm, mut max_abs, mut differing) = (0., 0., 0., 0);
    for (&a, &b) in x.iter().zip(y) {
        let (a, b) = (f64::from(a), f64::from(b));
        let d = (a - b).abs();
        err += d * d;
        norm += b * b;
        max_abs = f64::max(max_abs, d);
        differing += usize::from(a != b);
    }
    Ok(json!({
        "values": x.len(), "differing": differing, "max_abs": max_abs,
        "relative_rms": (err / norm.max(f64::MIN_POSITIVE)).sqrt(),
    }))
}

fn words(xs: &[u16]) -> Vec<f32> {
    xs.iter()
        .map(|&v| f32::from_bits(u32::from(v) << 16))
        .collect()
}

fn replay_block(
    g: &Gpu,
    pack: &DenoiserPack,
    layout: &DenoiseLayout,
    plan: &TimePlan,
    probe: &BlockProbe,
) -> Result<()> {
    let rows = layout.positions().len();
    let geometry = DenoiseGeometry::load(g, pack)?;
    let condition = geometry.prepare(g, layout.positions(), &plan.times, &plan.rows)?;
    let mut work = DenoiserWorkspace::new(g, rows, 2048, plan.times.len(), 0)?;
    let block = DenoiserBlock::load(g, pack, BlockKind::Denoise(probe.index), None)?;
    let mut state = g.upload(&probe.initial)?;
    let mut results = Vec::new();
    block.replay(
        g,
        &mut state,
        Some(&condition),
        &mut work,
        |name, row, mut view| {
            let Some(expected) = probe.stages.get(name) else {
                return Ok(());
            };
            ensure!(
                row == 0 && view.len() == expected.len(),
                "incomplete block fixture"
            );
            let actual = g.download_view(&view)?;
            results.push(
                json!({"stage": name, "metrics": metrics(&words(&actual), &words(expected))?}),
            );
            if actual != *expected {
                g.upload_view(expected, &mut view)?;
            }
            Ok(())
        },
    )?;
    ensure!(
        results.len() == probe.stages.len(),
        "unused block fixture values"
    );
    println!(
        "{}",
        json!({"rows": rows, "layer": probe.index, "anchored_stages": results})
    );
    Ok(())
}

fn main() -> Result<()> {
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        device.starts_with("GPU-") && !device.contains(','),
        "select one GPU"
    );
    let mut args = env::args_os().skip(1);
    let file = args
        .next()
        .ok_or_else(|| anyhow::anyhow!("expected H3 Image checkpoint"))?;
    ensure!(args.next().is_none(), "expected one H3 Image checkpoint");
    let pack = DenoiserPack::open(Path::new(&file))?;
    ensure!(
        matches!(pack.mode, Mode::Image),
        "expected an Image checkpoint"
    );
    let f: Fixture = serde_json::from_reader(io::stdin().lock())?;
    let [height, width] = f.latent_size;
    let shape = LatentVideo {
        frames: 1,
        height,
        width,
    };
    let hidden = DenoiserPack::HIDDEN;
    let rows = f.text.len() / hidden;
    ensure!(
        height <= 32
            && width <= 32
            && f.text.len() == rows * hidden
            && f.sigmas.len() >= 2
            && f.timestep == f.sigmas[0] * 1000.,
        "invalid Image trace geometry or timestep"
    );
    let layout = DenoiseLayout::new(rows, shape, 0, &[], &[])?;
    let (time, plan) = layout.sampler_time_plan(
        DenoiseTime {
            sigma: f.sigmas[0],
            video_shift: 1.,
            audio_shift: 1.,
            visual_reference: 0.999,
            audio_reference: 1.,
        },
        f.tags.as_deref(),
        None,
        None,
    )?;
    let mut g = Gpu::open_ampweave(&device)?;
    g.set_reference_image_attention(true)?;
    if let Some(probe) = &f.probe {
        return replay_block(&g, &pack, &layout, &plan, probe);
    }
    let model = MediaDenoiser::load(&g, &pack, None)?;
    let text = g.upload(&f.text)?;
    let mut session = model.prepare(
        &g,
        layout,
        StaticRows {
            text: &text,
            video: None,
            audio: None,
        },
        &plan,
        2048,
    )?;
    let packing = LatentPacking::Video(shape);
    let input = packing.pack(&g, &g.upload(&f.input)?)?;
    let mut packed = Vec::new();
    let mut layers = Vec::new();
    let v = session.predict_observed(
        TargetRows {
            video: &input,
            audio: None,
        },
        &plan,
        (time, &f.sigmas),
        |layer, state| {
            let x = g.download(state)?;
            if layer.is_none() {
                packed = x;
            } else {
                layers.push(crc(&x));
            }
            Ok(())
        },
    )?;
    let packing_metrics = metrics(&words(&packed), &words(&f.packed))?;
    ensure!(
        f.layers.len() == layers.len(),
        "incomplete Image layer trace"
    );
    let video = packing.unpack(&g, &v.video)?;
    let native_velocity = g
        .download(&video)?
        .into_iter()
        .map(|x| -half::bf16::from_f32(x).to_f32())
        .collect::<Vec<_>>();
    let velocity = metrics(&native_velocity, &f.prediction)?;
    let mut state = g.upload(&f.state)?;
    let rounded = g.download(&model_latents(&g, &state, None)?)?;
    let staged = metrics(&rounded, &f.input)?;
    let sigmas = (f.sigmas[0], f.sigmas[1]);
    flow_update(&g, &mut state, &video, sigmas, FlowUpdate::Euler)?;
    let stepped = metrics(&g.download(&state)?, &f.updated)?;
    let anchor = f.prediction.iter().map(|&x| -x).collect::<Vec<_>>();
    let mut state = g.upload(&f.state)?;
    flow_update(
        &g,
        &mut state,
        &g.upload(&anchor)?,
        sigmas,
        FlowUpdate::Euler,
    )?;
    let anchored = metrics(&g.download(&state)?, &f.updated)?;
    let first = layers.iter().zip(&f.layers).position(|(x, y)| x != y);
    println!(
        "{}",
        json!({
            "rows": packed.len() / hidden, "model_input": staged, "pack": packing_metrics,
            "first_differing_layer": first, "checked_layers": layers.len(),
            "velocity": velocity, "update": stepped, "anchored_update": anchored,
        })
    );
    Ok(())
}
