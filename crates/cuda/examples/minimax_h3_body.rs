use ampweave_core::{
    minimax_h3::{
        DenoiseLayout, DenoiseTime, DenoiserPack, Keyframe, LatentVideo, Mode, ReferenceLatents,
    },
    model::WeightArchive,
};
use ampweave_cuda::native::{
    Gpu,
    minimax_h3::{BlockKind, DenoiserBlock, DenoiserBody},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::json;
use std::{collections::BTreeMap, env, io, path::Path, time::Instant};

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
    let mut gpu = Gpu::open_ampweave(&device)?;
    gpu.full_precision_reduction(true)?;
    gpu.set_reference_image_attention(env::var_os("AMPWEAVE_H3_REFERENCE_FLASH").is_some())?;
    let pack = DenoiserPack::open(Path::new(&args[0]))?;
    let adapter = args
        .get(1)
        .map(|name| {
            let p = Path::new(name);
            WeightArchive::open_shard(
                p.parent().context("missing adapter directory")?,
                p.file_name()
                    .and_then(|n| n.to_str())
                    .context("invalid adapter filename")?,
            )
        })
        .transpose()?;
    let free = gpu.memory()?.0;
    let t = Instant::now();
    let body = DenoiserBody::load(&gpu, &pack, adapter.as_ref())?;
    gpu.synchronize()?;
    let load_s = t.elapsed().as_secs_f64();
    let bytes = free.saturating_sub(gpu.memory()?.0);
    let text = 19;
    let audio = matches!(pack.mode, Mode::Video);
    let visual = LatentVideo {
        frames: if audio { 3 } else { 1 },
        height: 12,
        width: 16,
    };
    let keyframes = [Keyframe {
        pixel_frame: 8,
        visual_frames: 1,
        audio_frames: 4,
    }];
    let refs = [ReferenceLatents::Image {
        height: 10,
        width: 8,
    }];
    let layout = DenoiseLayout::new(
        text,
        visual,
        if audio { 17 } else { 0 },
        if audio { &keyframes } else { &[] },
        &refs,
    )?;
    let tags: Vec<_> = (0..text).map(|i| u8::from(i % 5 != 0)).collect();
    let t = DenoiseTime {
        sigma: 0.5327739,
        video_shift: 12.,
        audio_shift: 3.,
        visual_reference: 0.999,
        audio_reference: 1.,
    };
    let time = layout.time_plan(t, Some(&tags), None, None)?;
    let chunk = env::var("AMPWEAVE_H3_TEST_CHUNK")
        .ok()
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(128);
    let (condition, mut work) = body.prepare(&gpu, &layout, &time, chunk)?;
    let scratch_bytes = free.saturating_sub(gpu.memory()?.0).saturating_sub(bytes);
    let rows = layout.positions().len();
    let h = DenoiserPack::HIDDEN;
    let input = (0..rows * h)
        .map(|i| {
            bf16::from_f32((((i * 113 + (i / 533) * 11) % 251) as f32 - 125.) / 128.).to_bits()
        })
        .collect::<Vec<_>>();
    let mut hidden = gpu.upload(&input)?;
    let mut trace = BTreeMap::<usize, Vec<u16>>::new();
    body.observe(&gpu, &mut hidden, &condition, &mut work, |i, x| {
        if matches!(i, 0 | 1 | 4 | 9 | 24 | 39 | 44 | 45 | 46 | 47 | 48 | 49) {
            let mut samples = Vec::new();
            for n in [0, rows / 3, rows / 2, rows - 1] {
                samples.extend(gpu.download_view(&x.slice(n * h..(n + 1) * h))?);
            }
            trace.insert(i, samples);
        }
        Ok(())
    })?;
    let output = gpu.download(&hidden)?;
    let mut repeat = gpu.upload(&input)?;
    let runtime_ms = gpu.elapsed_ms(|| body.forward(&gpu, &mut repeat, &condition, &mut work))?;
    let anchor = if env::var_os("AMPWEAVE_H3_TEST_ANCHOR").is_some() {
        let source: Vec<u16> = serde_json::from_reader(io::BufReader::new(io::stdin().lock()))?;
        ensure!(source.len() == rows * h, "wrong H3 reference anchor span");
        drop(body);
        let last = DenoiserBlock::load(&gpu, &pack, BlockKind::Denoise(49), adapter.as_ref())?;
        let mut x = gpu.upload(&source)?;
        last.forward(&gpu, &mut x, Some(&condition), &mut work)?;
        Some(gpu.download(&x)?)
    } else {
        None
    };
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({
            "rows": rows, "trace": trace, "output": output,
            "resident_bytes": bytes, "request_bytes": scratch_bytes, "anchor":anchor, "chunk":chunk,
            "load_s": load_s, "native_ms": runtime_ms, "repeat_exact": output == gpu.download(&repeat)?,
        }),
    )?;
    Ok(())
}
