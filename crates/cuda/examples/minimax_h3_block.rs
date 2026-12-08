//! Verify a complete H3 block without generating or storing images or video.
use ampweave_core::{minimax_h3::DenoiserPack, model::WeightArchive};
use ampweave_cuda::native::{
    Gpu,
    minimax_h3::{BlockKind, DenoiseGeometry, DenoiserBlock, DenoiserWorkspace},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::json;
use std::{collections::BTreeMap, env, io, path::Path, time::Instant};

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    ensure!(
        (2..=3).contains(&args.len()),
        "expected DENOISER BLOCK_KIND [ADAPTER]"
    );
    let refiner = args[1] == "refiner";
    ensure!(refiner || args[1] == "denoiser", "unknown block kind");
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
        .get(2)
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
    let kind = if refiner {
        BlockKind::Refine(0)
    } else {
        BlockKind::Denoise(0)
    };
    let free = gpu.memory()?.0;
    let start = Instant::now();
    let block = DenoiserBlock::load(&gpu, &pack, kind, adapter.as_ref())?;
    let geometry = DenoiseGeometry::load(&gpu, &pack)?;
    gpu.synchronize()?;
    let loaded_s = start.elapsed().as_secs_f64();
    let resident_bytes = free.saturating_sub(gpu.memory()?.0);
    let mut cases = Vec::new();
    for (rows, chunk) in [(2usize, 128usize), (91, 128), (257, 128), (769, 256)] {
        let h = DenoiserPack::HIDDEN;
        let input = (0..rows * h)
            .map(|i| {
                bf16::from_f32(((i * 113 + (i / 533) * 11) % 251) as f32 / 64. - 125. / 64.)
                    .to_bits()
            })
            .collect::<Vec<_>>();
        let positions = (0..rows)
            .map(|i| {
                [
                    i as f32 * 0.25,
                    ((i * 7) % 63) as f32 * 0.125,
                    ((i * 11) % 49) as f32 * 0.25,
                ]
            })
            .collect::<Vec<_>>();
        let modulation = (0..rows)
            .map(|i| [1, 0, 5, 3, 4, 6, 11][(i / 5) % 7])
            .collect::<Vec<_>>();
        let times = [0., 0.5137, 0.999, 1.];
        let condition = (!refiner)
            .then(|| geometry.prepare(&gpu, &positions, &times, &modulation))
            .transpose()?;
        let mut w = DenoiserWorkspace::new(
            &gpu,
            rows,
            chunk,
            if refiner { 0 } else { times.len() },
            if adapter.is_some() { 384 } else { 0 },
        )?;
        let probes = [0, rows / 3, rows / 2, rows - 1];
        let mut trace = BTreeMap::<_, Vec<u16>>::new();
        let mut state = gpu.upload(&input)?;
        block.observe(
            &gpu,
            &mut state,
            condition.as_ref(),
            &mut w,
            |name, start, value| {
                let width = match name {
                    "qkv" => 3 * DenoiserPack::HEADS * DenoiserPack::HEAD_WIDTH,
                    "query" | "key" | "value" | "attended" => {
                        DenoiserPack::HEADS * DenoiserPack::HEAD_WIDTH
                    }
                    "gate" => DenoiserPack::BRANCHES,
                    "mlp_up" => 2 * DenoiserPack::BRANCHES,
                    _ => h,
                };
                let n = value.len() / width;
                let take = probes
                    .iter()
                    .copied()
                    .filter(|&i| i >= start && i - start < n)
                    .collect::<Vec<_>>();
                if !take.is_empty() {
                    let out = trace.entry(name).or_default();
                    for i in take {
                        let j = (i - start) * width;
                        out.extend(gpu.download_view(&value.slice(j..j + width))?);
                    }
                }
                Ok(())
            },
        )?;
        let output = gpu.download(&state)?;
        let mut repeat = true;
        let mut samples = Vec::new();
        for _ in 0..7 {
            let mut state = gpu.upload(&input)?;
            samples.push(
                gpu.elapsed_ms(|| block.forward(&gpu, &mut state, condition.as_ref(), &mut w))?,
            );
            repeat &= gpu.download(&state)? == output;
        }
        cases.push(json!({
            "rows": rows, "chunk": chunk, "output": output, "trace": trace,
            "native_ms": samples, "repeat_exact": repeat,
        }));
    }
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({
            "cases": cases, "resident_bytes": resident_bytes, "load_s": loaded_s,
        }),
    )?;
    Ok(())
}
