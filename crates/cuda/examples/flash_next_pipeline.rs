//! The full native trunk, tested with private inputs and numeric receipts.
use ampweave_core::{
    ampweave::{PAGE, vision::ImageInput},
    flash_next::DecoderLayout,
    model::WeightArchive,
    qwen_hybrid::vision::Layout as VisionLayout,
};
use ampweave_cuda::native::flash_next::pipeline::{
    Limits, Observation, Pipeline, Segment, Transport,
};
use ampweave_cuda::native::inkling_q8::Encoding;
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{env, io, path::Path, time::Instant};

fn segment<'a>(
    history: &'a [u32],
    position: usize,
    slot: usize,
    pages: &'a [u32],
    reset: bool,
    score: bool,
) -> Segment<'a> {
    Segment {
        preceding: &history[..position],
        tokens: &history[position..],
        position,
        slot,
        pages: pages[..history.len().div_ceil(PAGE)].to_vec().into(),
        reset,
        score,
    }
}

fn compare(a: &[f32], b: &[f32]) -> Result<Value> {
    ensure!(
        a.len() == b.len() && !a.is_empty() && a.iter().chain(b).all(|v| v.is_finite()),
        "invalid Flash Next score panel"
    );
    let top = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0
    };
    let (mut sq, mut base, mut max, mut exact) = (0_f64, 0_f64, 0_f64, 0_usize);
    for (&x, &y) in a.iter().zip(b) {
        let delta = f64::from(x) - f64::from(y);
        sq += delta * delta;
        base += f64::from(y) * f64::from(y);
        max = max.max(delta.abs());
        exact += usize::from(x.to_bits() == y.to_bits());
    }
    Ok(
        json!({"score_count": a.len(), "exact": exact, "top_matches": top(a) == top(b),
              "relative_rms": (sq / base.max(1e-20)).sqrt(), "max_absolute": max}),
    )
}

fn compare_layers(a: &[Observation], b: &[Observation]) -> Result<Vec<Value>> {
    ensure!(
        a.len() == b.len() && !a.is_empty(),
        "invalid Flash Next trace"
    );
    a.iter()
        .zip(b)
        .map(|(a, b)| {
            ensure!(a.layer == b.layer, "mismatched Flash Next trace");
            let error = compare(&a.residual, &b.residual)?;
            let different = a
                .experts
                .iter()
                .filter(|&id| !b.experts.contains(id))
                .count();
            Ok(
                json!({"layer": a.layer, "residual_rms": error["relative_rms"],
                  "residual_max_abs": error["max_absolute"], "expert_differences": different}),
            )
        })
        .collect()
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1).collect::<Vec<_>>();
    let vision = if let Some(i) = args.iter().position(|v| v == "--vision-smoke") {
        args.remove(i);
        true
    } else {
        false
    };
    let encoding = if let Some(i) = args.iter().position(|v| v == "--rotated-q8") {
        args.remove(i);
        Encoding::Rotated
    } else {
        Encoding::Direct
    };
    let stable = args.last().is_some_and(|v| v == "--trace-stable-gemm");
    let trace = stable || args.last().is_some_and(|v| v == "--trace-chunks");
    if trace {
        args.pop();
    }
    let [dir, context, pool, chunk, slots] = args.as_slice() else {
        anyhow::bail!("expected CHECKPOINT CONTEXT POOL CHUNK SLOTS");
    };
    let limits = Limits {
        context: context.parse()?,
        pool: pool.parse()?,
        rows: chunk.parse()?,
        slots: slots.parse()?,
        rewind: 2,
        cache_encoding: encoding,
        partitioned_projections: false,
        vision,
        draft: None,
        vram_limit_bytes: None,
        reserve_bytes: 2 << 30,
        workspace_bytes: 1 << 30,
    };
    let visible = env::var("CUDA_VISIBLE_DEVICES")?;
    let devices = visible.split(',').map(str::to_owned).collect::<Vec<_>>();
    ensure!(
        devices.len() == 2 && devices.iter().all(|s| s.starts_with("GPU-")),
        "expected two admitted GPU UUIDs"
    );
    let mut input: Vec<Vec<u32>> = serde_json::from_reader(io::stdin().lock())?;
    let image = if vision {
        Some(
            input
                .pop()
                .ok_or_else(|| anyhow::anyhow!("missing image fixture"))?,
        )
    } else {
        None
    };
    let [long, short, second] = &input[..] else {
        anyhow::bail!("expected three test inputs");
    };
    ensure!(
        long.len() > PAGE
            && long.len() + 16 <= PAGE * 2
            && long.len() <= limits.rows
            && !short.is_empty()
            && !second.is_empty()
            && short.len() + 16 <= PAGE
            && second.len() + 16 <= PAGE
            && short.len() + second.len() <= limits.rows
            && limits.slots >= 5,
        "invalid Flash Next probe inputs"
    );
    let tick = Instant::now();
    let mut model = Pipeline::load(Path::new(dir), &devices, limits, Transport::PreferPeer)?;
    let load_seconds = tick.elapsed().as_secs_f64();
    let resident = model.resident_bytes()?;
    println!(
        "{}",
        json!({"load_seconds": load_seconds, "resident_bytes": resident,
        "plan": model.stages(), "peer": model.peer_edges(), "context": limits.context, "pool": limits.pool})
    );
    let now = Instant::now();
    model.forward(&[segment(&long[..PAGE], 0, 0, &[5], true, false)])?;
    model.copy_snapshot(0, 1)?;
    let mut split_layers = Vec::new();
    let mut cold_layers = Vec::new();
    let cut = [segment(long, PAGE, 0, &[5, 13], false, true)];
    let clean = if trace {
        model.forward_trace(&cut, &mut split_layers)?
    } else {
        model.forward(&cut)?
    }
    .remove(0);
    let prefix_seconds = now.elapsed().as_secs_f64();
    let now = Instant::now();
    let restored = model
        .forward(&[segment(long, PAGE, 1, &[5, 21], true, true)])?
        .remove(0);
    let repeat_seconds = now.elapsed().as_secs_f64();
    let contiguous = [segment(long, 0, 2, &[29, 37], true, true)];
    let cold = if trace {
        model.forward_trace(&contiguous, &mut cold_layers)?
    } else {
        model.forward(&contiguous)?
    }
    .remove(0);
    let mut short = short.clone();
    let mut second = second.clone();
    let (s0, s1) = (short.len(), second.len());
    let (mut pos0, mut pos1) = (0, 0);
    let now = Instant::now();
    for _ in 0..16 {
        let logits = model.forward(&[
            segment(&short, pos0, 3, &[45], pos0 == 0, true),
            segment(&second, pos1, 4, &[53], pos1 == 0, true),
        ])?;
        ensure!(
            logits.len() == 2 && logits.iter().flatten().all(|x| x.is_finite()),
            "invalid concurrent Flash Next logits"
        );
        let top = |row: &[f32]| {
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32
        };
        pos0 = short.len();
        pos1 = second.len();
        short.push(top(&logits[0]));
        second.push(top(&logits[1]));
    }
    let speed = now.elapsed().as_secs_f64();
    let diagnostic = if trace {
        let layers = compare_layers(&split_layers, &cold_layers)?;
        let mode = if stable {
            model.set_stable_matmul(true);
            "stable_fp16"
        } else {
            model.set_full_precision_reduction(true)?;
            "full_precision"
        };
        split_layers.clear();
        cold_layers.clear();
        let check = Instant::now();
        model.forward(&[segment(&long[..PAGE], 0, 0, &[5], true, false)])?;
        let a = model.forward_trace(&cut, &mut split_layers)?.remove(0);
        let b = model
            .forward_trace(&contiguous, &mut cold_layers)?
            .remove(0);
        json!({"default": layers, (mode): {
            "logits": compare(&a, &b)?,
            "layers": compare_layers(&split_layers, &cold_layers)?,
            "diagnostic_seconds": check.elapsed().as_secs_f64(),
        }})
    } else {
        Value::Null
    };
    let vision = image
        .map(|ids| check_vision(&mut model, Path::new(dir), ids))
        .transpose()?;
    println!(
        "{}",
        json!({
            "restored": compare(&clean, &restored)?, "unchunked": compare(&clean, &cold)?,
            "prefill_seconds": prefix_seconds, "restore_seconds": repeat_seconds,
            "mixed_seconds": speed,
            "chunk_diagnostic": diagnostic,
            "vision": vision,
            "generated": [&short[s0..], &second[s1..]],
        })
    );
    Ok(())
}

fn check_vision(model: &mut Pipeline, path: &Path, mut ids: Vec<u32>) -> Result<Value> {
    let archive = WeightArchive::open(path)?;
    let decoder = DecoderLayout::read(path)?;
    let tower = VisionLayout::inspect_flash_next(path, &decoder.text, &archive)?;
    let placeholder = tower.special_ids[1];
    let positions = ids
        .iter()
        .enumerate()
        .filter_map(|(i, &id)| (id == placeholder).then_some(i))
        .collect::<Vec<_>>();
    let &[first] = positions.as_slice() else {
        anyhow::bail!("expected one image placeholder");
    };
    let pixels = [32, 32, 224].repeat(256 * 256);
    let blue = tower.processor.prepare_rgb8(256, 256, pixels)?;
    let input = |patches| ImageInput {
        embeddings: None,
        first_token: first,
        patch_rows: blue.grid[1],
        patch_cols: blue.grid[2],
        tokens: blue.text_tokens,
        patches,
        digest: [0; 32],
    };
    ids.splice(
        first..=first,
        std::iter::repeat_n(placeholder, blue.text_tokens),
    );
    ensure!(
        first + blue.text_tokens <= PAGE && ids.len() > PAGE && ids.len() + 12 <= 2 * PAGE,
        "invalid Flash Next image fixture geometry"
    );
    model.prepare_images(0, vec![input(blue.patches)])?;
    model.forward(&[segment(&ids[..PAGE], 0, 0, &[61], true, false)])?;
    model.copy_snapshot(0, 1)?;
    let a = model
        .forward(&[segment(&ids, PAGE, 0, &[61, 62], false, true)])?
        .remove(0);
    model.prepare_images(1, vec![input(Vec::new())])?;
    let b = model
        .forward(&[segment(&ids, PAGE, 1, &[61, 63], true, true)])?
        .remove(0);
    let restore = compare(&a, &b)?;
    let red = tower
        .processor
        .prepare_rgb8(256, 256, [224, 32, 32].repeat(256 * 256))?;
    model.prepare_images(2, vec![input(red.patches)])?;
    model.forward(&[segment(&ids[..PAGE], 0, 2, &[65], true, false)])?;
    let different = model
        .forward(&[segment(&ids, PAGE, 2, &[65, 66], false, true)])?
        .remove(0);
    let change = compare(&a, &different)?;
    let mut answers = Vec::new();
    for (slot, pages, mut score) in [(0, &[61, 62][..], a), (2, &[65, 66][..], different)] {
        let mut answer = ids.clone();
        for _ in 0..12 {
            let next = score
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            if next == decoder.text.eos_token_id as usize {
                break;
            }
            let start = answer.len();
            answer.push(next as u32);
            score = model
                .forward(&[segment(&answer, start, slot, pages, false, true)])?
                .remove(0);
        }
        answers.push(answer[ids.len()..].to_vec());
    }
    for slot in 0..3 {
        model.prepare_images(slot, Vec::new())?;
    }
    Ok(
        json!({"restore": restore, "image_change": change, "prompt_tokens": ids.len(),
              "image_tokens": blue.text_tokens, "generated": answers}),
    )
}
