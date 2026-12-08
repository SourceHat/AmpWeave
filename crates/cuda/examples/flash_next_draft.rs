//! Run the installed draft block and mixer using a synthetic pre-mixer state.
use ampweave_core::{
    ampweave::PAGE,
    flash_next::{DecoderLayout, open_draft_mixer},
    model::WeightArchive,
};
use ampweave_cuda::native::{
    Gpu,
    flash_next::{draft::Draft, layer::Boundary, qsa::Span},
    inkling_q8::{Encoding, PageTable},
};
use anyhow::{Context, Result, ensure};
use std::{
    env,
    io::{self, Read, Write},
    path::Path,
    sync::Arc,
    time::Instant,
};

fn main() -> Result<()> {
    const ROWS: usize = 17;
    let arg = env::args_os()
        .nth(1)
        .context("expected Flash Next checkpoint")?;
    let dir = Path::new(&arg);
    let layout = Arc::new(DecoderLayout::read(dir)?);
    let h = layout.text.hidden_size;
    let width = h * layout.streams;
    let mut raw = vec![0; ROWS * (width + h) * 2];
    io::stdin().read_exact(&mut raw)?;
    ensure!(
        io::stdin().read(&mut [0])? == 0,
        "excess Flash Next draft probe input"
    );
    let input = raw
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect::<Vec<_>>();
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one GPU UUID"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    let a = WeightArchive::open(dir)?;
    let m = open_draft_mixer(dir)?;
    let draft = Draft::load(&gpu, &a, &m, layout)?;
    let encoding = if env::args_os().any(|a| a == "--rotated-q8") {
        Encoding::Rotated
    } else {
        Encoding::Direct
    };
    if env::args_os().any(|a| a == "--teach-probe") {
        return check_teach(
            &gpu,
            &draft,
            encoding,
            (&input[..ROWS * width], width),
            (&input[ROWS * width..], h),
        );
    }
    let mut w = draft.workspace(&gpu, ROWS)?;
    let mut state = draft.state_with_encoding(&gpu, PAGE * 2, 2, 2, encoding)?;
    let target = gpu.upload(&input[..ROWS * width])?;
    let embed = gpu.upload(&input[ROWS * width..])?;
    let mut streams = gpu.zeros(ROWS * width)?;
    let mut mixed = gpu.zeros(ROWS * h)?;
    let pages = PageTable::new(&gpu, &[1], PAGE * 2)?;
    let positions = gpu.upload(&(0..ROWS as i32).collect::<Vec<_>>())?;
    let span = Span {
        rows: 0..ROWS,
        position: 0,
        slot: 0,
        reset: true,
        pages: &pages,
    };
    draft.prepare_input(&gpu, &mut w, &target, &embed, &mut streams, ROWS)?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for f in gpu.download(&streams)? {
        out.write_all(&f.to_le_bytes())?;
    }
    let traced = env::args_os().nth(2).is_some_and(|v| v == "--observe");
    draft.forward_observed(
        &gpu,
        &mut w,
        &mut state,
        &mut streams,
        &mut mixed,
        &positions,
        &[span],
        |_, boundary| {
            if !traced {
                return Ok(());
            }
            match boundary {
                Boundary::Half(values, n) => {
                    for f in &gpu.download(values)?[..n] {
                        out.write_all(&f.to_le_bytes())?;
                    }
                }
                Boundary::Float(values, n) => {
                    for f in &gpu.download(values)?[..n] {
                        out.write_all(&f.to_le_bytes())?;
                    }
                }
                Boundary::Experts(work) => {
                    let (ids, weights) = work.inspect_routes(&gpu)?;
                    for id in ids {
                        out.write_all(&id.to_le_bytes())?;
                    }
                    for p in weights {
                        out.write_all(&p.to_le_bytes())?;
                    }
                }
            }
            Ok(())
        },
    )?;
    for f in gpu.download(&streams)? {
        out.write_all(&f.to_le_bytes())?;
    }
    for f in gpu.download(&mixed)? {
        out.write_all(&f.to_le_bytes())?;
    }
    Ok(())
}

fn check_teach(
    gpu: &Gpu,
    draft: &Draft,
    encoding: Encoding,
    (states, width): (&[u16], usize),
    (embeddings, hidden): (&[u16], usize),
) -> Result<()> {
    const SPLIT: usize = 13;
    let rows = states.len() / width;
    ensure!(
        rows == embeddings.len() / hidden && rows > SPLIT,
        "invalid Flash Next teach input"
    );
    let mut work = draft.workspace(gpu, rows)?;
    let mut state = draft.state_with_encoding(gpu, PAGE * 2, 2, 2, encoding)?;
    let mut stack = gpu.zeros(rows * width)?;
    let mut mixed = gpu.zeros(rows * hidden)?;
    let initial = (
        gpu.upload(&states[..SPLIT * width])?,
        gpu.upload(&embeddings[..SPLIT * hidden])?,
    );
    let tail = (
        gpu.upload(&states[SPLIT * width..])?,
        gpu.upload(&embeddings[SPLIT * hidden..])?,
    );
    let prefix_positions = gpu.upload(&(0..SPLIT as i32).collect::<Vec<_>>())?;
    let tail_positions = gpu.upload(&(SPLIT as i32..rows as i32).collect::<Vec<_>>())?;
    let mut cases = Vec::new();
    let mut baseline = None;
    for (i, cache_only) in [false, true, false].into_iter().enumerate() {
        let slot = i % 2;
        let pages = PageTable::new(gpu, &[slot as u32], 2 * PAGE)?;
        let prefix = [Span {
            rows: 0..SPLIT,
            position: 0,
            slot,
            reset: true,
            pages: &pages,
        }];
        let suffix = [Span {
            rows: 0..rows - SPLIT,
            position: SPLIT,
            slot,
            reset: false,
            pages: &pages,
        }];
        gpu.synchronize()?;
        let start = Instant::now();
        if cache_only {
            draft.teach(
                gpu,
                &mut work,
                &mut state,
                &initial.0,
                &initial.1,
                &mut stack,
                &prefix_positions,
                &prefix,
            )?;
        } else {
            draft.forward(
                gpu,
                &mut work,
                &mut state,
                &initial.0,
                &initial.1,
                &mut stack,
                &mut mixed,
                &prefix_positions,
                &prefix,
            )?;
        }
        gpu.synchronize()?;
        let elapsed_ms = start.elapsed().as_secs_f64() * 1e3;
        draft.forward(
            gpu,
            &mut work,
            &mut state,
            &tail.0,
            &tail.1,
            &mut stack,
            &mut mixed,
            &tail_positions,
            &suffix,
        )?;
        let output = gpu.download(&mixed)?[..(rows - SPLIT) * hidden].to_vec();
        ensure!(
            output.iter().all(|&v| half::f16::from_bits(v).is_finite()),
            "nonfinite continuation"
        );
        let equal = output == *baseline.get_or_insert_with(|| output.clone());
        cases.push(
            serde_json::json!({"cache_only": cache_only, "prefill_ms": elapsed_ms,
                                       "continuation_exact": equal}),
        );
    }
    println!(
        "{}",
        serde_json::json!({"cases": cases, "prefix_rows": SPLIT, "suffix_rows": rows - SPLIT})
    );
    Ok(())
}
