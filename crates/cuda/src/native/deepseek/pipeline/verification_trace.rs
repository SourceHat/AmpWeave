//! Compare each verification row with the identical prefix decoded serially.
//! Only aggregate difference counts leave this process.
use super::*;
use serde_json::json;
use std::cell::RefCell;

type Rows = Vec<Vec<u32>>;
pub(in crate::native::deepseek) fn snapshot(
    g: &Gpu,
    rows: usize,
    x: &CudaSlice<u16>,
    width: usize,
) -> Result<()> {
    TRACE.with(|t| {
        if let Some(trace) = t.borrow_mut().as_mut() {
            let host = g.download_prefix(x, rows * width)?;
            ensure!(trace.len() == rows);
            for (row, part) in trace.iter_mut().zip(host.chunks_exact(width)) {
                row.extend(part.iter().copied().map(u32::from));
            }
        }
        Ok(())
    })
}
thread_local! { static TRACE: RefCell<Option<Rows>> = const { RefCell::new(None) }; }

fn collect(
    rows: usize,
    width: usize,
    input: impl FnOnce() -> Result<Vec<u16>>,
    output: impl FnOnce() -> Result<Vec<u32>>,
) -> Result<()> {
    TRACE.with(|t| {
        if let Some(trace) = t.borrow_mut().as_mut() {
            let a = input()?;
            let b = output()?;
            ensure!(a.len() == rows * width && b.len() == rows * width && rows == trace.len());
            for ((row, i), o) in trace
                .iter_mut()
                .zip(a.chunks_exact(width))
                .zip(b.chunks_exact(width))
            {
                row.extend(i.iter().copied().map(u32::from));
                row.extend_from_slice(o);
            }
        }
        Ok(())
    })
}

pub(in crate::native::deepseek) fn attention(
    g: &Gpu,
    n: usize,
    h: usize,
    a: &CudaSlice<u16>,
    b: &CudaSlice<u16>,
) -> Result<()> {
    collect(
        n,
        h,
        || g.download_prefix(a, n * h),
        || {
            Ok(g.download_prefix(b, n * h)?
                .into_iter()
                .map(u32::from)
                .collect())
        },
    )
}
pub(in crate::native::deepseek) fn experts(
    g: &Gpu,
    n: usize,
    h: usize,
    a: &CudaSlice<u16>,
    b: &CudaSlice<f32>,
) -> Result<()> {
    collect(
        n,
        h,
        || g.download_prefix(a, n * h),
        || {
            Ok(g.download_prefix(b, n * h)?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        },
    )
}
fn segment<'a>(
    ids: &'a [u32],
    pages: &'a [u32],
    lookback: usize,
    slot: usize,
    position: usize,
    n: usize,
) -> Segment<'a> {
    Segment {
        slot,
        position,
        preceding: &ids[position.saturating_sub(lookback)..position],
        tokens: &ids[position..position + n],
        pages: &pages[..(position + n).div_ceil(PAGE)],
        score: true,
    }
}
fn run(p: &mut Pipeline, seg: Segment<'_>, verify: bool) -> Result<Rows> {
    let n = seg.tokens.len();
    TRACE.with(|t| t.replace(Some(vec![Vec::new(); n])));
    let batch = p.forward_impl(&[seg], None, verify)?;
    let mut outputs = TRACE.with(|t| t.take()).unwrap();
    let gpu = &p.ranks.last().unwrap().gpu;
    let predictions = p
        .output
        .score(gpu, &batch, &(0..n as i32).collect::<Vec<_>>())?;
    for (row, logits) in outputs.iter_mut().zip(predictions) {
        ensure!(logits.iter().all(|x| x.is_finite()));
        row.extend(logits.into_iter().map(f32::to_bits));
    }
    Ok(outputs)
}
fn load() -> Result<(Pipeline, Settings, PathBuf)> {
    use std::env;
    let devices = env::var("CUDA_VISIBLE_DEVICES")?
        .split(',')
        .map(str::to_string)
        .collect::<Vec<_>>();
    ensure!(devices.len() >= 3 && devices.iter().all(|s| s.starts_with("GPU-")));
    let model = PathBuf::from(env::var("AMPWEAVE_DEEPSEEK_TEST_MODEL")?);
    let tables = PathBuf::from(env::var("AMPWEAVE_DEEPSEEK_TABLES")?);
    let report = PathBuf::from(env::var("AMPWEAVE_DEEPSEEK_TEST_REPORT")?);
    let settings = Settings {
        context: 524288,
        kv_tokens: 524288,
        state_slots: 3,
        batch_rows: 256,
        workspace_bytes: 256 << 20,
        vram_limit: None,
    };
    let p = Pipeline::load_prepared_observed(
        &devices,
        Checkpoint::open(&model, true)?,
        &tables,
        settings,
        Transport::RequirePeer,
        Some(1),
        true,
        None,
        &mut |v| {
            if let LoadProgress::Trunk { staged, .. } = v {
                eprintln!("staged {staged}");
            }
        },
    )?;
    Ok((p, settings, report))
}

/// Compare whole score vectors, the draft ring and a restored partial tail.
/// The two serial passes bracket the overlapped run on the same placement.
#[test]
#[ignore = "requires exclusive peer-connected GPUs and 1214 weights"]
fn check_peer_prefill() -> Result<()> {
    let (mut p, settings, report) = load()?;
    let retained = p.retain_projection_bases(settings)?;
    for rank in &p.ranks {
        rank.gpu.ctx.bind_to_thread()?;
        ensure!(
            rank.gpu.memory()?.0 as u64 >= settings.workspace_bytes,
            "resident projections consumed the verification workspace"
        );
    }
    let lookback = p.lookback();
    let tokens = (0..45_000)
        .map(|i| ((i * 2351 + 739) % 94000 + 500) as u32)
        .collect::<Vec<_>>();
    let pages = (0..180).map(|p| (p * 31) % 181).collect::<Vec<u32>>();
    let mut reference = Vec::new();
    let mut measurements = Vec::new();
    let mut matched = true;
    let mut n = 0;
    // A cold first pass includes random NVMe reads. Touch every tested row
    // before comparing execution order on the same resident working set.
    let slices = [
        2048usize, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096, 513, 257, 1,
    ];
    let length = slices.iter().sum::<usize>();
    for next in (0..length).step_by(PAGE) {
        let size = PAGE.min(length - next);
        let mut part = segment(&tokens, &pages, lookback, 0, next, size);
        part.score = false;
        p.forward_committed(&[part], false)?;
    }
    for rank in &p.ranks {
        rank.gpu.synchronize()?;
    }
    for (arm, pipeline) in [false, true, false].into_iter().enumerate() {
        p.reset(0)?;
        if pipeline {
            p.enable_pipelined_prefill()?;
        } else {
            p.pipelined_prefill = false;
        }
        let mut pos = 0;
        for (index, length) in slices.into_iter().enumerate() {
            if index == 10 {
                p.restore_prefix(0, 1)?;
                p.reset(0)?;
                p.restore_prefix(1, 0)?;
            }
            let start = std::time::Instant::now();
            let end = pos + length;
            let mut scores = Vec::new();
            while pos < end {
                let width = if pipeline {
                    end - pos
                } else {
                    PAGE.min(end - pos)
                };
                let mut part = segment(&tokens, &pages, lookback, 0, pos, width);
                part.score = pos + width == end;
                scores.extend(p.forward_committed(&[part], false)?);
                pos += width;
            }
            let elapsed = start.elapsed().as_secs_f64();
            let [ScoreRow::Logits(row)] = scores.as_slice() else {
                anyhow::bail!("expected one scored prompt row")
            };
            ensure!(!row.is_empty() && row.iter().all(|v| v.is_finite()));
            let logits = row.iter().map(|s| s.to_bits()).collect::<Vec<_>>();
            let draft = p.propose(&[(0, pos)], &[tokens[pos]])?;
            let exact = if arm == 0 {
                reference.push((logits, draft));
                true
            } else {
                n += row.len();
                reference[index] == (logits, draft)
            };
            matched &= exact;
            measurements.push(json!([arm, pos, length, elapsed, exact]));
            std::fs::write(
                &report,
                serde_json::to_vec(
                    &json!({"rows":measurements,"words":n,"retained":retained,"passed":false}),
                )?,
            )?;
            ensure!(
                exact,
                "DeepSeek peer prefill changed logits or DSpark proposals"
            );
        }
    }
    // Probe larger candidate batches from the same committed prefix. Only
    // the independent one-row path publishes state to the cache.
    let mut widths = Vec::new();
    for pos in [length, 0, 127, 768, 2048] {
        if pos != length {
            p.reset(0)?;
            for start in (0..pos).step_by(PAGE) {
                let part = segment(&tokens, &pages, lookback, 0, start, (pos - start).min(PAGE));
                p.forward_impl(&[part], None, false)?;
            }
        }
        let mut measured = Vec::new();
        for width in [6, 8] {
            let part = segment(&tokens, &pages, lookback, 0, pos, width);
            let start = std::time::Instant::now();
            let hidden = p.forward_impl(&[part], None, true)?;
            let logits = p.output.score(
                &p.ranks.last().unwrap().gpu,
                &hidden,
                &(0..width as i32).collect::<Vec<_>>(),
            )?;
            measured.push((width, start.elapsed().as_secs_f64(), logits));
        }
        let mut target = Vec::new();
        for j in 0..8 {
            let part = segment(&tokens, &pages, lookback, 0, pos + j, 1);
            target.extend(p.forward(&[part])?);
        }
        for (width, sec, logits) in measured {
            let diffs = logits
                .iter()
                .zip(&target)
                .filter(|(a, b)| {
                    a.iter()
                        .map(|x| x.to_bits())
                        .ne(b.iter().map(|x| x.to_bits()))
                })
                .count();
            matched &= diffs == 0 && logits.len() == width;
            widths.push(json!([pos, width, sec, diffs]));
        }
    }
    std::fs::write(
        report,
        serde_json::to_vec(
            &json!({"rows":measurements,"words":n,"retained":retained,"passed":matched,"widths":widths}),
        )?,
    )?;
    ensure!(
        matched,
        "DeepSeek proposal verification changed target scores"
    );
    Ok(())
}

#[test]
#[ignore = "requires exclusive peer-connected GPUs and 1214 weights"]
fn check_parallel_verification() -> Result<()> {
    let (mut p, _, report) = load()?;
    let lookback = p.lookback();
    let ids = (0..4608)
        .map(|i| ((i * 2351 + 739) % 94000 + 500) as u32)
        .collect::<Vec<_>>();
    let h = p.residual.hidden();
    let nl = p.residual.layers();
    let sizes = [h, 1280, 512, 32768, 32768, 8192, h, h, h, h];
    let stride = sizes.iter().sum::<usize>();
    let pages = [(0..18).collect::<Vec<_>>(), (18..36).collect::<Vec<_>>()];
    let mut data = Vec::new();
    for pos in [
        65, 126, 199, 251, 286, 511, 1023, 2047, 2050, 2561, 2813, 3073, 4093,
    ] {
        for (slot, page) in pages.iter().enumerate() {
            p.reset(slot)?;
            let mut at = 0;
            while at < pos {
                let count = (pos - at).min(256);
                let mut s = segment(&ids, page, lookback, slot, at, count);
                s.score = false;
                p.forward_impl(&[s], None, false)?;
                at += count;
            }
        }
        let mut at = pos;
        for (n, take) in [(6, 3), (6, 1), (6, 6), (2, 2), (1, 1)] {
            let raw = segment(&ids, &pages[1], lookback, 1, at, n);
            let all = run(&mut p, raw, true)?;
            p.commit_verification(&[segment(&ids, &pages[1], lookback, 1, at, n)], &[take])?;
            for (j, parallel) in all.into_iter().take(take).enumerate() {
                let seq = run(
                    &mut p,
                    segment(&ids, &pages[0], lookback, 0, at + j, 1),
                    false,
                )?
                .pop()
                .unwrap();
                ensure!(seq.len() == parallel.len() && seq.len() > nl * stride);
                let mismatch = seq.iter().zip(&parallel).position(|(a, b)| a != b);
                let different = seq
                    .iter()
                    .zip(&parallel)
                    .skip(nl * stride)
                    .filter(|(a, b)| a != b)
                    .count();
                let first = mismatch.map(|i| {
                    let mut start = i / stride * stride;
                    let base = i / stride * sizes.len();
                    if i >= nl * stride {
                        return (nl * sizes.len(), nl * stride, seq.len() - nl * stride);
                    }
                    for (index, &width) in sizes.iter().enumerate() {
                        if start + width > i {
                            return (base + index, start, width);
                        }
                        start += width;
                    }
                    unreachable!()
                });
                let words = first.map(|(_, start, width)| {
                    seq[start..]
                        .iter()
                        .zip(&parallel[start..])
                        .take(width)
                        .filter(|(a, b)| a != b)
                        .count()
                });
                data.push(json!([
                    pos,
                    at,
                    n,
                    take,
                    j,
                    first.map(|s| s.0),
                    words,
                    different
                ]));
            }
            at += take;
        }
    }
    let exact = data.iter().all(|v| v[5].is_null());
    std::fs::write(
        report,
        serde_json::to_vec(&json!({"observations":data,"passed":exact}))?,
    )?;
    ensure!(exact, "DeepSeek verification row drift");
    Ok(())
}
