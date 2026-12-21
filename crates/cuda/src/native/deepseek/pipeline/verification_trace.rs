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
#[test]
#[ignore = "requires exclusive peer-connected GPUs and 1214 weights"]
fn check_parallel_verification() -> Result<()> {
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
    let mut p = Pipeline::load_prepared_observed(
        &devices,
        Checkpoint::open(&model, true)?,
        &tables,
        settings,
        Transport::RequirePeer,
        Some(1),
        true,
        &mut |v| {
            if let LoadProgress::Trunk { staged, .. } = v {
                eprintln!("staged {staged}");
            }
        },
    )?;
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
        for slot in 0..2 {
            p.reset(slot)?;
            let mut at = 0;
            while at < pos {
                let count = (pos - at).min(256);
                let mut s = segment(&ids, &pages[slot], lookback, slot, at, count);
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
                    let mut idx = i / stride * sizes.len();
                    if i >= nl * stride {
                        return (nl * sizes.len(), nl * stride, seq.len() - nl * stride);
                    }
                    for &width in &sizes {
                        if start + width > i {
                            return (idx, start, width);
                        }
                        start += width;
                        idx += 1;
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
