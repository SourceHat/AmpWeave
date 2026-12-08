//! Compare one HY4 target verification batch with the same causal rows in sequence.
use ampweave_core::{
    deepseek::{WindowPlan, WindowSequence, WindowShape},
    hy4::{Attention, Text},
    model::WeightArchive,
};
use ampweave_cuda::native::{
    Gpu,
    hy4::{AttentionBatch, AttentionWeights, Q8Cache},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::{Value, json};
use std::{env, ffi::OsStr, fs::File, io, num::NonZeroUsize, path::Path, time::Instant};

const PREFIX: usize = 41;
const VERIFY: usize = 6;
const PAD: usize = 16;
const CAPACITY: usize = 256;

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct ActivityCounter {
    nanos: u64,
    calls: u64,
}

struct ActivityTrace {
    _library: libloading::Library,
    reset: unsafe extern "C" fn() -> i32,
    read: unsafe extern "C" fn(*mut ActivityCounter, usize) -> i32,
}

impl ActivityTrace {
    const GROUPS: [&str; 11] = [
        "projection",
        "cache_write",
        "query_layout",
        "gather",
        "score",
        "softmax",
        "value",
        "inverse",
        "epilogue",
        "transfer",
        "other",
    ];

    fn open(path: &OsStr) -> Result<Self> {
        unsafe {
            let library = libloading::Library::new(path)?;
            let init = library.get::<unsafe extern "C" fn() -> i32>(b"ampweave_activity_init")?;
            let rc = init();
            ensure!(rc == 0, "activity initializer returned {rc}");
            Ok(Self {
                reset: *library.get(b"ampweave_activity_reset")?,
                read: *library.get(b"ampweave_activity_read")?,
                _library: library,
            })
        }
    }

    fn reset(&self) -> Result<()> {
        let rc = unsafe { (self.reset)() };
        ensure!(rc == 0, "activity reset returned {rc}");
        Ok(())
    }

    fn read(&self) -> Result<Value> {
        let mut counters = [ActivityCounter::default(); Self::GROUPS.len()];
        let rc = unsafe { (self.read)(counters.as_mut_ptr(), counters.len()) };
        ensure!(rc == 0, "activity read returned {rc}");
        Ok(Value::Object(
            Self::GROUPS
                .into_iter()
                .zip(counters)
                .map(|(name, c)| {
                    (
                        name.into(),
                        json!({"ms": c.nanos as f64 / 1e6, "calls": c.calls}),
                    )
                })
                .collect(),
        ))
    }
}

fn fixture(rows: usize, width: usize, seed: u32) -> Vec<u16> {
    let mut x = seed;
    (0..rows * width)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            bf16::from_f32(((x >> 16) as f32 - 32768.) / 32768.).to_bits()
        })
        .collect()
}

fn compare(
    gpu: &Gpu,
    archive: &WeightArchive,
    text: &Text,
    kind: Attention,
    prefix: usize,
    single_query: bool,
    serial_keys: bool,
) -> Result<Value> {
    let layer = text
        .layer_types
        .iter()
        .position(|&a| a == kind)
        .context("missing HY4 target attention kind")?;
    let weights = AttentionWeights::load(gpu, archive, text, layer)?;
    let mut work = weights.workspace(gpu, prefix, text.sliding_window)?;
    if serial_keys {
        work.match_serial_reads();
    } else if single_query {
        work.limit_query_tile(NonZeroUsize::MIN);
    }
    let width = text.hidden_size;
    let write = (0..prefix + VERIFY).collect::<Vec<_>>();
    let positions = write.iter().map(|&i| [i as u32; 3]).collect::<Vec<_>>();
    let visible = write[prefix..]
        .iter()
        .map(|&i| &write[..=i])
        .collect::<Vec<_>>();
    let seed_batch = AttentionBatch::new(
        CAPACITY,
        &positions[..prefix],
        &write[..prefix],
        &vec![&[] as &[usize]; prefix],
    )?;
    let packed_batch =
        AttentionBatch::new(CAPACITY, &positions[prefix..], &write[prefix..], &visible)?;
    let mut cases = Vec::new();
    for seed in [101, 205, 509, 8129] {
        let mut packed = Q8Cache::new(gpu, CAPACITY)?;
        let mut serial = Q8Cache::new(gpu, CAPACITY)?;
        let past = gpu.upload(&fixture(prefix, width, seed))?;
        for cache in [&mut packed, &mut serial] {
            weights
                .project(gpu, &mut work, &past, prefix)?
                .attend(cache, &seed_batch)?;
        }
        let mut rows = fixture(VERIFY, width, seed + 1);
        rows.resize(PAD * width, 0);
        let input = gpu.upload(&rows)?;
        let batch = weights
            .project(gpu, &mut work, &input, VERIFY)?
            .attend(&mut packed, &packed_batch)?;
        let batch = gpu.download(batch)?;
        let mut changes = Vec::new();
        let mut max_rms = 0_f64;
        for r in 0..VERIFY {
            let mut row = vec![0; PAD * width];
            row[..width].copy_from_slice(&rows[r * width..(r + 1) * width]);
            let input = gpu.upload(&row)?;
            let at = prefix + r;
            let one = AttentionBatch::new(
                CAPACITY,
                &positions[at..at + 1],
                &write[at..at + 1],
                &visible[r..r + 1],
            )?;
            let out = weights
                .project(gpu, &mut work, &input, 1)?
                .attend(&mut serial, &one)?;
            let out = gpu.download(out)?;
            let mut diff = 0;
            let mut error2 = 0_f64;
            let mut norm2 = 0_f64;
            for (&a, &b) in batch[r * width..(r + 1) * width].iter().zip(&out[..width]) {
                diff += usize::from(a != b);
                let a = f64::from(bf16::from_bits(a).to_f32());
                let b = f64::from(bf16::from_bits(b).to_f32());
                ensure!(
                    a.is_finite() && b.is_finite(),
                    "nonfinite HY4 attention output"
                );
                error2 += (a - b).powi(2);
                norm2 += b.powi(2);
            }
            changes.push(diff);
            max_rms = max_rms.max((error2 / norm2.max(1e-30)).sqrt());
        }
        let a = gpu.download(packed.encoded())?;
        let b = gpu.download(serial.encoded())?;
        let written = (prefix + VERIFY) * Q8Cache::ROW_BYTES;
        let different_cache_bytes = a[..written]
            .iter()
            .zip(&b[..written])
            .filter(|(x, y)| x != y)
            .count();
        cases.push(json!({
            "seed": seed, "different_values_per_row": changes,
            "max_relative_rms": max_rms, "different_cache_bytes": different_cache_bytes,
        }));
    }
    Ok(json!({"layer": layer, "kind": kind, "cases": cases}))
}

fn packed_prefill(
    gpu: &Gpu,
    archive: &WeightArchive,
    text: &Text,
    lengths: [usize; 2],
    trace: Option<&ActivityTrace>,
    bench: bool,
) -> Result<Value> {
    // Layer 3 is the first sliding layer that diverged in the full arrival replay.
    let layer = 3;
    ensure!(text.layer_types.get(layer) == Some(&Attention::SlidingAttention));
    let weights = AttentionWeights::load(gpu, archive, text, layer)?;
    let width = text.hidden_size;
    let rows = lengths.iter().sum();
    let shape = WindowShape::new(text.sliding_window, 2, rows, text.max_position_embeddings)?;
    let mut work = weights.workspace(gpu, rows, shape.width())?;
    let inputs = [
        fixture(lengths[0], width, 1187),
        fixture(lengths[1], width, 3191),
    ];
    let mut capture = |order: &[usize], stable| -> Result<_> {
        let sequences = order
            .iter()
            .map(|&slot| WindowSequence {
                slot,
                start: 0,
                rows: lengths[slot],
            })
            .collect::<Vec<_>>();
        let offset = order
            .iter()
            .take_while(|&&slot| slot != 0)
            .map(|&slot| lengths[slot])
            .sum::<usize>();
        let plan = WindowPlan::new(shape, &sequences)?;
        let positions = plan.positions().iter().map(|&p| [p; 3]).collect::<Vec<_>>();
        let batch = AttentionBatch::window(&plan, &positions)?;
        let mut cache = Q8Cache::new(gpu, shape.rows())?;
        let activations = order
            .iter()
            .flat_map(|&slot| inputs[slot].iter().copied())
            .collect::<Vec<_>>();
        let x = gpu.upload(&activations)?;
        work.set_stable_reads(stable);
        gpu.synchronize()?;
        let trace = trace.filter(|_| stable && order.len() == 2);
        if let Some(trace) = trace {
            trace.reset()?;
        }
        let bench = bench && stable && order.len() == 2;
        let repetitions = if bench { 7 } else { 1 };
        let mut samples = Vec::new();
        for repetition in 0..repetitions {
            let start = Instant::now();
            let output = weights
                .project(gpu, &mut work, &x, positions.len())?
                .attend(&mut cache, &batch)?;
            gpu.synchronize()?;
            let ms = start.elapsed().as_secs_f64() * 1000.;
            if bench && repetition > 0 {
                samples.push(ms);
            }
            if repetition + 1 < repetitions {
                continue;
            }
            let activity = trace.map(ActivityTrace::read).transpose()?;
            let y =
                gpu.download_view(&output.slice(offset * width..(offset + lengths[0]) * width))?;
            let first = plan
                .staging_slot(offset)
                .context("missing HY4 staged rows")?
                * Q8Cache::ROW_BYTES;
            let kv = gpu.download_view(
                &cache
                    .encoded()
                    .slice(first..first + lengths[0] * Q8Cache::ROW_BYTES),
            )?;
            let timing = if bench {
                use std::hash::{DefaultHasher, Hash, Hasher};
                let mut hash = DefaultHasher::new();
                let staged = plan.staging_slot(0).context("missing HY4 staging region")?;
                let end = staged + positions.len();
                gpu.download_view(&output.slice(..positions.len() * width))?
                    .hash(&mut hash);
                gpu.download_view(
                    &cache
                        .encoded()
                        .slice(staged * Q8Cache::ROW_BYTES..end * Q8Cache::ROW_BYTES),
                )?
                .hash(&mut hash);
                Some(json!({"samples_ms": samples, "fixture_fingerprint": hash.finish()}))
            } else {
                None
            };
            return Ok((y, kv, ms, activity, timing));
        }
        unreachable!("at least one measured pass");
    };
    let measure = |a: &[u16], b: &[u16]| {
        let mut changed = 0;
        let mut err = 0.;
        let mut norm = 0.;
        for (&x, &y) in a.iter().zip(b) {
            changed += usize::from(x != y);
            let x = f64::from(bf16::from_bits(x).to_f32());
            let y = f64::from(bf16::from_bits(y).to_f32());
            err += (y - x).powi(2);
            norm += x.powi(2);
        }
        json!({"changed_words":changed,"relative_rms":(err/norm.max(1e-30)).sqrt()})
    };
    let mut reports = Vec::new();
    let (original, _, _, _, _) = capture(&[0], false)?;
    for stable in [false, true] {
        let (solo, own_kv, solo_ms, _, _) = capture(&[0], stable)?;
        let mut packed = Vec::new();
        for order in [[0, 1], [1, 0]] {
            let (y, kv, ms, activity, timing) = capture(&order, stable)?;
            let mut result =
                json!({"order":order,"difference":measure(&solo,&y),"same_kv":kv==own_kv,"ms":ms});
            if let Some(activity) = activity {
                result["activity"] = activity;
            }
            if let Some(timing) = timing {
                result["timing"] = timing;
            }
            packed.push(result);
        }
        reports.push(json!({"stable_reads":stable,"solo_ms":solo_ms,"solo_vs_original":measure(&original,&solo),"packed":packed}));
    }
    Ok(json!({"layer":layer,"prompt_lengths":lengths,"cases":reports}))
}

fn window_setup() -> Result<Value> {
    use std::hint::black_box;

    let mut cases = Vec::new();
    for (lengths, starts) in [
        ([41, 173], [0, 0]),
        ([41, 497], [0, 0]),
        ([317, 707], [31_901, 32_013]),
    ] {
        let shape = WindowShape::new(512, 2, lengths.iter().sum(), 524_288)?;
        let plan = WindowPlan::new(
            shape,
            &std::array::from_fn::<_, 2, _>(|slot| WindowSequence {
                slot,
                start: starts[slot],
                rows: lengths[slot],
            }),
        )?;
        let positions = plan.positions().iter().map(|&p| [p; 3]).collect::<Vec<_>>();
        let reference = || -> Result<_> {
            let write = (0..positions.len())
                .map(|r| plan.staging_slot(r).unwrap())
                .collect::<Vec<_>>();
            let rows = (0..positions.len())
                .map(|r| plan.visible(r).unwrap().collect::<Vec<_>>())
                .collect::<Vec<_>>();
            AttentionBatch::new(
                shape.rows(),
                &positions,
                &write,
                &rows.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            )
        };
        let direct = || AttentionBatch::window(&plan, &positions);
        let sample = |run: &dyn Fn() -> Result<AttentionBatch>| -> Result<f64> {
            let start = Instant::now();
            for _ in 0..8 {
                black_box(run()?);
            }
            Ok(start.elapsed().as_secs_f64() * 1e3 / 8.)
        };
        black_box(reference()?);
        black_box(direct()?);
        let times = (0..6)
            .map(|_| -> Result<_> {
                Ok([sample(&reference)?, sample(&direct)?, sample(&reference)?])
            })
            .collect::<Result<Vec<_>>>()?;
        cases.push(
            json!({"rows": lengths, "has_committed_prefix": starts[0] > 0,
                          "control_direct_control_ms": times}),
        );
    }
    Ok(json!({"cases": cases}))
}

fn main() -> Result<()> {
    let path = env::args_os().nth(1).context("expected HY4 fixed assets")?;
    if path == "--window-setup" {
        serde_json::to_writer(io::stdout().lock(), &window_setup()?)?;
        return Ok(());
    }
    let args = env::args_os().skip(2).collect::<Vec<_>>();
    let key_boundary = args.iter().any(|v| v == "--key-boundary");
    let single_query = key_boundary || args.iter().any(|v| v == "--single-query");
    let root = Path::new(&path);
    let cfg: Value = serde_json::from_reader(File::open(root.join("config.json"))?)?;
    let text: Text = serde_json::from_value(cfg["text_config"].clone())?;
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some() && uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one Meshify-admitted GPU UUID"
    );
    let trace = args
        .iter()
        .position(|v| v == "--trace-activity")
        .map(|i| {
            ActivityTrace::open(
                args.get(i + 1)
                    .context("expected activity collector path")?,
            )
        })
        .transpose()?;
    let mut gpu = Gpu::open_ampweave(&uuid)?;
    gpu.full_precision_reduction(true)?;
    gpu.set_small_matmul_width(PAD)?;
    let archive = WeightArchive::open(root)?;
    if args.iter().any(|v| v == "--packed-prefill") {
        gpu.set_stable_bf16_matmul(true);
        let lengths = if args.iter().any(|v| v == "--wide") {
            [41, 497]
        } else {
            [41, 173]
        };
        let bench = args.iter().any(|v| v == "--bench-packed");
        ensure!(
            !bench || trace.is_none(),
            "measure packed timing separately from activity tracing"
        );
        let report = packed_prefill(&gpu, &archive, &text, lengths, trace.as_ref(), bench)?;
        serde_json::to_writer(io::stdout().lock(), &report)?;
        return Ok(());
    }
    let cases = |prefix, serial_keys| {
        [
            Attention::DeepseekSparseAttention,
            Attention::SlidingAttention,
        ]
        .into_iter()
        .map(|kind| {
            compare(
                &gpu,
                &archive,
                &text,
                kind,
                prefix,
                single_query,
                serial_keys,
            )
        })
        .collect::<Result<Vec<_>>>()
    };
    let result = if key_boundary {
        let boundaries = [45, 77]
            .into_iter()
            .map(|prefix| {
                Ok(
                    json!({"prefix_rows":prefix,"shared_width":cases(prefix, false)?,
                "serial_widths":cases(prefix, true)?}),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        json!({"measured":true, "verify_rows":VERIFY, "boundaries":boundaries})
    } else {
        json!({"measured": true, "prefix_rows": PREFIX, "verify_rows": VERIFY,
                "single_query_reads": single_query, "attention": cases(PREFIX, false)?})
    };
    serde_json::to_writer(io::stdout().lock(), &result)?;
    Ok(())
}
