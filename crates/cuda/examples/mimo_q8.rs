//! Compare asymmetric Q8 attention with an independent scalar reference.
use ampweave_core::ampweave::PAGE;
use ampweave_cuda::native::{
    Gpu,
    inkling_q8::PageTable,
    mimo_attention::{Attention, Cache, Inputs, KEY, Sequence, VALUE},
};
use anyhow::{Context, Result, ensure};
use half::f16;
use std::time::Instant;

const Q: usize = 64;
const CHUNK: usize = 256;

fn words(n: usize, seed: u32) -> Vec<u16> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f16::from_f32((state >> 16) as f32 / 32_768. - 1.).to_bits()
        })
        .collect()
}

fn decode_q8(original: &[u16]) -> Vec<f64> {
    original
        .chunks_exact(32)
        .flat_map(|group| {
            let source = group
                .iter()
                .map(|&v| f16::from_bits(v).to_f32())
                .collect::<Vec<_>>();
            let scale = source.iter().map(|v| v.abs()).fold(0.0, f32::max) / 127.;
            let scale = f16::from_f32(if scale > 0. {
                scale.max(2f32.powi(-24))
            } else {
                1.
            })
            .to_f32();
            source.into_iter().map(move |v| {
                f16::from_f32((v / scale).round_ties_even().clamp(-127., 127.) * scale).to_f64()
            })
        })
        .collect()
}

struct Fixture {
    q: Vec<u16>,
    k: Vec<u16>,
    v: Vec<u16>,
    sinks: Vec<u16>,
    keys: Vec<f64>,
    values: Vec<f64>,
    kv: usize,
    window: usize,
}

impl Fixture {
    fn new(tokens: usize, kv: usize, window: usize) -> Self {
        let k = words(tokens * kv * KEY, 24);
        let compact = words(tokens * kv * VALUE, 17);
        let mut values = Vec::with_capacity(tokens * kv * KEY);
        for head in compact.chunks_exact(VALUE) {
            values.extend_from_slice(head);
            values.extend(std::iter::repeat_n(
                f16::from_f32(19.).to_bits(),
                KEY - VALUE,
            ));
        }
        Self {
            q: words(tokens * Q * KEY, 13),
            keys: decode_q8(&k),
            values: decode_q8(&compact),
            k,
            v: values,
            kv,
            window,
            sinks: (0..Q)
                .map(|h| f16::from_f32(h as f32 / 11. - 2.).to_bits())
                .collect(),
        }
    }

    fn error(&self, pos: usize, indices: &[usize], got: &[u16]) -> Result<f64> {
        let start = if self.window > 0 {
            indices.len().saturating_sub(self.window)
        } else {
            0
        };
        let visible = &indices[start..];
        let mut numerator = 0.;
        let mut denominator = 0.;
        for h in 0..Q {
            let group = h / (Q / self.kv);
            let q = &self.q[(pos * Q + h) * KEY..(pos * Q + h + 1) * KEY];
            let q = q
                .iter()
                .map(|&v| f16::from_bits(v).to_f64())
                .collect::<Vec<_>>();
            let sink = if self.window > 0 {
                f16::from_bits(self.sinks[h]).to_f64()
            } else {
                f64::NEG_INFINITY
            };
            let scores = visible
                .iter()
                .map(|&j| {
                    let begin = (j * self.kv + group) * KEY;
                    q.iter()
                        .zip(&self.keys[begin..begin + KEY])
                        .map(|(q, k)| q * k)
                        .sum::<f64>()
                        / (KEY as f64).sqrt()
                })
                .collect::<Vec<_>>();
            let peak = scores.iter().copied().fold(sink, f64::max);
            let mut denom = (sink - peak).exp();
            let mut weighted = [0.; VALUE];
            for (&pos, &score) in visible.iter().zip(&scores) {
                let w = (score - peak).exp();
                denom += w;
                let begin = (pos * self.kv + group) * VALUE;
                for (i, value) in weighted.iter_mut().enumerate() {
                    *value += self.values[begin + i] * w;
                }
            }
            for i in 0..VALUE {
                let expected = weighted[i] / denom;
                let found = f16::from_bits(got[h * VALUE + i]).to_f64();
                ensure!(found.is_finite(), "non-finite MiMo attention output");
                numerator += (expected - found).powi(2);
                denominator += expected.powi(2);
            }
        }
        Ok((numerator / denominator).sqrt())
    }
}

fn compare(gpu: &Gpu, base: usize, kv: usize, window: usize) -> Result<String> {
    let data = Fixture::new(base + 3, kv, window);
    let q = gpu.upload(&data.q)?;
    let k = gpu.upload(&data.k)?;
    let v = gpu.upload(&data.v)?;
    let sinks = gpu.upload(&data.sinks)?;
    let mut attn = Attention::new(gpu, Q, kv, CHUNK)?;
    let capacity = (base + 3).next_multiple_of(PAGE);
    let table = if window == 0 {
        let ids = (0..u32::try_from(capacity / PAGE)?)
            .rev()
            .collect::<Vec<_>>();
        Some(PageTable::new(gpu, &ids, capacity)?)
    } else {
        None
    };
    let mut cache = if window > 0 {
        Cache::window(gpu, kv, window)?
    } else {
        Cache::paged(gpu, kv, capacity)?
    };
    let mut out = gpu.zeros((base + 3) * Q * VALUE)?;
    let input = || Inputs {
        query: &q,
        key: &k,
        value: &v,
        value_stride: KEY,
        sink: (window > 0).then_some(&sinks),
    };
    let mut prefill = 0.0f64;
    for first in (0..base).step_by(CHUNK) {
        let end = (first + CHUNK).min(base);
        attn.begin(
            gpu,
            &mut cache,
            input(),
            Sequence {
                base: first,
                rows: first..end,
                pages: table.as_ref(),
            },
            &mut out,
        )?
        .commit(end - first)?;
        if first == 0 || end == base {
            let all = gpu.download(&out)?;
            let p = end - 1;
            prefill =
                prefill.max(data.error(p, &(0..=p).collect::<Vec<_>>(), &all[p * Q * VALUE..])?);
        }
    }
    let started = Instant::now();
    attn.begin(
        gpu,
        &mut cache,
        input(),
        Sequence {
            base,
            rows: base..base + 2,
            pages: table.as_ref(),
        },
        &mut out,
    )?
    .commit(1)?;
    gpu.synchronize()?;
    let verification_ms = started.elapsed().as_secs_f64() * 1000.;
    let all = gpu.download(&out)?;
    let verify = [base, base + 1]
        .into_iter()
        .map(|p| data.error(p, &(0..=p).collect::<Vec<_>>(), &all[p * Q * VALUE..]))
        .collect::<Result<Vec<_>>>()?;
    // Replace the rejected row with a different fixed input at the same
    // logical position. It must not see data published by the proposal.
    let p = base + 2;
    attn.begin(
        gpu,
        &mut cache,
        input(),
        Sequence {
            base: base + 1,
            rows: p..p + 1,
            pages: table.as_ref(),
        },
        &mut out,
    )?
    .commit(1)?;
    let output = gpu.download(&out)?;
    let kept = (0..=base).chain([p]).collect::<Vec<_>>();
    let correction = data.error(p, &kept, &output[p * Q * VALUE..])?;
    ensure!(
        prefill < 0.003 && correction < 0.003 && verify.iter().all(|&v| v < 0.003),
        "MiMo attention exceeded scalar tolerance"
    );
    Ok(format!(
        r#"{{"prefix":{base},"window":{window},"kv_heads":{kv},"prefill_rms":{prefill},"verify_rms":{verify:?},"after_rejection_rms":{correction},"verify_ms":{verification_ms}}}"#
    ))
}

fn compare_flash(gpu: &Gpu) -> Result<()> {
    const PREFIX: usize = 8_448;
    let kv = 4;
    let data = Fixture::new(PREFIX + CHUNK + 1, kv, 0);
    let q = gpu.upload(&data.q)?;
    let k = gpu.upload(&data.k)?;
    let v = gpu.upload(&data.v)?;
    let input = || Inputs {
        query: &q,
        key: &k,
        value: &v,
        value_stride: KEY,
        sink: None,
    };
    let cap = (PREFIX + CHUNK + 1).next_multiple_of(PAGE);
    let pages = (0..u32::try_from(cap / PAGE)?).rev().collect::<Vec<_>>();
    let table = PageTable::new(gpu, &pages, cap)?;
    let mut cache = Cache::paged(gpu, kv, cap)?;
    let mut attn = Attention::new(gpu, Q, kv, CHUNK)?;
    let mut flash = gpu.zeros::<u16>((64 << 20) / 2)?;
    let mut out = gpu.zeros((PREFIX + CHUNK + 1) * Q * VALUE)?;
    let sequence = |base, rows| Sequence {
        base,
        rows,
        pages: Some(&table),
    };
    for at in (0..PREFIX).step_by(CHUNK) {
        let pending = attn.begin_with_workspace(
            gpu,
            &mut cache,
            input(),
            sequence(at, at..at + CHUNK),
            &mut out,
            Some(&mut flash),
        )?;
        ensure!(pending.used_flash(), "MiMo flash prefill was not selected");
        pending.commit(CHUNK)?;
    }
    let end = PREFIX + CHUNK;
    let mut medians = Vec::new();
    let mut samples = Vec::new();
    let mut outputs = Vec::new();
    let mut decode = Vec::new();
    for candidate in [false, true, false] {
        let mut timings = Vec::new();
        for _ in 0..6 {
            gpu.synchronize()?;
            let started = Instant::now();
            let pending = attn.begin_with_workspace(
                gpu,
                &mut cache,
                input(),
                sequence(PREFIX, PREFIX..end),
                &mut out,
                candidate.then_some(&mut flash),
            )?;
            ensure!(pending.used_flash() == candidate, "wrong MiMo prefill path");
            pending.commit(CHUNK)?;
            gpu.synchronize()?;
            timings.push(started.elapsed().as_secs_f64() * 1000.);
        }
        timings.sort_by(f64::total_cmp);
        medians.push((timings[2] + timings[3]) / 2.);
        samples.push(timings);
        let words = Q * VALUE;
        let read = gpu.download(&out)?;
        outputs.push(read[PREFIX * words..end * words].to_vec());
        attn.begin(
            gpu,
            &mut cache,
            input(),
            sequence(end, end..end + 1),
            &mut out,
        )?
        .commit(1)?;
        decode.push(gpu.download(&out)?[end * words..].to_vec());
    }
    let rms = |a: &[u16], b: &[u16]| {
        let mut diff = 0.;
        let mut norm = 0.;
        for (&x, &y) in a.iter().zip(b) {
            let lhs = f16::from_bits(x).to_f64();
            let rhs = f16::from_bits(y).to_f64();
            diff += (lhs - rhs).powi(2);
            norm += rhs * rhs;
        }
        (diff / norm).sqrt()
    };
    let relative_rms = rms(&outputs[1], &outputs[0]);
    let next_exact = decode.windows(2).all(|pair| pair[0] == pair[1]);
    let controls_exact = outputs[0] == outputs[2];
    let scalar_rms = data.error(
        end - 1,
        &(0..end).collect::<Vec<_>>(),
        &outputs[1][(CHUNK - 1) * Q * VALUE..],
    )?;
    let correctness = relative_rms < 0.003 && scalar_rms < 0.003 && next_exact && controls_exact;
    let faster = medians[1] < medians[0].min(medians[2]) * 0.95;
    println!(
        r#"{{"passed":{},"correctness":{correctness},"faster":{faster},"prefix":{PREFIX},"rows":{CHUNK},"relative_rms":{relative_rms},"scalar_rms":{scalar_rms},"next_decode_exact":{next_exact},"controls_exact":{controls_exact},"median_ms":{medians:?},"samples_ms":{samples:?}}}"#,
        correctness && faster
    );
    Ok(())
}

fn main() -> Result<()> {
    let id = std::env::var("CUDA_VISIBLE_DEVICES").context("select an admitted GPU UUID")?;
    ensure!(
        id.starts_with("GPU-") && !id.contains(','),
        "expected one admitted GPU"
    );
    let gpu = Gpu::open_ampweave(&id)?;
    if std::env::args().nth(1).as_deref() == Some("--flash") {
        return compare_flash(&gpu);
    }
    let cases = [compare(&gpu, 513, 4, 0)?, compare(&gpu, 141, 8, 128)?];
    println!(r#"{{"passed":true,"cases":[{}]}}"#, cases.join(","));
    Ok(())
}
