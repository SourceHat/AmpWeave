use super::*;
use serde_json::json;
use std::{
    fs::OpenOptions,
    hint::{black_box, spin_loop},
    io::Write,
    path::PathBuf,
    time::{Duration, Instant},
};

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut x = *state;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[test]
#[ignore = "benchmarks the original Qwen4 table on the host"]
fn qwen4_ple_dispatch_cutoffs_on_original_rows() -> Result<()> {
    const CONTROL: usize = 2048;
    let path = PathBuf::from(std::env::var_os("AMPWEAVE_PLE_MODEL").context("Qwen4 model")?);
    let layout = DecoderLayout::read(&path)?;
    ensure!(layout.is_qwen4_moe(), "expected original Qwen4 table");
    let table = NgramTable::open(&path)?;
    let pool = crate::engram_io::readers().context("PLE reader pool")?;
    let mut cases = Vec::new();
    let mut verified = 0;
    for (tokens, repeated) in [
        (1, false),
        (8, false),
        (16, false),
        (32, false),
        (64, false),
        (96, false),
        (128, false),
        (256, false),
        (512, false),
        (64, true),
        (256, true),
        (512, true),
    ] {
        let mut state = 1796403259_u64.wrapping_add(tokens as u64);
        let base = (0..13)
            .map(|_| (splitmix(&mut state) % layout.text.vocab_size as u64) as u32)
            .collect::<Vec<_>>();
        let ids = (0..tokens)
            .map(|i| {
                if repeated {
                    base[i % base.len()]
                } else {
                    (splitmix(&mut state) % layout.text.vocab_size as u64) as u32
                }
            })
            .collect::<Vec<_>>();
        let rows = table.indices(&ids, tokens)?;
        let control = table.fetch_with(&rows, CONTROL, || None)?;
        let unique = control.words.len() / table.row_words;
        let repeats = (4096 / unique.max(1)).clamp(8, 128);
        let measure = |min| -> Result<f64> {
            let began = Instant::now();
            for _ in 0..repeats {
                black_box(table.fetch_with(black_box(&rows), min, || Some(pool))?);
            }
            Ok(began.elapsed().as_secs_f64() * 1e6 / repeats as f64)
        };
        let mut thresholds = Vec::new();
        for min in [128, 256, 512, 1024] {
            let checked = table.fetch_with(&rows, min, || Some(pool))?;
            ensure!(
                checked.words == control.words && checked.inverse == control.inverse,
                "PLE dispatch changed rows or inverse positions"
            );
            verified += checked.words.len() + checked.inverse.len();
            measure(CONTROL)?;
            measure(min)?;
            let samples: Vec<_> = (0..6)
                .map(|_| Ok([measure(CONTROL)?, measure(min)?, measure(CONTROL)?]))
                .collect::<Result<_>>()?;
            thresholds.push(json!({"minimum_runs":min,"samples_us":samples}));
        }
        cases.push(json!({
            "tokens":tokens,"repeated":repeated,"rows":rows.len(),"unique":unique,
            "repeats_per_sample":repeats,"thresholds":thresholds,
        }));
    }
    let report = std::env::var_os("AMPWEAVE_PLE_REPORT").context("result path")?;
    let mut out = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(report)?;
    serde_json::to_writer_pretty(
        &mut out,
        &json!({
            "passed":true,"verified_words_and_positions":verified,"reader_threads":pool.current_num_threads(),
            "control_minimum_runs":CONTROL,"warm":true,"cases":cases,
        }),
    )?;
    writeln!(out)?;
    Ok(())
}

#[test]
#[ignore = "measures lookahead against the original Qwen4 table on the host"]
fn qwen4_ple_lookahead_on_original_rows() -> Result<()> {
    let path = PathBuf::from(std::env::var_os("AMPWEAVE_PLE_MODEL").context("Qwen4 model")?);
    let layout = DecoderLayout::read(&path)?;
    ensure!(layout.is_qwen4_moe(), "expected original Qwen4 table");
    let mut reader = PleReadAhead::new(NgramTable::open(&path)?);
    let mut cases = Vec::new();
    let mut verified = 0;
    let mut hits = 0;
    for (tokens, repeated) in [(32, false), (128, false), (512, false), (512, true)] {
        let preceding = reader.table().layout.ngram_size - 1;
        let mut seed = 0xCC87_F95D_3CCA_D00Du64 ^ tokens as u64;
        let mut token = || (splitmix(&mut seed) % layout.text.vocab_size as u64) as u32;
        let base: Vec<_> = (0..19).map(|_| token()).collect();
        let history: Vec<_> = (0..tokens + preceding)
            .map(|i| {
                if repeated {
                    base[i % base.len()]
                } else {
                    token()
                }
            })
            .collect();
        let rows = reader.table().indices(&history, tokens)?;
        let reference = reader.table().fetch(&rows)?;
        let unique = reference.words.len() / reader.table().row_words;
        let mut overlaps = Vec::new();
        for micros in [0, 250, 2_000] {
            let overlap = Duration::from_micros(micros);
            let mut bracket = |ahead: bool| -> Result<_> {
                let mut times = [0.; 3];
                for _ in 0..8 {
                    let start = Instant::now();
                    if ahead {
                        reader.prepare_prefill(Some((&history, tokens)));
                        reader.start_prepared();
                    }
                    times[0] += start.elapsed().as_secs_f64();
                    let interval = Instant::now();
                    while interval.elapsed() < overlap {
                        spin_loop();
                    }
                    let requested = (!ahead)
                        .then(|| reader.table().indices(black_box(&history), tokens))
                        .transpose()?;
                    let fetch = Instant::now();
                    let found = if let Some(requested) = requested {
                        reader.table().fetch(&requested)?
                    } else {
                        hits += 1;
                        reader
                            .take_prefill(&history[..preceding], &history[preceding..])
                            .context("benchmark lookahead miss")?
                    };
                    times[1] += fetch.elapsed().as_secs_f64();
                    times[2] += start.elapsed().saturating_sub(overlap).as_secs_f64();
                    ensure!(found.words == reference.words && found.inverse == reference.inverse);
                    verified += found.words.len() + found.inverse.len();
                }
                Ok(times.map(|seconds| seconds * 1e6 / 8.))
            };
            let samples: Vec<_> = (0..6)
                .map(|_| Ok([bracket(false)?, bracket(true)?, bracket(false)?]))
                .collect::<Result<_>>()?;
            overlaps.push(json!({"overlap_us":micros,"brackets_us":samples}));
        }
        cases.push(
            json!({"tokens":tokens,"repeated":repeated,"rows":rows.len(),
            "unique":unique,"overlaps":overlaps}),
        );
    }
    let report = std::env::var_os("AMPWEAVE_PLE_REPORT").context("result path")?;
    let mut out = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(report)?;
    serde_json::to_writer_pretty(
        &mut out,
        &json!({
            "passed":true,"verified_words_and_positions":verified,"lookahead_hits":hits,
            "samples_per_arm":8,"warm":true,"cases":cases,
            "timing_columns":["issue","fetch","total_less_overlap"],
        }),
    )?;
    writeln!(out)?;
    Ok(())
}
