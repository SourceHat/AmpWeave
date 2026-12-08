use super::*;
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, path::PathBuf, time::Instant};

#[test]
fn shared_tail_uses_the_minimum_number_of_projections_without_repacking_full_panels() {
    let mut savings = 0;
    for panel in [5_usize, 12, 20, 32] {
        for g in 0..=panel * 2 {
            for s in 0..=panel * 2 {
                let separate = g.div_ceil(panel) + s.div_ceil(panel);
                match shared_score_tail(g, s, panel) {
                    Some((gt, st)) => {
                        assert!(gt > 0 && st > 0 && gt + st <= panel);
                        assert!((g - gt).is_multiple_of(panel) && (s - st).is_multiple_of(panel));
                        assert_eq!(separate - 1, (g + s).div_ceil(panel));
                        savings += 1;
                    }
                    None => assert_eq!(separate, (g + s).div_ceil(panel)),
                }
            }
        }
    }
    assert!(savings > 1000);
}

fn compare_head() -> Result<Value> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        std::env::var_os("MESHIFY_JOB_ID").is_some()
            && uuid.starts_with("GPU-")
            && !uuid.contains(',')
    );
    let dir = PathBuf::from(std::env::var_os("AMPWEAVE_QWEN4_MIX_MODEL").context("model path")?);
    let layout = DecoderLayout::read(&dir)?;
    ensure!(layout.is_qwen4_moe(), "expected Qwen4");
    let archive = layout.open_weights(&dir)?;
    let mut gpu = Gpu::open_ampweave(&uuid)?;
    gpu.set_stable_fp16_matmul(true);
    gpu.use_fp16_wide_prefetch = true;
    let staging = gpu.staging_scope();
    let mut head = Head::load(
        &gpu,
        &archive,
        &layout,
        Limits {
            context: 4096,
            pool: 8192,
            rows: 96,
            slots: 8,
            rewind: 3,
            cache_encoding: Encoding::Rotated,
            partitioned_projections: false,
            vision: false,
            draft: Some(DraftLimits {
                active_slots: 8,
                depth: 3,
                int8_head: false,
                expert_precision: Default::default(),
            }),
            reserve_bytes: 2 << 30,
            vram_limit_bytes: Some(8 << 30),
            workspace_bytes: 1 << 30,
        },
    )?;
    staging.finish()?;
    head.panel_rows = head.winners.len();
    ensure!(head.panel_rows == 32);
    let width = layout.streams * layout.text.hidden_size;
    let source = gpu.upload(
        &(0..96 * width)
            .map(|i| ((i * 37 + (i / width) * 119) % 317) as f32 / 137. - 1.)
            .collect::<Vec<_>>(),
    )?;
    let mut cases = Vec::new();
    let mut exact = true;
    for (g, s) in [(1, 1), (3, 9), (15, 17), (34, 35), (21, 18)] {
        let selected = (0..g + s).rev().collect::<Vec<_>>();
        let (greedy, sampled) = selected.split_at(g);
        let (picks, scores) = (
            head.pick(&gpu, &source, greedy, width)?,
            head.score(&gpu, &source, sampled, width)?,
        );
        let (combined, logits) = head.score_verification(&gpu, &source, greedy, sampled, width)?;
        ensure!(
            picks.len() == g
                && combined.len() == g
                && scores.len() == s
                && logits.rows().count() == s
        );
        let mut words = 0;
        let unmatched = scores
            .iter()
            .zip(logits.rows())
            .try_fold(0, |n, (a, b)| -> Result<_> {
                ensure!(a.len() == head.vocabulary && b.len() == a.len());
                words += a.len();
                Ok(n + a
                    .iter()
                    .zip(b)
                    .filter(|(a, b)| !a.is_finite() || a.to_bits() != b.to_bits())
                    .count())
            })?;
        let argmax_match = picks == combined && picks.iter().all(Option::is_some);
        exact &= argmax_match && unmatched == 0;
        let mut measure = |shared| -> Result<f64> {
            let start = Instant::now();
            if shared {
                std::hint::black_box(
                    head.score_verification(&gpu, &source, greedy, sampled, width)?,
                );
            } else {
                let greedy = head.pick(&gpu, &source, greedy, width)?;
                let mut panels = Vec::new();
                head.score_panels(&gpu, &source, sampled, width, |panel| panels.push(panel))?;
                std::hint::black_box((greedy, panels));
            }
            Ok(start.elapsed().as_secs_f64() * 1e3)
        };
        let samples = (0..6)
            .map(|_| Ok([measure(false)?, measure(true)?, measure(false)?]))
            .collect::<Result<Vec<_>>>()?;
        cases.push(json!({
            "greedy_rows":g,"sampled_rows":s,"score_words":words,"changed_words":unmatched,
            "greedy_picks_match":argmax_match,
            "saved_projection":shared_score_tail(g,s,32).is_some(),"bracketed_ms":samples,
        }));
    }
    Ok(json!({"passed":exact,"vocabulary":head.vocabulary,"cases":cases}))
}

#[test]
#[ignore = "requires one Meshify-admitted GPU and the original Qwen4 weights"]
fn shared_qwen4_vocabulary_keeps_greedy_picks_and_sampled_logits() -> Result<()> {
    let result = compare_head().unwrap_or_else(|error| {
        json!({
            "passed":false,"failure_site":error.to_string(),
            "driver_status":error.downcast_ref::<cudarc::driver::DriverError>().map(|e| e.0 as u32)
        })
    });
    let path = std::env::var_os("AMPWEAVE_QWEN4_MIX_REPORT").context("report path")?;
    let mut out = OpenOptions::new().create_new(true).write(true).open(path)?;
    serde_json::to_writer_pretty(&mut out, &result)?;
    writeln!(out)?;
    ensure!(
        result["passed"] == true,
        "shared Qwen4 vocabulary comparison failed"
    );
    Ok(())
}
