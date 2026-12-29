//! Compare ordered and ordinary Inkling with one verified model load.
use ampweave_core::{
    ampweave::{Checkpoint, PAGE},
    model::SnapshotSeal,
    scheduler::{Batch, ScoreRow, Work},
};
use ampweave_cuda::native::{Gpu, inkling::InklingRunner};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, path::Path, time::Instant};

const CHUNK: usize = 512;
const SHORT: usize = 4096;
const LONG: usize = 32_768;

#[derive(Clone, Copy, Eq, PartialEq)]
enum Suite {
    Parity,
    Decode,
    Prefill,
}

impl Suite {
    fn parse(name: &str) -> Result<Self> {
        match name {
            "parity" => Ok(Self::Parity),
            "decode" => Ok(Self::Decode),
            "prefill32k" => Ok(Self::Prefill),
            _ => anyhow::bail!("expected parity, decode, or prefill32k"),
        }
    }
}

struct Fixture {
    context: usize,
    vocab: u32,
}

impl Fixture {
    fn work(&self, lane: usize, start: usize, rows: usize, prefill: bool, logits: bool) -> Work {
        let first = (lane * self.context.div_ceil(PAGE)) as u32;
        let tokens = (start..start + rows)
            .map(|p| {
                let x = ((p + lane * 1777) as u32).wrapping_mul(0x9e37_79b9);
                17 + (x ^ x.rotate_left(13)) % (self.vocab - 17)
            })
            .collect();
        Work {
            id: lane as u64 + 1,
            start_pos: start,
            tokens,
            pages: (first..first + (start + rows).div_ceil(PAGE) as u32).collect(),
            logits,
            prefill,
            save_state: false,
        }
    }

    fn prefill(
        &self,
        runner: &mut InklingRunner,
        lanes: &[usize],
        len: usize,
        chunk: usize,
        score: bool,
        timed: bool,
    ) -> Result<(Vec<f32>, Option<f64>)> {
        runner.schedule(&[], &[], &[])?;
        let live = lanes.iter().map(|&i| i as u64 + 1).collect::<Vec<_>>();
        runner.schedule(&live, &[], &[])?;
        let batches = lanes
            .iter()
            .flat_map(|&lane| {
                (0..len).step_by(chunk).map(move |base| {
                    let rows = chunk.min(len - base);
                    Batch {
                        epoch: 0,
                        items: vec![self.work(lane, base, rows, true, score && base + rows == len)],
                    }
                })
            })
            .collect::<Vec<_>>();
        let start = timed.then(Instant::now);
        let mut result = Vec::new();
        for batch in &batches {
            result.extend(
                runner
                    .forward(batch)?
                    .into_iter()
                    .flat_map(|(_, logits)| logits),
            );
        }
        let ms = start.map(|s| s.elapsed().as_secs_f64() * 1000.);
        ensure!(
            result.len()
                == if score {
                    self.vocab as usize * lanes.len()
                } else {
                    0
                }
                && result.iter().all(|v| v.is_finite()),
            "invalid prefill scores"
        );
        Ok((result, ms))
    }

    #[expect(clippy::too_many_arguments)]
    fn decode(
        &self,
        runner: &mut InklingRunner,
        lanes: &[usize],
        len: usize,
        count: usize,
        sample_rows: usize,
        graph: bool,
        timed: bool,
    ) -> Result<Decode> {
        runner.set_decode_replay(graph);
        runner.set_pair_decode_replay(graph && lanes.len() == 2)?;
        self.prefill(runner, lanes, len, CHUNK, false, false)?;
        let warm = 4;
        let batches = (0..warm + count * sample_rows + 1)
            .map(|offset| Batch {
                epoch: offset as u64,
                items: lanes
                    .iter()
                    .map(|&lane| self.work(lane, len + offset, 1, false, true))
                    .collect(),
            })
            .collect::<Vec<_>>();
        for batch in &batches[..warm] {
            ensure!(runner.score(batch, true)?.len() == lanes.len());
        }
        let mut picks = vec![Vec::new(); lanes.len()];
        let mut samples = Vec::new();
        let steps = &batches[warm..batches.len() - 1];
        for sample in steps.chunks_exact(sample_rows) {
            let begin = timed.then(Instant::now);
            for batch in sample {
                let scores = runner.score(batch, true)?;
                ensure!(scores.len() == lanes.len());
                for (i, (id, score)) in scores.into_iter().enumerate() {
                    let ScoreRow::Greedy(token) = score else {
                        anyhow::bail!("expected device greedy scores");
                    };
                    ensure!(id == lanes[i] as u64 + 1 && token < self.vocab);
                    picks[i].push(token);
                }
            }
            if let Some(begin) = begin {
                samples.push(begin.elapsed().as_secs_f64() * 1000. / sample_rows as f64);
            }
        }
        let logits = runner.forward(batches.last().unwrap())?;
        ensure!(
            logits.len() == lanes.len()
                && logits
                    .iter()
                    .enumerate()
                    .all(|(i, (id, v))| *id == lanes[i] as u64 + 1
                        && v.len() == self.vocab as usize
                        && v.iter().all(|x| x.is_finite()))
        );
        let replay = if lanes.len() == 2 {
            runner.has_pair_decode_replay()
        } else {
            runner.has_decode_replay()
        };
        ensure!(graph == replay, "requested decode replay was not executed");
        Ok(Decode {
            samples,
            picks,
            logits: logits.into_iter().map(|(_, v)| v).collect(),
        })
    }
}

struct Decode {
    samples: Vec<f64>,
    picks: Vec<Vec<u32>>,
    logits: Vec<Vec<f32>>,
}

fn differing(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

fn check_pair(a: &Decode, b: &Decode, offset: usize) -> Result<usize> {
    ensure!(b.logits.len() + offset <= a.logits.len());
    let mut words = 0;
    for (i, scores) in b.logits.iter().enumerate() {
        ensure!(
            differing(&a.logits[i + offset], scores) == 0 && a.picks[i + offset] == b.picks[i],
            "decode mode or lane width changed output"
        );
        words += scores.len();
    }
    Ok(words)
}

fn compare(
    runner: &mut InklingRunner,
    fixture: &Fixture,
    suite: Suite,
    phase: &mut &'static str,
) -> Result<Value> {
    if suite == Suite::Parity {
        runner.set_ordered_math(true);
        *phase = "prefill_across_chunk_widths";
        let (a, _) = fixture.prefill(runner, &[0], 2057, 512, true, false)?;
        let (b, _) = fixture.prefill(runner, &[0], 2057, 256, true, false)?;
        ensure!(
            differing(&a, &b) == 0,
            "cold chunk size changed ordered logits"
        );
        // Timed-size decode advances past the 2048-token interval boundary.
        *phase = "replay_across_partition_boundary";
        let pair = fixture.decode(runner, &[0, 1], 2039, 2, 8, true, false)?;
        let eager = fixture.decode(runner, &[0, 1], 2039, 2, 8, false, false)?;
        let words = check_pair(&pair, &eager, 0)?;
        *phase = "solo_vs_pair";
        let s0 = fixture.decode(runner, &[0], 2039, 2, 8, true, false)?;
        let s1 = fixture.decode(runner, &[1], 2039, 2, 8, true, false)?;
        let solo_words = check_pair(&pair, &s0, 0)? + check_pair(&pair, &s1, 1)?;
        return Ok(json!({
            "passed": true, "timing_claim": false,
            "cold_prefill_chunk_sizes": [512, 256], "cold_logits_matched": a.len(),
            "pair_graph_vs_eager_logits_matched": words,
            "pair_vs_solo_logits_matched": solo_words,
            "checked_decode_steps_per_lane":16, "partition_boundary":2048,
        }));
    }
    if suite == Suite::Decode {
        *phase = "timed_decode";
        let mut panel = Vec::new();
        for lanes in [&[0][..], &[0, 1][..]] {
            let mut trials = Vec::new();
            for ordered in [false, true, false] {
                runner.set_ordered_math(ordered);
                trials.push(fixture.decode(runner, lanes, 2048, 6, 16, true, true)?);
            }
            let [left, candidate, right]: [Decode; 3] = trials.try_into().ok().unwrap();
            check_pair(&left, &right, 0)?;
            let changed = left
                .picks
                .iter()
                .flatten()
                .zip(candidate.picks.iter().flatten())
                .filter(|(x, y)| x != y)
                .count();
            panel.push(json!({
                "concurrency":lanes.len(),"control_ms_per_step":left.samples,
                "ordered_ms_per_step":candidate.samples,"second_control_ms_per_step":right.samples,
                "different_greedy_choices":changed, "tokens_compared":lanes.len()*6*16,
            }));
        }
        return Ok(json!({"passed":true,"cases":panel,"prompt_tokens":2048,"sample_steps":16}));
    }
    *phase = "timed_32k_prefill";
    let mut arms = Vec::new();
    for ordered in [false, true, false] {
        runner.set_ordered_math(ordered);
        fixture.prefill(runner, &[0], 1024, CHUNK, true, false)?;
        arms.push(fixture.prefill(runner, &[0], LONG, CHUNK, true, true)?);
    }
    let [(a, x), (b, y), (c, z)]: [(Vec<f32>, Option<f64>); 3] = arms.try_into().ok().unwrap();
    ensure!(differing(&a, &c) == 0, "32K prefill control changed scores");
    Ok(
        json!({"passed":true,"prompt_tokens":LONG,"chunk_rows":CHUNK,
        "control_ms":x,"ordered_ms":y,"second_control_ms":z,
        "different_logits":differing(&a,&b)}),
    )
}

fn run(root: &Path, suite: Suite, phase: &mut &'static str) -> Result<Value> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    *phase = "sealed_load";
    let seal = SnapshotSeal::read(&root.join("snapshot.lock.json"))?;
    let checkpoint = Checkpoint::prepare_streaming(root, &seal)?;
    ensure!(
        !checkpoint.is_stock_exl3(),
        "requires the mixed Inkling AmpWeave checkpoint"
    );
    let context = if suite == Suite::Prefill { LONG } else { SHORT };
    let fixture = Fixture {
        context,
        vocab: checkpoint.config.text_config.unpadded_vocab_size as u32,
    };
    let eos = checkpoint.config.eos_token_id;
    let gpu = Gpu::open_ampweave(&uuid)?;
    let mut runner = InklingRunner::load(
        gpu,
        checkpoint,
        context,
        context * 2,
        2,
        CHUNK,
        Some(40 << 30),
    )?;
    runner.enable_gpu_greedy()?;
    runner.warmup(eos)?;
    let mut result = compare(&mut runner, &fixture, suite, phase)?;
    result["checkpoint_revision"] = seal.revision.into();
    result["context"] = context.into();
    Ok(result)
}

fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    ensure!(
        args.len() == 3,
        "usage: inkling_ordered_compare CHECKPOINT REPORT parity|decode|prefill32k"
    );
    let suite = Suite::parse(args[2].to_str().context("suite")?)?;
    let mut phase = "configure";
    let result = run(Path::new(&args[0]), suite, &mut phase)
        .unwrap_or_else(|_| json!({"passed":false,"failure_site":phase}));
    let mut report = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&args[1])?;
    serde_json::to_writer_pretty(&mut report, &result)?;
    writeln!(report)?;
    ensure!(
        result["passed"] == true,
        "ordered Inkling comparison failed"
    );
    Ok(())
}
