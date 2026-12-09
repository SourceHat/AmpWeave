use super::*;

#[test]
fn compact_retry_keeps_the_other_lane_and_its_random_draws() {
    use ampweave_core::scheduler::{CompactScoreRow, GenerationRow};
    // Each lane accepts the first proposal. Only the second lane then needs a retry.
    let entries = [0, 0.0_f32.to_bits(), 1, (-2.0_f32).to_bits()];
    let good = CompactScoreRow {
        vocabulary: 8192,
        best: 0.0,
        cutoff: -20.0,
        entries: &entries,
    };
    let first = [good, good];
    let second = [
        good,
        CompactScoreRow {
            entries: &[],
            ..good
        },
    ];
    let lanes = [
        CompactDraftLane {
            index: 0,
            proposals: &[0],
            scores: &first,
        },
        CompactDraftLane {
            index: 1,
            proposals: &[0],
            scores: &second,
        },
    ];
    let states = std::array::from_fn::<_, 2, _>(|_| {
        Some(CompactState {
            temperature: 1.0,
            top_p: 0.5,
            top_k: None,
            rng: ChaCha8Rng::seed_from_u64(47),
        })
    });
    let (results, updates) = verify_compact(&mut Sampler::default(), &lanes, &states, &[]);
    assert!(
        matches!(&results[0], Some((GenerationRow::Verified { tokens, .. }, 2)) if tokens == &[0, 0])
    );
    assert!(results[1].is_none());
    assert_eq!(updates.len(), 1);
    assert_eq!(updates[0].0, 0);
    assert!(updates[0].1.get_word_pos() > 0);
    assert!(
        states
            .iter()
            .all(|s| s.as_ref().unwrap().rng.get_word_pos() == 0)
    );
}
use ampweave_core::scheduler::{GenerationRow, ScoreRow};
use anyhow::{Context, Result, ensure};
use rand::{Rng, SeedableRng};
use serde_json::json;
use std::{fs::OpenOptions, hint::black_box, io::Write, time::Instant};

struct Fixture {
    scores: Vec<Vec<f32>>,
    proposals: [u32; 2],
    seed: u64,
}

impl Fixture {
    fn new(vocab: usize, index: usize, sharp: bool) -> Result<Self> {
        let seed = 195_221 + 17 * index as u64;
        let mut data = ChaCha8Rng::seed_from_u64(seed ^ 0x86CB_A771);
        let scores: Vec<Vec<f32>> = (0..3)
            .map(|step| {
                (0..vocab)
                    .map(|i| {
                        let score = data.random::<f32>() * 16. - 8.;
                        if sharp && (i + step + index).is_multiple_of(193) {
                            score + 24.
                        } else {
                            score
                        }
                    })
                    .collect()
            })
            .collect();
        let mut control = Sampler::default();
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let proposals = [
            control.sample(&scores[0], 0.8, 0.95, &mut rng)?,
            control.sample(&scores[1], 0.8, 0.95, &mut rng)?,
        ];
        Ok(Self {
            scores,
            proposals,
            seed,
        })
    }

    fn views(&self) -> Vec<&[f32]> {
        self.scores.iter().map(Vec::as_slice).collect()
    }

    fn task<'a>(&'a self, index: usize, scores: &'a [&'a [f32]]) -> Task<'a> {
        Task {
            lane: DraftLane {
                index,
                proposals: &self.proposals,
                scores,
            },
            temperature: 0.8,
            top_p: 0.95,
            top_k: None,
            rng: ChaCha8Rng::seed_from_u64(self.seed),
        }
    }
}

fn unpack((row, committed): DraftVerification) -> (Vec<u32>, usize, usize) {
    match row {
        GenerationRow::Verified { tokens, proposed } => (tokens, proposed, committed),
        GenerationRow::Single(ScoreRow::Invalid) => (Vec::new(), 0, committed),
        _ => panic!("expected a verified or invalid draft"),
    }
}

#[test]
fn parallel_verification_preserves_causal_picks_and_rng() -> Result<()> {
    let vocab = 8193;
    let pool = ThreadPoolBuilder::new().num_threads(3).build()?;
    let mut fixtures = (0..4)
        .map(|i| Fixture::new(vocab, i, i % 2 == 0))
        .collect::<Result<Vec<_>>>()?;
    // Reject immediately, stop at EOS after one accepted token, or fail
    // on the second row. The fourth lane accepts both proposals.
    fixtures[0].proposals[0] = (fixtures[0].proposals[0] + 1) % vocab as u32;
    let eos = fixtures[1].proposals[1];
    ensure!(fixtures[1].proposals[0] != eos);
    fixtures[2].scores[1][0] = f32::NAN;
    ensure!(fixtures[2].proposals[0] != eos);
    let views: Vec<_> = fixtures.iter().map(Fixture::views).collect();
    let tasks = || {
        fixtures
            .iter()
            .zip(&views)
            .enumerate()
            .map(|(i, (f, v))| f.task(i, v))
            .collect::<Vec<_>>()
    };
    let mut serial = tasks();
    let mut parallel = tasks();
    let mut scratch = Sampler::default();
    let expected: Vec<_> = serial
        .iter_mut()
        .map(|task| unpack(task.verify(&mut scratch, &[eos])))
        .collect();
    let actual: Vec<_> = finish(&pool, &mut parallel, &[eos])
        .into_iter()
        .map(unpack)
        .collect();
    assert_eq!(expected, actual);
    assert_eq!(
        [actual[0].2, actual[1].2, actual[2].2, actual[3].2],
        [1, 2, 0, 3]
    );
    for (reference, candidate) in serial.iter_mut().zip(&mut parallel) {
        assert_eq!(reference.rng.random::<u64>(), candidate.rng.random::<u64>());
    }
    Ok(())
}

#[test]
#[ignore = "CPU timing on Qwen4-sized synthetic verification rows"]
fn qwen4_parallel_verification_benchmark() -> Result<()> {
    let path = std::env::var_os("AMPWEAVE_VERIFY_REPORT").context("verification result path")?;
    let mut report = OpenOptions::new().write(true).create_new(true).open(path)?;
    let mut scratch = Sampler::default();
    const VOCAB: usize = 248_320;
    for (shape, width) in [
        ("broad", 2),
        ("broad", 4),
        ("sharp", 2),
        ("sharp", 4),
        ("mixed", 4),
    ] {
        let fixtures = (0..width)
            .map(|i| {
                Fixture::new(
                    VOCAB,
                    i,
                    shape == "sharp" || (shape == "mixed" && i % 2 == 1),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let views: Vec<_> = fixtures.iter().map(Fixture::views).collect();
        let tasks = || {
            fixtures
                .iter()
                .zip(&views)
                .enumerate()
                .map(|(i, (f, v))| f.task(i, v))
                .collect::<Vec<_>>()
        };
        let pool = pool_for(&tasks().iter().map(|t| t.lane).collect::<Vec<_>>())
            .context("need multiple CPUs for the timing probe")?;
        let mut check_serial = tasks();
        let mut check_parallel = tasks();
        let expect = check_serial
            .iter_mut()
            .map(|t| unpack(t.verify(&mut scratch, &[])))
            .collect::<Vec<_>>();
        let got = finish(pool, &mut check_parallel, &[])
            .into_iter()
            .map(unpack)
            .collect::<Vec<_>>();
        assert!(expect.iter().all(|(_, _, committed)| *committed == 3));
        assert_eq!(expect, got);
        for (serial, parallel) in check_serial.iter_mut().zip(&mut check_parallel) {
            assert_eq!(serial.rng.random::<u64>(), parallel.rng.random::<u64>());
        }

        let mut sample = |parallel| -> f64 {
            let mut elapsed = 0.;
            for _ in 0..12 {
                let mut tasks = tasks();
                let start = Instant::now();
                if parallel {
                    black_box(finish(pool, black_box(&mut tasks), &[]));
                } else {
                    black_box(
                        tasks
                            .iter_mut()
                            .map(|task| task.verify(&mut scratch, &[]))
                            .collect::<Vec<_>>(),
                    );
                }
                elapsed += start.elapsed().as_secs_f64();
            }
            elapsed * 1e3 / 12.
        };
        sample(false);
        sample(true);
        let brackets = (0..6)
            .map(|_| [sample(false), sample(true), sample(false)])
            .collect::<Vec<_>>();
        writeln!(
            report,
            "{}",
            json!({
                "shape":shape,"lanes":width,"vocab":VOCAB,"threads":pool.current_num_threads(),
                "matched_draws":width*3,"checked_rngs":width,"bracketed_ms":brackets,
            })
        )?;
    }
    Ok(())
}
