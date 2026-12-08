//! Benchmark full-model prefill over input token IDs supplied on stdin.
use ampweave_core::{
    ampweave::{Checkpoint, PAGE},
    model::SnapshotSeal,
    scheduler::{Batch, Work},
    sha256,
};
use ampweave_cuda::native::{Gpu, inkling::InklingRunner};
use anyhow::{Context, Result, ensure};
use std::{
    io::{self, BufRead},
    path::PathBuf,
    time::Instant,
};

fn main() -> Result<()> {
    let root = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .context("expected a model directory")?,
    );
    let device = std::env::var("CUDA_VISIBLE_DEVICES").context("select one admitted CUDA UUID")?;
    let started = Instant::now();
    let gpu = Gpu::open_ampweave(&device)?;
    let seal = SnapshotSeal::read(&root.join("snapshot.lock.json"))?;
    let model = Checkpoint::open(&root, &seal)?;
    let token = model.config.eos_token_id;
    let vocab = model.config.text_config.unpadded_vocab_size;
    let context = 65_536;
    let mut runner = InklingRunner::load(
        gpu,
        model,
        context,
        2 * context,
        2,
        PAGE,
        Some(36_u64 << 30),
    )?;
    runner.warmup(token)?;
    println!("ready {:.6}", started.elapsed().as_secs_f64());

    for (request, line) in io::stdin().lock().lines().enumerate() {
        let tokens = line?
            .split_ascii_whitespace()
            .map(str::parse::<u32>)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        ensure!(
            (PAGE..context).contains(&tokens.len())
                && tokens.iter().all(|&id| (id as usize) < vocab),
            "invalid prefill input"
        );
        let request = request as u64 + 1;
        runner.schedule(&[request], &[], &[])?;
        let started = Instant::now();
        let mut last = None;
        for (page, chunk) in tokens.chunks(PAGE).enumerate() {
            let start = page * PAGE;
            let final_chunk = start + chunk.len() == tokens.len();
            let scores = runner.forward(&Batch {
                epoch: page as u64,
                items: vec![Work {
                    id: request,
                    start_pos: start,
                    tokens: chunk.to_vec(),
                    pages: (0..=page as u32).collect(),
                    logits: final_chunk,
                    prefill: true,
                    save_state: false,
                }],
            })?;
            if final_chunk {
                last = Some(scores);
            }
        }
        let elapsed = started.elapsed();
        let mut last = last.context("missing prefill scores")?;
        ensure!(last.len() == 1 && last[0].0 == request);
        let logits = last.pop().unwrap().1;
        ensure!(logits.len() == vocab && logits.iter().all(|x| x.is_finite()));
        let bytes = logits
            .into_iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect::<Vec<_>>();
        println!(
            "prefill {} {:.6} {}",
            tokens.len(),
            elapsed.as_secs_f64(),
            sha256(&bytes)
        );
    }
    Ok(())
}
