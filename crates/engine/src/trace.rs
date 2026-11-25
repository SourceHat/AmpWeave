use anyhow::{Context, Result, ensure};
use meshify_core::scheduler::{Pending, Scheduler, ScoreRow};
use meshify_cuda::runner::Eager;
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
    sync::Arc,
    time::Instant,
};

#[derive(Deserialize)]
struct Case {
    id: String,
    input_ids: Vec<u32>,
    steps: u32,
    #[serde(default)]
    forced_ids: Vec<u32>,
}

#[derive(Serialize)]
struct Step {
    id: u32,
    best_logit: Option<f32>,
    runner_up: Option<u32>,
    margin: Option<f32>,
    elapsed_ms: f64,
}

pub fn run(
    model: &mut Eager,
    scheduler: &mut Scheduler,
    cases: &Path,
    out: &Path,
    eos: &[u32],
    fixed: bool,
) -> Result<()> {
    let inputs = BufReader::new(File::open(cases)?);
    let mut output = BufWriter::new(File::create_new(out)?);
    for (index, raw) in inputs.lines().enumerate() {
        let case: Case = serde_json::from_str(&raw?)?;
        ensure!(
            case.steps > 0
                && case.steps <= 256
                && (case.forced_ids.is_empty() || case.forced_ids.len() == case.steps as usize),
            "invalid token trace case"
        );
        let id = u64::try_from(index)? + 1;
        let started = Instant::now();
        let input_count = case.input_ids.len();
        let input_sha256 = meshify_core::hash_ids(&case.input_ids);
        scheduler
            .submit(Pending {
                id,
                prompt: Arc::from(case.input_ids),
                max_output: case.steps,
                scope: meshify_core::sha_bytes(&id.to_le_bytes()),
                received: started,
            })
            .map_err(|e| anyhow::anyhow!("trace admission failed: {e:?}"))?;
        let mut steps = Vec::new();
        let mut first_eos = None;
        let mut prefill_ms = 0.;
        loop {
            let turn = scheduler.next_turn(Instant::now())?;
            let batch = turn.batch.context("trace has no runnable batch")?;
            let prefill = batch.items[0].prefill;
            let begin = Instant::now();
            let rows = model.score(&batch, true)?;
            let elapsed_ms = begin.elapsed().as_secs_f64() * 1000.;
            if prefill {
                prefill_ms += elapsed_ms;
            }
            scheduler.completed(batch)?;
            let Some((row_id, row)) = rows.into_iter().next() else {
                continue;
            };
            ensure!(row_id == id, "unexpected trace row");
            let (winner, best, runner_up, margin) = match row {
                ScoreRow::Logits(logits) => {
                    let (id, v, second, next) = super::trace_top(&logits)?;
                    (id, Some(v), Some(second), Some(v - next))
                }
                ScoreRow::Greedy(id) => (id, None, None, None),
            };
            let selected = case.forced_ids.get(steps.len()).copied().unwrap_or(winner);
            steps.push(Step {
                id: winner,
                best_logit: best,
                runner_up,
                margin,
                elapsed_ms,
            });
            if eos.contains(&selected) && first_eos.is_none() {
                first_eos = Some(steps.len());
            }
            if steps.len() == case.steps as usize || (!fixed && first_eos.is_some()) {
                break;
            }
            scheduler.next_token(id, selected)?;
        }
        scheduler.finish(id);
        serde_json::to_writer(
            &mut output,
            &serde_json::json!({
            "id":case.id, "input_tokens":input_count, "input_sha256": input_sha256,
            "forced_ids_sha256": meshify_core::hash_ids(&case.forced_ids), "steps":steps, "prefill_ms":prefill_ms,
                "first_eos":first_eos, "elapsed_ms":started.elapsed().as_secs_f64() * 1000.,
            }),
        )?;
        writeln!(&mut output)?;
        output.flush()?;
    }
    Ok(())
}
