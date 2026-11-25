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

pub struct Cases {
    inputs: Vec<Case>,
    width: usize,
}

impl Cases {
    pub fn read(path: &Path, width: usize, fixed: bool) -> Result<Self> {
        ensure!(
            (1..=4).contains(&width) && (width == 1 || fixed),
            "invalid trace decode width (multiple requests require --fixed)"
        );
        let inputs = BufReader::new(File::open(path)?)
            .lines()
            .enumerate()
            .map(|(line, raw)| -> Result<Case> {
                serde_json::from_str(&raw?)
                    .with_context(|| format!("trace case at line {}", line + 1))
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(!inputs.is_empty(), "trace manifest has no requests");
        ensure!(
            inputs.len().is_multiple_of(width),
            "last trace group has fewer than {width} requests"
        );
        for (index, group) in inputs.chunks_exact(width).enumerate() {
            let limit = group[0].steps;
            ensure!(
                (1..=256).contains(&limit)
                    && group.iter().all(|case| {
                        case.steps == limit
                            && (case.forced_ids.is_empty()
                                || case.forced_ids.len() == limit as usize)
                    }),
                "trace group {} needs equal positive step counts and valid forced IDs",
                index + 1
            );
        }
        Ok(Self { inputs, width })
    }
}

#[derive(Serialize)]
struct Step {
    id: u32,
    best_logit: Option<f32>,
    runner_up: Option<u32>,
    margin: Option<f32>,
    elapsed_ms: f64,
    batch_rows: usize,
}

struct Lane {
    request_id: u64,
    case: Case,
    input_tokens: usize,
    input_sha256: String,
    steps: Vec<Step>,
    first_eos: Option<usize>,
    prefill_ms: f64,
    next: Option<u32>,
    done: bool,
}

impl Lane {
    fn submit(
        mut case: Case,
        request_id: u64,
        started: Instant,
        scheduler: &mut Scheduler,
    ) -> Result<Self> {
        let input = std::mem::take(&mut case.input_ids);
        let input_tokens = input.len();
        let input_sha256 = meshify_core::hash_ids(&input);
        scheduler
            .submit(Pending {
                id: request_id,
                prompt: Arc::from(input),
                max_output: case.steps,
                scope: meshify_core::sha_bytes(&request_id.to_le_bytes()),
                received: started,
            })
            .map_err(|e| anyhow::anyhow!("trace admission failed: {e:?}"))?;
        Ok(Self {
            request_id,
            case,
            input_tokens,
            input_sha256,
            steps: Vec::new(),
            first_eos: None,
            prefill_ms: 0.,
            next: None,
            done: false,
        })
    }

    fn record(
        &mut self,
        row: ScoreRow,
        elapsed_ms: f64,
        batch_rows: usize,
        eos: &[u32],
        fixed: bool,
    ) -> Result<()> {
        let (id, best_logit, runner_up, margin) = match row {
            ScoreRow::Logits(logits) => {
                let (id, best, second, next) = super::trace_top(&logits)?;
                (id, Some(best), Some(second), Some(best - next))
            }
            ScoreRow::Greedy(id) => (id, None, None, None),
        };
        let selected = self
            .case
            .forced_ids
            .get(self.steps.len())
            .copied()
            .unwrap_or(id);
        self.steps.push(Step {
            id,
            best_logit,
            runner_up,
            margin,
            elapsed_ms,
            batch_rows,
        });
        if eos.contains(&selected) && self.first_eos.is_none() {
            self.first_eos = Some(self.steps.len());
        }
        self.done =
            self.steps.len() == self.case.steps as usize || (!fixed && self.first_eos.is_some());
        self.next = (!self.done).then_some(selected);
        Ok(())
    }
}

pub fn run(
    model: &mut Eager,
    scheduler: &mut Scheduler,
    cases: Cases,
    out: &Path,
    eos: &[u32],
    fixed: bool,
) -> Result<()> {
    let width = cases.width;
    let mut inputs = cases.inputs.into_iter();
    let mut output = BufWriter::new(File::create_new(out)?);
    let mut next_request = 1u64;
    while inputs.len() > 0 {
        let started = Instant::now();
        let mut lanes = Vec::with_capacity(width);
        for case in inputs.by_ref().take(width) {
            lanes.push(Lane::submit(case, next_request, started, scheduler)?);
            next_request = next_request
                .checked_add(1)
                .context("trace request ID overflow")?;
        }
        let mut first_turn = true;
        while lanes.iter().any(|lane| !lane.done) {
            let turn = scheduler.next_turn(Instant::now())?;
            if first_turn {
                ensure!(
                    turn.admitted.len() == width,
                    "trace group exceeds the physical KV pool"
                );
                first_turn = false;
            }
            ensure!(turn.expired.is_empty(), "trace request expired");
            let batch = turn.batch.context("trace has no runnable batch")?;
            let items = &batch.items;
            let prefill = items
                .first()
                .filter(|item| item.prefill)
                .map(|item| item.id);
            let batch_rows = items.iter().map(|item| item.tokens.len()).sum();
            ensure!(
                if prefill.is_some() {
                    items.len() == 1
                } else {
                    batch_rows == width
                        && items.len() == width
                        && items.iter().all(|item| !item.prefill)
                },
                "trace batch did not maintain its requested decode width"
            );
            let begin = Instant::now();
            let rows = model.score(&batch, true)?;
            let elapsed_ms = begin.elapsed().as_secs_f64() * 1000.;
            ensure!(
                items
                    .iter()
                    .filter(|item| item.logits)
                    .map(|item| item.id)
                    .eq(rows.iter().map(|(id, _)| *id)),
                "unexpected trace rows"
            );
            if let Some(prefill) = prefill {
                lanes
                    .iter_mut()
                    .find(|lane| lane.request_id == prefill)
                    .context("unexpected trace prefill")?
                    .prefill_ms += elapsed_ms;
            }
            scheduler.completed(batch)?;
            for (id, row) in rows {
                let lane = lanes
                    .iter_mut()
                    .find(|lane| lane.request_id == id)
                    .context("unexpected trace lane")?;
                lane.record(row, elapsed_ms, batch_rows, eos, fixed)?;
                if lane.done {
                    scheduler.finish(id);
                }
            }
            // Hold the first decode token until every lane has prefetched its prompt.
            if lanes.iter().all(|lane| !lane.steps.is_empty()) {
                for lane in &mut lanes {
                    if let Some(token) = lane.next.take() {
                        scheduler.next_token(lane.request_id, token)?;
                    }
                }
            }
        }
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.;
        for lane in lanes {
            serde_json::to_writer(
                &mut output,
                &serde_json::json!({
                    "id": lane.case.id, "input_tokens": lane.input_tokens, "input_sha256": lane.input_sha256,
                    "forced_ids_sha256": meshify_core::hash_ids(&lane.case.forced_ids), "steps": lane.steps,
                    "prefill_ms": lane.prefill_ms, "first_eos": lane.first_eos, "elapsed_ms": elapsed_ms,
                    "decode_width": width,
                }),
            )?;
            writeln!(&mut output)?;
        }
        output.flush()?;
    }
    Ok(())
}
