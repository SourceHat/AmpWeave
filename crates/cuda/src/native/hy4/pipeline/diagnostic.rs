//! Locate shape-dependent decoder drift without publishing scores or token IDs.
use super::{DecodeReads, Head, Pipeline, Score, Segment};
use crate::native::Gpu;
use ampweave_core::ampweave::PAGE;
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use half::bf16;
use serde_json::{Value, json};

mod arrival;
mod prefill_operator;
pub use arrival::{packed_draft_panel, packed_four_panel, prefill_arrivals, prefill_latency_panel};
pub use prefill_operator::{layer_zero, prefill_math_matrix, prefill_prefix};

struct Observation {
    layer: usize,
    site: &'static str,
    width: usize,
    words: Vec<u16>,
}

type Trace = Vec<Observation>;

fn record(
    trace: &mut Trace,
    enabled: bool,
) -> impl FnMut(usize, &'static str, &Gpu, &CudaSlice<u16>, usize, usize) -> Result<()> + '_ {
    move |layer, site, gpu, values, width, rows| {
        if enabled {
            trace.push(Observation {
                layer,
                site,
                width,
                words: gpu.download_prefix(values, width * rows)?,
            });
        }
        Ok(())
    }
}

fn pick(logits: &[f32]) -> Result<u32> {
    ensure!(
        logits.iter().all(|x| x.is_finite()),
        "nonfinite diagnostic logits"
    );
    Ok(logits
        .iter()
        .enumerate()
        .reduce(|a, b| if a.1 >= b.1 { a } else { b })
        .context("empty diagnostic logits")?
        .0
        .try_into()?)
}

fn seed(model: &mut Pipeline, prompt: &[u32]) -> Result<u32> {
    model.reset(0)?;
    let scores = model.forward(&[Segment {
        slot: 0,
        start: 0,
        preceding: &[],
        tokens: prompt,
        pages: &[0],
        positions: None,
        score: Score::Last,
    }])?;
    pick(scores.first().context("missing first diagnostic score")?)
}

fn decode<'a>(history: &'a [u32], tokens: &'a [u32], lookback: usize, score: Score) -> Segment<'a> {
    Segment {
        slot: 0,
        start: history.len(),
        preceding: &history[history.len().saturating_sub(lookback)..],
        tokens,
        pages: &[0],
        positions: None,
        score,
    }
}

fn packed(
    model: &mut Pipeline,
    prompt: &[u32],
    rows: &[u32],
    observe: bool,
) -> Result<(Vec<u32>, Trace)> {
    ensure!(
        seed(model, prompt)? == rows[0],
        "packed prefill changed its first token"
    );
    let mut trace = Vec::new();
    let scores = model.verify_output(
        &[decode(prompt, rows, model.lookback(), Score::All)],
        32,
        true,
        |head, gpu, hidden| {
            head.greedy(gpu, hidden)?
                .into_iter()
                .collect::<Option<Vec<_>>>()
                .context("nonfinite HY4 diagnostic logits")
        },
        |_| Ok(vec![rows.len()]),
        record(&mut trace, observe),
    )?;
    Ok((scores, trace))
}

fn serial(
    model: &mut Pipeline,
    prompt: &[u32],
    rows: &[u32],
    observe: bool,
) -> Result<(Vec<u32>, Vec<Trace>)> {
    ensure!(
        seed(model, prompt)? == rows[0],
        "serial prefill changed its first token"
    );
    let mut history = prompt.to_vec();
    let mut picks = Vec::new();
    let mut traces = Vec::new();
    for token in rows {
        let mut trace = Vec::new();
        let scores = model.verify_output(
            &[decode(
                &history,
                std::slice::from_ref(token),
                model.lookback(),
                Score::Last,
            )],
            128,
            true,
            Head::score,
            |_| Ok(vec![1]),
            record(&mut trace, observe),
        )?;
        picks.push(pick(
            scores.first().context("missing diagnostic serial score")?,
        )?);
        traces.push(trace);
        history.push(*token);
    }
    Ok((picks, traces))
}

fn differences(block: &Trace, row: usize, single: &Trace) -> Result<(Option<Value>, usize)> {
    ensure!(
        block.len() == single.len() && !block.is_empty(),
        "incomplete diagnostic trace"
    );
    let mut first = None;
    let mut changed_residuals = 0;
    for (a, b) in block.iter().zip(single) {
        ensure!(
            (a.layer, a.site, a.width) == (b.layer, b.site, b.width),
            "different trace geometry"
        );
        let span = a
            .words
            .get(row * a.width..(row + 1) * a.width)
            .context("missing packed row")?;
        ensure!(b.words.len() == a.width, "wrong single-row trace width");
        if span == b.words {
            continue;
        }
        changed_residuals += usize::from(a.site == "residual");
        if first.is_none() {
            let count = span.iter().zip(&b.words).filter(|(x, y)| x != y).count();
            let (err, norm) = span
                .iter()
                .zip(&b.words)
                .fold((0., 0.), |(err, norm), (&x, &y)| {
                    let x = f64::from(bf16::from_bits(x).to_f32());
                    let y = f64::from(bf16::from_bits(y).to_f32());
                    (err + (x - y).powi(2), norm + y.powi(2))
                });
            first = Some(json!({
                "layer": a.layer, "site": a.site, "different_words": count,
                "relative_rms": (err / norm.max(1e-30)).sqrt(),
            }));
        }
    }
    Ok((first, changed_residuals))
}

fn compare(model: &mut Pipeline, prompt: &[u32], rows: &[u32]) -> Result<Value> {
    let (plain_packed, _) = packed(model, prompt, rows, false)?;
    let (plain_serial, _) = serial(model, prompt, rows, false)?;
    let (traced_packed, layers) = packed(model, prompt, rows, true)?;
    let (traced_serial, serial_layers) = serial(model, prompt, rows, true)?;
    ensure!(
        traced_packed.len() == rows.len() && traced_serial.len() == rows.len(),
        "missing trace rows"
    );
    let differences = serial_layers
        .iter()
        .enumerate()
        .map(|(i, sites)| {
            let (first, changed) = differences(&layers, i, sites)?;
            Ok(
                json!({"row":i, "first_change":first, "different_layer_residuals":changed,
            "picked_token_differs": traced_packed[i] != traced_serial[i]}),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(json!({
        "observer_preserves_picks": traced_packed == plain_packed && traced_serial == plain_serial,
        "control_different_picks": plain_packed.iter().zip(&plain_serial).enumerate()
            .filter_map(|(i, (a, b))| (a != b).then_some(i)).collect::<Vec<_>>(),
        "rows": differences,
    }))
}

/// Compare the first real DFly2 verification block on a private short prefix.
pub fn first_verification(model: &mut Pipeline, prompt: &[u32]) -> Result<Value> {
    let width = model.draft_depth() + 1;
    ensure!(
        width > 1 && !prompt.is_empty() && prompt.len() + width <= PAGE,
        "diagnostic prompt and first draft must fit one page"
    );
    let original = model.decode_reads;
    model.decode_reads = DecodeReads::Grouped;
    let token = seed(model, prompt)?;
    let eos = model.eos();
    let mut proposals = model.propose(&[(0, prompt.len(), token)], width)?;
    ensure!(
        proposals.len() == 1 && proposals[0].len() + 1 == width,
        "wrong first draft width"
    );
    let mut rows = vec![token];
    rows.extend(
        proposals
            .pop()
            .unwrap()
            .into_iter()
            .take_while(|&t| t != eos),
    );
    let grouped = compare(model, prompt, &rows)?;
    model.enable_single_query_decode();
    let single = compare(model, prompt, &rows)?;
    model.enable_serial_attention_decode();
    let serial = compare(model, prompt, &rows)?;
    model.decode_reads = original;
    model.reset(0)?;
    Ok(
        json!({"prefix_tokens":prompt.len(), "verification_rows":rows.len(),
        "grouped":grouped, "single_query":single, "serial_geometry":serial}),
    )
}
