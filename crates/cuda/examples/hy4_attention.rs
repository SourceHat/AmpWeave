//! Exercise both real HY4 attention shapes on shuffled 256-token pages.
use ampweave_core::{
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
use std::{env, fs, io, path::Path};

const PAGE: usize = 256;
const PAGES: [[usize; 3]; 2] = [[4, 1, 3], [0, 5, 2]];
const PREFIX: [usize; 2] = [511, 255];
const APPEND: [usize; 2] = [5, 3];

fn slot(lane: usize, token: usize) -> usize {
    PAGES[lane][token / PAGE] * PAGE + token % PAGE
}

fn coords(lane: usize, token: usize) -> [u32; 3] {
    let p = [8192, 524288][lane] + token as u32;
    [p, p + (token % 11) as u32, p + (token % 17) as u32]
}

fn hidden(rows: usize, width: usize, seed: usize) -> Vec<u16> {
    (0..rows * width)
        .map(|i| {
            let n = (73 * i + 37 * (i / 11) + seed * 113) % 521;
            bf16::from_f32((n as f32 - 260.) / 256.).to_bits()
        })
        .collect()
}

fn run(g: &Gpu, archive: &WeightArchive, t: &Text, kind: Attention) -> Result<Value> {
    let layer = t
        .layer_types
        .iter()
        .position(|&x| x == kind)
        .context("missing HY4 attention kind")?;
    let capacity = PAGES.len() * PAGES[0].len() * PAGE;
    let mut cache = Q8Cache::new(g, capacity)?;
    let weights = AttentionWeights::load(g, archive, t, layer)?;
    let past = (0..2)
        .flat_map(|lane| (0..PREFIX[lane]).map(move |token| (lane, token)))
        .collect::<Vec<_>>();
    let new = (0..2)
        .flat_map(|lane| (PREFIX[lane]..PREFIX[lane] + APPEND[lane]).map(move |t| (lane, t)))
        .collect::<Vec<_>>();
    let batch_layout = |batch: &[(usize, usize)]| {
        let ids = batch.iter().map(|&(l, t)| slot(l, t)).collect::<Vec<_>>();
        let pos = batch.iter().map(|&(l, t)| coords(l, t)).collect::<Vec<_>>();
        (ids, pos)
    };
    let (past_ids, past_pos) = batch_layout(&past);
    let (new_ids, new_pos) = batch_layout(&new);
    let mut work = weights.workspace(g, past.len(), t.sliding_window)?;
    let input = g.upload(&hidden(past.len(), t.hidden_size, 1))?;
    let seed = AttentionBatch::new(capacity, &past_pos, &past_ids, &vec![&[][..]; past.len()])?;
    let empty = weights
        .project(g, &mut work, &input, past.len())?
        .attend(&mut cache, &seed)?;
    let empty_zero = g.download(empty)?.iter().all(|&v| v & 0x7fff == 0);

    let selected = new
        .iter()
        .map(|&(lane, token)| {
            let end = token + 1;
            match kind {
                Attention::SlidingAttention => (end.saturating_sub(t.sliding_window)..end)
                    .map(|i| slot(lane, i))
                    .collect::<Vec<_>>(),
                Attention::DeepseekSparseAttention => (0..end)
                    .rev()
                    .filter(|&p| p == token || (p / 4 + lane) % 3 != 1)
                    .map(|p| slot(lane, p))
                    .collect::<Vec<_>>(),
            }
        })
        .collect::<Vec<_>>();
    let picks = selected.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let batch = AttentionBatch::new(capacity, &new_pos, &new_ids, &picks)?;
    let input = g.upload(&hidden(new.len(), t.hidden_size, 2))?;
    let mut forward = |cache: &mut Q8Cache| -> Result<Vec<u16>> {
        let out = weights
            .project(g, &mut work, &input, new.len())?
            .attend(cache, &batch)?;
        Ok(g.download(out)?[..new.len() * t.hidden_size].to_vec())
    };
    let output = forward(&mut cache)?;
    let first = g.download(cache.encoded())?;
    let output_repeat = output == forward(&mut cache)?;
    let cache_repeat = first == g.download(cache.encoded())?;
    let row = |&i: &usize| &first[i * Q8Cache::ROW_BYTES..(i + 1) * Q8Cache::ROW_BYTES];
    // Synthetic activations and cache bytes travel over a private pipe to the comparator.
    let payload = past_ids
        .iter()
        .chain(&new_ids)
        .flat_map(row)
        .copied()
        .collect::<Vec<_>>();
    let tail = capacity - 1;
    let source = new_ids[0];
    cache.copy_rows(g, &[(source, tail)])?;
    let forked = g.download(cache.encoded())?;
    let copy_exact =
        forked[tail * Q8Cache::ROW_BYTES..(tail + 1) * Q8Cache::ROW_BYTES] == row(&source)[..];
    Ok(json!({
        "layer": layer,
        "kind": kind,
        "slots": capacity,
        "past_ids": past_ids,
        "past_pos": past_pos,
        "new_ids": new_ids,
        "new_pos": new_pos,
        "selected": selected,
        "repeat_exact": output_repeat,
        "cache_repeat_exact": cache_repeat,
        "copy_exact": copy_exact,
        "sink_only_zero": empty_zero,
        "encoded_in_write_order": payload,
        "output": output,
    }))
}

fn main() -> Result<()> {
    let arg = env::args_os().nth(1).context("expected HY4 fixed assets")?;
    let root = Path::new(&arg);
    let cfg: Value = serde_json::from_reader(fs::File::open(root.join("config.json"))?)?;
    let text: Text = serde_json::from_value(cfg["text_config"].clone())?;
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one admitted GPU UUID"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    gpu.full_precision_reduction(true)?;
    let archive = WeightArchive::open(root)?;
    let cases = [
        Attention::DeepseekSparseAttention,
        Attention::SlidingAttention,
    ]
    .into_iter()
    .map(|kind| run(&gpu, &archive, &text, kind))
    .collect::<Result<Vec<_>>>()?;
    serde_json::to_writer(io::stdout().lock(), &cases)?;
    Ok(())
}
