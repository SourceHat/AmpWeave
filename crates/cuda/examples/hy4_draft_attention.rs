//! Compare the original B6 block on private keys and shared target pages.
use ampweave_core::{
    hy4::{Draft, Text},
    model::WeightArchive,
};
use ampweave_cuda::native::{
    Gpu,
    hy4::{
        AttentionBatch, AttentionWeights, DraftRecall, DraftSpan, Q8Cache,
        draft::{BlockAttention, BlockMlp, Corrector},
    },
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::{Value, json};
use std::{env, fs::File, io, path::Path};

fn inputs(rows: usize, width: usize, seed: usize) -> Vec<u16> {
    (0..rows * width)
        .map(|i| {
            let n = (73 * i + 37 * (i / 11) + seed * 113) % 521;
            bf16::from_f32((n as f32 - 260.) / 256.).to_bits()
        })
        .collect()
}

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    ensure!(args.len() == 2, "expected fixed and draft assets");
    let root = Path::new(&args[0]);
    let cfg: Value = serde_json::from_reader(File::open(root.join("config.json"))?)?;
    let text: Text = serde_json::from_value(cfg["text_config"].clone())?;
    let draft = Draft::open(Path::new(&args[1]), &text)?;
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        ampweave_cuda::gpu_job_id().is_ok() && uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one managed GPU"
    );
    let g = Gpu::open_ampweave(&uuid)?;
    g.full_precision_reduction(true)?;
    let archive = WeightArchive::open(root)?;
    let layer = *draft
        .config
        .target_kv_layers
        .first()
        .context("missing target owner")?;
    let target = AttentionWeights::load(&g, &archive, &text, layer)?;
    let block = BlockAttention::load(&g, &draft, 0)?;
    let mlp = BlockMlp::load(&g, &draft, 0)?;
    let corrector = Corrector::load(&g, &draft)?;
    let capacity = 4096;
    let past = [2048, 9];
    let begins = [472_832, 257];
    let width = [6, 4];
    let sizes = text.hidden_size;
    let past_count = past.iter().sum::<usize>();
    let slots = (0..past_count)
        .map(|i| (311 * i + 253) % capacity)
        .collect::<Vec<_>>();
    let pos = |request: usize, token: usize| [begins[request] + token as u32; 3];
    let past_pos = past
        .iter()
        .enumerate()
        .flat_map(|(r, &n)| (0..n).map(move |i| pos(r, i)))
        .collect::<Vec<_>>();
    let mut cache = Q8Cache::new(&g, capacity)?;
    let mut target_work = target.workspace(&g, past_count, 1)?;
    let target_input = g.upload(&inputs(past_count, sizes, 1))?;
    let plan = AttentionBatch::new(capacity, &past_pos, &slots, &vec![&[][..]; past_count])?;
    target
        .project(&g, &mut target_work, &target_input, past_count)?
        .attend(&mut cache, &plan)?;
    drop(target_work);
    let before = g.download(cache.encoded())?;

    let picked = [
        (0..past[0]).rev().map(Some).collect::<Vec<_>>(),
        (past[0]..past_count)
            .rev()
            .enumerate()
            .map(|(i, at)| (i % 4 != 2).then_some(at))
            .collect::<Vec<_>>(),
    ];
    let recall = picked
        .iter()
        .map(|r| {
            DraftRecall::upload(
                &g,
                &cache,
                &r.iter().map(|p| p.map(|i| slots[i])).collect::<Vec<_>>(),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let positions = width
        .iter()
        .enumerate()
        .map(|(r, &n)| {
            (past[r]..past[r] + n)
                .map(|i| pos(r, i))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let spans = recall
        .iter()
        .zip(&positions)
        .map(|(recalled, positions)| DraftSpan {
            recalled,
            positions,
        })
        .collect::<Vec<_>>();
    let rows = width.iter().sum::<usize>();
    let mut work = block.workspace(&g, spans.len())?;
    let mut moe = mlp.workspace(&g, spans.len())?;
    let input = inputs(rows, sizes, 2);
    let mut run = |input: &[u16]| -> Result<(Vec<u16>, Vec<u16>)> {
        let mut hidden = g.upload(input)?;
        block.forward(&g, &mut work, &mut hidden, &cache, &spans)?;
        let attention = g.download(&hidden)?;
        mlp.forward(&g, &mut moe, &mut hidden, rows)?;
        Ok((attention, g.download(&hidden)?))
    };
    let first = run(&input)?;
    let repeat_exact = run(&input)? == first;
    let mut changed = input;
    let cut = (width[0] - 1) * sizes;
    changed[cut..].copy_from_slice(&inputs(rows - width[0] + 1, sizes, 3));
    let perturbed = run(&changed)?;
    let isolated = perturbed.0[..cut] == first.0[..cut] && perturbed.1[..cut] == first.1[..cut];
    let mut correction = corrector.workspace(&g, spans.len())?;
    let mut score = || -> Result<Vec<Vec<u16>>> {
        let lanes = spans.len();
        corrector.begin(&mut correction, lanes)?;
        let mut result = Vec::new();
        for step in 0..4 {
            let context = spans
                .iter()
                .map(|span| (span.recalled, span.positions[step]))
                .collect::<Vec<_>>();
            let mut h = g.upload(&inputs(lanes, sizes, 9 + step))?;
            let previous = g.upload(&inputs(lanes, sizes, 17 + step))?;
            corrector.step(&g, &mut correction, &mut h, &previous, &cache, &context)?;
            result.push(g.download(&h)?);
        }
        Ok(result)
    };
    let correction = score()?;
    let cache_exact = g.download(cache.encoded())? == before;
    let packed = slots
        .iter()
        .flat_map(|&slot| &before[slot * Q8Cache::ROW_BYTES..(slot + 1) * Q8Cache::ROW_BYTES])
        .copied()
        .collect::<Vec<_>>();
    // The numerical comparator consumes synthetic output only through its pipe.
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({
            "positions": positions, "picked": picked, "packed": packed,
            "attention": first.0, "output": first.1,
            "repeat_exact": repeat_exact, "causal_and_batch_isolation": isolated,
            "correction_repeat_exact": correction == score()?,
            "correction": correction,
            "target_cache_exact": cache_exact,
        }),
    )?;
    Ok(())
}
