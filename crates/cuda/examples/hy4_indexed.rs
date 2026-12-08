//! Check real HY4 indexed attention across page crossings and draft rejection.
use ampweave_core::{
    ampweave::PAGE,
    hy4::{
        Attention, Text,
        index::{IndexedBatch, IndexedSequence},
    },
    model::WeightArchive,
};
use ampweave_cuda::native::{
    Gpu,
    hy4::{AttentionBatch, AttentionWeights, CompressedIndexer, Q8Cache},
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::{Value, json};
use std::{env, fs, io, path::Path};

const PAGES: usize = 20;
const WAVES: [([usize; 2], [usize; 2]); 3] = [
    ([3070, 255], [3070, 255]),
    ([6, 6], [1, 0]),
    ([6, 6], [6, 6]),
];

fn hidden(rows: usize, width: usize, seed: usize) -> Vec<u16> {
    (0..rows * width)
        .map(|i| {
            let n = (73 * i + 37 * (i / 11) + seed * 113 + (i / width) * 17) % 521;
            bf16::from_f32((n as f32 - 260.) / 256.).to_bits()
        })
        .collect()
}

fn main() -> Result<()> {
    let arg = env::args_os().nth(1).context("expected HY4 fixed assets")?;
    let root = Path::new(&arg);
    let cfg: Value = serde_json::from_reader(fs::File::open(root.join("config.json"))?)?;
    let t: Text = serde_json::from_value(cfg["text_config"].clone())?;
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one admitted GPU UUID"
    );
    let g = Gpu::open_ampweave(&uuid)?;
    g.full_precision_reduction(true)?;
    let a = WeightArchive::open(root)?;
    let layer = t
        .layer_types
        .iter()
        .position(|&x| x == Attention::DeepseekSparseAttention)
        .context("missing indexed HY4 layer")?;
    let h = t.hidden_size;
    let group = t.compressed_indexer_compress_ratio;
    let budget = t.compressed_indexer_group_topk;
    let capacity = PAGES * PAGE;
    let rows: usize = WAVES[0].0.iter().sum();
    let attention = AttentionWeights::load(&g, &a, &t, layer)?;
    let mut attention_work = attention.workspace(&g, rows, group * budget)?;
    let mut q8 = Q8Cache::new(&g, capacity)?;
    let index = CompressedIndexer::load(&g, &a, &t, layer)?;
    let mut index_work = index.workspace(&g, rows)?;
    let mut packed = index.cache(&g, capacity, 2)?;
    let pages = [0..13, 13..PAGES].map(|ids| {
        ids.map(|i| ((i * 7 + 3) % PAGES) as u32)
            .collect::<Vec<_>>()
    });
    let mut next = [0; 2];
    let mut cases = Vec::new();
    for (wave, (append, accepted)) in WAVES.into_iter().enumerate() {
        let row_count: usize = append.iter().sum();
        let pos = std::array::from_fn::<_, 2, _>(|lane| {
            (next[lane]..next[lane] + append[lane])
                .map(|p| [([32768, 524288][lane] + p) as u32; 3])
                .collect::<Vec<_>>()
        });
        let sequences = std::array::from_fn::<_, 2, _>(|lane| IndexedSequence {
            start: next[lane],
            positions: &pos[lane],
            pages: &pages[lane],
        });
        let plan = IndexedBatch::new(
            capacity,
            t.max_position_embeddings,
            group,
            budget,
            &sequences,
        )?;
        let input = g.upload(&hidden(row_count, h, wave + 1))?;
        let project = attention.project(&g, &mut attention_work, &input, row_count)?;
        let trial = index.stage(
            &g,
            &mut index_work,
            &mut packed,
            &plan,
            &[0, 1],
            &input,
            project.query_residual(),
        )?;
        let width = trial.selection().width();
        let mut checks = json!({});
        if wave == 0 {
            // Prime the Q8 rows without timing thousands of irrelevant seed queries.
            let meta = AttentionBatch::new(
                capacity,
                &pos.concat(),
                &plan.token_slots().collect::<Vec<_>>(),
                &vec![&[][..]; row_count],
            )?;
            project.attend(&mut q8, &meta)?;
        } else {
            let observed = project.attend_indexed(&mut q8, trial.selection())?;
            let observed = g.download(observed)?[..row_count * h].to_vec();
            let picks = g.download(trial.selection().physical_slots())?;
            let checked = picks
                .chunks_exact(width)
                .map(|row| {
                    row.iter()
                        .filter(|&&s| s >= 0)
                        .map(|&s| s as usize)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let host_plan = AttentionBatch::new(
                capacity,
                &pos.concat(),
                &plan.token_slots().collect::<Vec<_>>(),
                &checked.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            )?;
            let ordinary = attention
                .project(&g, &mut attention_work, &input, row_count)?
                .attend(&mut q8, &host_plan)?;
            let ordinary = g.download(ordinary)?;
            checks = json!({
                "finite": observed.iter().all(|&v| bf16::from_bits(v).is_finite()),
                "host_plan_equal": observed == ordinary[..row_count * h],
                "physical_slots": picks,
            });
        }
        trial.commit(&accepted)?;
        let bytes = (wave != 0)
            .then(|| g.download(packed.encoded()))
            .transpose()?;
        cases.push(json!({
            "start": next, "append": append, "accepted": accepted, "positions": pos,
            "keys": width, "checks": checks, "packed_index": bytes,
        }));
        for lane in 0..2 {
            next[lane] += accepted[lane];
        }
    }
    // Scratch receipts and activations stay in the comparator's process pipe.
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({
            "layer": layer, "pages": pages, "capacity": capacity, "cases": cases,
        }),
    )?;
    Ok(())
}
