//! Exercise an original three-block HY4 trunk and branch a shared prefix.
use ampweave_core::{
    ampweave::PAGE,
    deepseek::{WindowPlan, WindowSequence, WindowShape},
    hy4::{
        Attention, Checkpoint,
        index::{IndexedBatch, IndexedSequence},
    },
};
use ampweave_cuda::native::{
    Gpu,
    hy4::{
        DecoderAttention, DecoderCache, DecoderInput, DecoderLayer, DecoderWorkspace, Embedding,
        EngramInput, Head, SlidingBatch,
    },
};
use anyhow::{Result, ensure};
use serde_json::json;
use std::{env, io, path::Path, time::Instant};

const DEPTH: usize = 3;
const CAPACITY: usize = PAGE * 8;
const CHUNK: usize = 64;
const OFFSETS: [u32; 2] = [8192, 524288];
const PAGES: [[u32; 2]; 4] = [[7, 1], [2, 6], [7, 0], [2, 4]];

struct Block {
    layer: DecoderLayer,
    work: DecoderWorkspace,
    cache: DecoderCache,
}

#[derive(PartialEq, Eq)]
struct Observed {
    layers: Vec<Vec<u16>>,
    hidden: Vec<u16>,
    logits: Vec<u16>,
}

struct Wave<'a> {
    start: usize,
    slots: [usize; 2],
    ids: &'a [Vec<u32>; 2],
    tail: &'a [Vec<u32>; 2],
    keep: [usize; 2],
    observe: bool,
}

struct Fixture<'a> {
    g: &'a Gpu,
    checkpoint: &'a Checkpoint,
    window: WindowShape,
    embed: Embedding,
    head: Head,
    blocks: Vec<Block>,
}

impl Fixture<'_> {
    fn run(&mut self, wave: Wave<'_>) -> Result<Option<Observed>> {
        let g = self.g;
        let t = &self.checkpoint.text;
        let per_lane = wave.ids[0].len();
        ensure!(
            wave.ids[1].len() == per_lane,
            "expected balanced probe rows"
        );
        let rows = per_lane * 2;
        let mut streams = self.embed.forward(g, &wave.ids.concat())?;
        let positions = std::array::from_fn::<_, 2, _>(|lane| {
            (wave.start..wave.start + per_lane)
                .map(|p| [OFFSETS[lane] + p as u32; 3])
                .collect::<Vec<_>>()
        });
        let looks = std::array::from_fn::<_, 2, _>(|lane| EngramInput {
            start: wave.start,
            preceding: &wave.tail[lane],
            tokens: &wave.ids[lane],
        });
        let seqs = std::array::from_fn::<_, 2, _>(|lane| IndexedSequence {
            start: wave.start,
            positions: &positions[lane],
            pages: &PAGES[wave.slots[lane]],
        });
        let index = IndexedBatch::new(
            CAPACITY,
            t.max_position_embeddings,
            t.compressed_indexer_compress_ratio,
            t.compressed_indexer_group_topk,
            &seqs,
        )?;
        let indexed = ampweave_cuda::native::hy4::PreparedIndex::new(&index)?.upload(g)?;
        let window = WindowPlan::new(
            self.window,
            &wave.slots.map(|slot| WindowSequence {
                slot,
                start: wave.start,
                rows: per_lane,
            }),
        )?;
        let rope = positions.concat();
        let sliding = SlidingBatch::new(&window, &rope)?;
        let uploaded = sliding.upload(g)?;
        let picks = [per_lane - 1, rows - 1];
        let stream_width = t.hc_mult * t.hidden_size;
        let mut trace = Vec::new();
        let mut pending = Vec::new();
        for (i, block) in self.blocks.iter_mut().enumerate() {
            let attention = match t.layer_types[i] {
                Attention::SlidingAttention => DecoderAttention::Sliding(&uploaded),
                Attention::DeepseekSparseAttention => DecoderAttention::Indexed {
                    plan: &indexed,
                    state_slots: &wave.slots,
                },
            };
            pending.push(block.layer.stage(
                g,
                &mut block.work,
                &mut block.cache,
                &mut streams,
                DecoderInput {
                    attention,
                    tokens: Some(&looks),
                },
            )?);
            if wave.observe {
                let residual = g.download(&streams)?;
                trace.push(
                    picks
                        .iter()
                        .flat_map(|&p| {
                            residual[p * stream_width..(p + 1) * stream_width]
                                .iter()
                                .copied()
                        })
                        .collect(),
                );
            }
        }
        let observed = if wave.observe {
            let hidden = self
                .head
                .collapse(g, &streams, rows, &picks.map(|i| i as i32))?;
            let logits = self.head.logits(g, &hidden)?;
            Some(Observed {
                layers: trace,
                hidden: g.download(&hidden)?,
                logits: g.download(&logits)?,
            })
        } else {
            None
        };
        for state in pending {
            state.commit(g, &wave.keep)?;
        }
        Ok(observed)
    }
}

fn tokens(start: usize, n: usize, seed: usize, vocab: usize) -> [Vec<u32>; 2] {
    std::array::from_fn(|lane| {
        (start..start + n)
            .map(|p| (1 + (481 * p + 167 * (p / 7) + lane * 4093 + seed) % (vocab - 1)) as u32)
            .collect()
    })
}

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    ensure!(args.len() == 3, "expected FIXED EXPERTS ENGRAM_MANIFEST");
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one admitted GPU"
    );
    let g = Gpu::open_ampweave(&uuid)?;
    g.full_precision_reduction(true)?;
    let start = Instant::now();
    let ckpt = Checkpoint::open(
        Path::new(&args[0]),
        Path::new(&args[1]),
        Path::new(&args[2]),
    )?;
    let t = &ckpt.text;
    let window = WindowShape::new(
        t.sliding_window,
        PAGES.len(),
        2 * CHUNK,
        t.max_position_embeddings,
    )?;
    let mut f = Fixture {
        g: &g,
        checkpoint: &ckpt,
        window,
        embed: Embedding::load(&g, &ckpt)?,
        head: Head::load(&g, &ckpt)?,
        blocks: (0..DEPTH)
            .map(|i| -> Result<_> {
                let layer = DecoderLayer::load(&g, &ckpt, i)?;
                let work = layer.workspace(&g, CHUNK * 2, t.sliding_window)?;
                let cache = layer.cache(&g, CAPACITY, window)?;
                Ok(Block { layer, work, cache })
            })
            .collect::<Result<_>>()?,
    };
    g.synchronize()?;
    let load_s = start.elapsed().as_secs_f64();
    let mut tail = [Vec::new(), Vec::new()];
    let mut cold = Vec::new();
    let mut seed = None;
    for start in (0..PAGE).step_by(CHUNK) {
        let ids = tokens(start, CHUNK, 37, t.vocab_size);
        seed = f.run(Wave {
            start,
            slots: [0, 1],
            ids: &ids,
            tail: &tail,
            keep: [CHUNK; 2],
            observe: start + CHUNK == PAGE,
        })?;
        tail = ids
            .clone()
            .map(|row| row[row.len() - (t.engram_max_ngram_size - 1)..].to_vec());
        cold.push(ids);
    }
    for block in &mut f.blocks {
        block.cache.fork_prefix(&g, 0, 2, PAGE)?;
        block.cache.fork_prefix(&g, 1, 3, PAGE)?;
    }
    let rejected = tokens(PAGE, 4, 912, t.vocab_size);
    f.run(Wave {
        start: PAGE,
        slots: [0, 1],
        ids: &rejected,
        tail: &tail,
        keep: [0, 0],
        observe: false,
    })?;
    let ids = tokens(PAGE, 4, 41, t.vocab_size);
    let original = f
        .run(Wave {
            start: PAGE,
            slots: [0, 1],
            ids: &ids,
            tail: &tail,
            keep: [4, 4],
            observe: true,
        })?
        .expect("sample requested");
    let restored = f
        .run(Wave {
            start: PAGE,
            slots: [2, 3],
            ids: &ids,
            tail: &tail,
            keep: [4, 4],
            observe: true,
        })?
        .expect("sample requested");
    let seed = seed.expect("sample requested");
    let sample = |v: &Observed| json!({"layers":v.layers, "hidden":v.hidden,"logits":v.logits});
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({
            "variant": ckpt.experts.variant, "depth": DEPTH, "load_s": load_s,
            "offsets": OFFSETS, "prefill": cold, "next": ids,
            "prefix_and_rejection_exact": original == restored,
            "seed": sample(&seed), "continuation": sample(&original),
        }),
    )?;
    Ok(())
}
