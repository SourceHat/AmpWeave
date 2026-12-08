use super::super::{Prepared, Score, Segment};
use super::Observation;
use crate::native::{
    Gpu,
    hy4::{
        DecoderAttention, DecoderInput, DecoderLayer, DecoderWorkspace, Embedding, EngramInput,
        PreparedIndex, Q8Cache, SlidingBatch, StagedLayer, draft::VERIFY_ROWS, serving::Serving,
    },
};
use ampweave_core::{
    ampweave::PAGE,
    deepseek::WindowShape,
    hy4::{
        Attention, Checkpoint,
        index::{IndexedBatch, IndexedSequence},
    },
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::CudaSlice;
use half::bf16;
use serde_json::{Value, json};
use std::{num::NonZeroUsize, time::Instant};

const CONTEXT: usize = 524_288;
const ROWS: usize = 259;
const PROBE: usize = 1;

#[derive(Default)]
struct Capture {
    stages: Vec<Observation>,
    selected: Vec<Vec<i32>>,
    padded_keys: usize,
    cache: Vec<u8>,
}

struct Fixture<'a> {
    gpu: &'a Gpu,
    pack: &'a Checkpoint,
    embedding: Embedding,
    block: DecoderLayer,
    work: DecoderWorkspace,
    window: WindowShape,
}

impl Fixture<'_> {
    fn capture(
        &mut self,
        prompts: [&[u32]; 2],
        order: &[usize],
        tile: Option<NonZeroUsize>,
        serial_keys: bool,
    ) -> Result<Capture> {
        let g = self.gpu;
        let t = &self.pack.text;
        let target = order
            .iter()
            .position(|&slot| slot == PROBE)
            .context("missing probe lane")?;
        let offset = order[..target]
            .iter()
            .map(|&slot| prompts[slot].len())
            .sum::<usize>();
        let end = offset + prompts[PROBE].len();
        let ids = order
            .iter()
            .flat_map(|&slot| prompts[slot].iter().copied())
            .collect::<Vec<_>>();
        let mut streams = self.embedding.forward(g, &ids)?;
        let positions =
            prompts.map(|tokens| (0..tokens.len()).map(|i| [i as u32; 3]).collect::<Vec<_>>());
        let pages = [[0], [1]];
        let seqs = order
            .iter()
            .map(|&slot| IndexedSequence {
                start: 0,
                positions: &positions[slot],
                pages: &pages[slot],
            })
            .collect::<Vec<_>>();
        let plan = IndexedBatch::new(
            2 * PAGE,
            t.max_position_embeddings,
            t.compressed_indexer_compress_ratio,
            t.compressed_indexer_group_topk,
            &seqs,
        )?;
        let device = PreparedIndex::new(&plan)?.upload(g)?;
        let looks = order
            .iter()
            .map(|&slot| EngramInput {
                start: 0,
                preceding: &[],
                tokens: prompts[slot],
            })
            .collect::<Vec<_>>();
        self.work
            .set_attention_read_geometry(tile, serial_keys, false);
        let mut cache = self.block.cache(g, 2 * PAGE, self.window)?;
        let mut stages = Vec::new();
        let state = self.block.stage_observed(
            g,
            &mut self.work,
            &mut cache,
            &mut streams,
            DecoderInput {
                attention: DecoderAttention::Indexed {
                    plan: &device,
                    state_slots: order,
                },
                tokens: Some(&looks),
            },
            |site, values, width| {
                stages.push(Observation {
                    layer: 0,
                    site,
                    width,
                    words: g.download_view(&values.slice(offset * width..end * width))?,
                });
                Ok(())
            },
        )?;
        let StagedLayer::Indexed(state) = state else {
            anyhow::bail!("layer zero is not indexed")
        };
        let selection = state.selection();
        let padded_keys = selection.width();
        let selected = g
            .download_view(
                &selection
                    .physical_slots()
                    .slice(offset * padded_keys..end * padded_keys),
            )?
            .chunks_exact(padded_keys)
            .map(|row| row.iter().copied().filter(|&slot| slot >= 0).collect())
            .collect();
        state.commit(
            &order
                .iter()
                .map(|&slot| prompts[slot].len())
                .collect::<Vec<_>>(),
        )?;
        let cache = cache
            .indexed_kv()
            .context("layer zero has no indexed KV")?
            .encoded();
        let first = PAGE * Q8Cache::ROW_BYTES;
        let cache = g.download_view(
            &cache.slice(first..first + prompts[PROBE].len() * Q8Cache::ROW_BYTES),
        )?;
        Ok(Capture {
            stages,
            selected,
            padded_keys,
            cache,
        })
    }
}

fn compare(a: &Capture, b: &Capture) -> Result<Value> {
    ensure!(
        a.stages.len() == b.stages.len() && a.cache.len() == b.cache.len(),
        "capture shape mismatch"
    );
    let mut stages = Vec::new();
    for (x, y) in a.stages.iter().zip(&b.stages) {
        ensure!(
            x.site == y.site && x.width == y.width && x.words.len() == y.words.len(),
            "operator capture stage mismatch"
        );
        let rows = x
            .words
            .chunks_exact(x.width)
            .zip(y.words.chunks_exact(y.width));
        let changed_rows = rows.filter(|(x, y)| x != y).count();
        let mut changed_words = 0;
        let (err, norm) = x
            .words
            .iter()
            .zip(&y.words)
            .fold((0., 0.), |(err, norm), (&x, &y)| {
                changed_words += usize::from(x != y);
                let (x, y) = (
                    f64::from(bf16::from_bits(x).to_f32()),
                    f64::from(bf16::from_bits(y).to_f32()),
                );
                (err + (x - y).powi(2), norm + x.powi(2))
            });
        ensure!(
            err.is_finite() && norm.is_finite(),
            "nonfinite HY4 capture at {}",
            x.site
        );
        stages.push(
            json!({"site": x.site, "changed_rows":changed_rows, "changed_words":changed_words,
                           "relative_rms": (err / norm.max(1e-30)).sqrt()}),
        );
    }
    Ok(json!({
        "stages": stages, "same_selected_slots": a.selected == b.selected,
        "padded_keys": [a.padded_keys,b.padded_keys],
        "changed_cache_bytes": a.cache.iter().zip(&b.cache).filter(|(a,b)| a != b).count(),
    }))
}

/// Compare the first layer on the original prompt pair without loading the trunk.
pub fn layer_zero(g: &mut Gpu, pack: &Checkpoint, prompts: [&[u32]; 2]) -> Result<Value> {
    let t = &pack.text;
    ensure!(
        t.layer_types.first() == Some(&Attention::DeepseekSparseAttention)
            && prompts.iter().all(|p| (1..=PAGE).contains(&p.len()))
            && prompts.iter().map(|p| p.len()).sum::<usize>() <= ROWS,
        "invalid HY4 layer zero probe"
    );
    g.full_precision_reduction(true)?;
    g.set_small_matmul_width(VERIFY_ROWS)?;
    let block = DecoderLayer::load(g, pack, 0)?;
    let mut fixture = Fixture {
        gpu: g,
        pack,
        embedding: Embedding::load(g, pack)?,
        work: DecoderLayer::shared_workspace(
            g,
            std::slice::from_ref(&block),
            ROWS,
            t.compressed_indexer_compress_ratio * t.compressed_indexer_group_topk,
            t.sliding_window,
        )?,
        window: WindowShape::new(t.sliding_window, 2, ROWS, CONTEXT)?,
        block,
    };
    let solo = fixture.capture(prompts, &[PROBE], None, false)?;
    let repeat = fixture.capture(prompts, &[PROBE], None, false)?;
    let mut modes = Vec::new();
    for (read_shape, tile, serial) in [
        ("grouped", None, false),
        ("single_query", Some(NonZeroUsize::MIN), false),
        ("serial_keys", Some(NonZeroUsize::MIN), true),
    ] {
        let reference = fixture.capture(prompts, &[PROBE], tile, serial)?;
        let together = fixture.capture(prompts, &[0, PROBE], tile, serial)?;
        let reversed = fixture.capture(prompts, &[PROBE, 0], tile, serial)?;
        modes.push(json!({
            "read_shape":read_shape, "reference_vs_grouped_solo":compare(&solo, &reference)?,
            "packed":compare(&reference, &together)?, "packed_reverse":compare(&reference, &reversed)?,
        }));
    }
    Ok(
        json!({"prompt_lengths":prompts.map(<[u32]>::len),"control":compare(&solo,&repeat)?,"modes":modes}),
    )
}

struct Arm<'a> {
    segments: Vec<Segment<'a>>,
    batch: Prepared,
    streams: CudaSlice<u16>,
    stable_reads: bool,
    preserve_lanes: bool,
}

impl<'a> Arm<'a> {
    fn new(
        g: &Gpu,
        pack: &Checkpoint,
        embed: &Embedding,
        window: WindowShape,
        prompts: [&'a [u32]; 2],
        order: &[usize],
        stable_reads: bool,
    ) -> Result<Self> {
        const PAGES: [[u32; 1]; 2] = [[0], [1]];
        let t = &pack.text;
        let segments = order
            .iter()
            .map(|&slot| Segment {
                slot,
                start: 0,
                preceding: &[],
                tokens: prompts[slot],
                pages: &PAGES[slot],
                positions: None,
                score: Score::Last,
            })
            .collect::<Vec<_>>();
        let batch = Prepared::new(
            window,
            t.vocab_size,
            t.max_position_embeddings,
            t.engram_max_ngram_size - 1,
            &segments,
        )?;
        let streams = embed.forward(g, &batch.tokens)?;
        Ok(Self {
            segments,
            batch,
            streams,
            stable_reads,
            preserve_lanes: false,
        })
    }

    fn layer(
        &mut self,
        g: &Gpu,
        pack: &Checkpoint,
        layer: usize,
        block: &DecoderLayer,
        work: &mut DecoderWorkspace,
    ) -> Result<[Capture; 2]> {
        let t = &pack.text;
        let window = &self.batch.window;
        let rows = self.batch.tokens.len();
        let mut spans = [0..0, 0..0];
        let mut start = 0;
        for s in &self.segments {
            spans[s.slot] = start..start + s.tokens.len();
            start += s.tokens.len();
        }
        let positions = self.batch.positions.concat();
        let slots = self.segments.iter().map(|s| s.slot).collect::<Vec<_>>();
        let looks = self
            .segments
            .iter()
            .map(|s| EngramInput {
                start: s.start,
                preceding: s.preceding,
                tokens: s.tokens,
            })
            .collect::<Vec<_>>();
        let indexed = t.layer_types[layer] == Attention::DeepseekSparseAttention;
        let mut cache = block.cache(g, 2 * PAGE, window.shape())?;
        let seqs = self
            .segments
            .iter()
            .zip(&self.batch.positions)
            .map(|(s, positions)| IndexedSequence {
                start: s.start,
                positions,
                pages: s.pages,
            })
            .collect::<Vec<_>>();
        let index = indexed
            .then(|| {
                IndexedBatch::new(
                    2 * PAGE,
                    t.max_position_embeddings,
                    t.compressed_indexer_compress_ratio,
                    t.compressed_indexer_group_topk,
                    &seqs,
                )
            })
            .transpose()?;
        let index_device = index
            .as_ref()
            .map(|plan| PreparedIndex::new(plan)?.upload(g))
            .transpose()?;
        let sliding;
        let uploaded;
        let attention = match &index_device {
            Some(plan) => DecoderAttention::Indexed {
                plan,
                state_slots: &slots,
            },
            None => {
                sliding = SlidingBatch::new(window, &positions)?;
                uploaded = sliding.upload(g)?;
                DecoderAttention::Sliding(&uploaded)
            }
        };
        let mut captures: [Capture; 2] = std::array::from_fn(|_| Capture::default());
        work.set_attention_read_geometry(None, false, self.stable_reads);
        work.set_preserve_lane_math(self.preserve_lanes);
        let pending = block.stage_observed(
            g,
            work,
            &mut cache,
            &mut self.streams,
            DecoderInput {
                attention,
                tokens: Some(&looks),
            },
            |site, values, width| {
                let words = g.download_prefix(values, rows * width)?;
                for &slot in &slots {
                    let span = &spans[slot];
                    captures[slot].stages.push(Observation {
                        layer,
                        site,
                        width,
                        words: words[span.start * width..span.end * width].to_vec(),
                    });
                }
                Ok(())
            },
        )?;
        if let StagedLayer::Indexed(s) = &pending {
            let selection = s.selection();
            let width = selection.width();
            let selected = g.download_prefix(selection.physical_slots(), rows * width)?;
            for &slot in &slots {
                let span = &spans[slot];
                let c = &mut captures[slot];
                c.padded_keys = width;
                c.selected = selected[span.start * width..span.end * width]
                    .chunks_exact(width)
                    .map(|row| row.iter().copied().filter(|&slot| slot >= 0).collect())
                    .collect();
            }
        }
        let counts = self
            .segments
            .iter()
            .map(|s| s.tokens.len())
            .collect::<Vec<_>>();
        pending.commit(g, &counts)?;
        let stride = if indexed {
            PAGE
        } else {
            window.shape().width()
        };
        for (&slot, count) in slots.iter().zip(counts) {
            ensure!(
                cache.position(slot) == Some(count),
                "HY4 prefix probe did not commit every row"
            );
            let first = slot * stride * Q8Cache::ROW_BYTES;
            captures[slot].cache = g.download_view(
                &cache
                    .kv()
                    .encoded()
                    .slice(first..first + count * Q8Cache::ROW_BYTES),
            )?;
        }
        Ok(captures)
    }
}

fn compact(a: &Capture, b: &Capture) -> Result<Value> {
    let diff = compare(a, b)?;
    let changes = diff["stages"]
        .as_array()
        .context("missing HY4 stage comparison")?;
    let changed = changes
        .iter()
        .filter(|v| v["changed_words"].as_u64().unwrap_or(0) != 0)
        .collect::<Vec<_>>();
    Ok(json!({
        "observed_stages": changes.len(),
        "first_change": changed.first(),
        "changed_stages": changed.len(),
        "residual_changed": changed.iter().any(|v| v["site"] == "residual"),
        "same_selected_slots": diff["same_selected_slots"],
        "padded_keys": diff["padded_keys"],
        "changed_cache_bytes": diff["changed_cache_bytes"],
    }))
}

/// Separate projection and score/value read differences on the same original input.
pub fn prefill_math_matrix(
    g: &mut Gpu,
    pack: &Checkpoint,
    prompts: [&[u32]; 2],
    layer: usize,
    isolate_modes: bool,
) -> Result<Value> {
    let t = &pack.text;
    let window = WindowShape::new(t.sliding_window, 2, ROWS, t.max_position_embeddings)?;
    g.full_precision_reduction(true)?;
    g.set_small_matmul_width(VERIFY_ROWS)?;
    let embed = Embedding::load(g, pack)?;
    let block = DecoderLayer::load(g, pack, layer)?;
    let mut work = DecoderLayer::shared_workspace(
        g,
        std::slice::from_ref(&block),
        ROWS,
        t.compressed_indexer_compress_ratio * t.compressed_indexer_group_topk,
        t.sliding_window,
    )?;
    let mut ordinary = None;
    let mut modes = Vec::new();
    for (projections, reads, preserve) in [
        (false, false, false),
        (false, true, false),
        (true, false, false),
        (true, true, false),
        (false, false, true),
    ] {
        if !isolate_modes && (projections || reads) {
            continue;
        }
        g.set_stable_bf16_matmul(projections);
        let mut capture = |order: &[usize]| -> Result<[Capture; 2]> {
            let mut arm = Arm::new(g, pack, &embed, window, prompts, order, reads)?;
            arm.preserve_lanes = preserve;
            arm.layer(g, pack, layer, &block, &mut work)
        };
        let [a, _] = capture(&[0_usize][..])?;
        let [_, b] = capture(&[1_usize][..])?;
        let solo = [a, b];
        let ordinary_solo = ordinary.as_ref().unwrap_or(&solo);
        let mut packed = Vec::new();
        for order in [[0, 1], [1, 0]] {
            let rows = capture(&order)?;
            for lane in 0..2 {
                packed.push(json!({
                    "lane":lane,"order":order,
                    "versus_own_solo":compact(&solo[lane],&rows[lane])?,
                    "versus_ordinary_solo":compact(&ordinary_solo[lane],&rows[lane])?,
                }));
            }
        }
        modes.push(json!({"projections":projections,"reads":reads,"preserve_lanes":preserve,"packed":packed,
            "solo_versus_ordinary":[compare(&ordinary_solo[0],&solo[0])?,compare(&ordinary_solo[1],&solo[1])?]}));
        if ordinary.is_none() {
            ordinary = Some(solo);
        }
    }
    Ok(json!({"layer":layer,"prompt_lengths":prompts.map(<[u32]>::len),"modes":modes}))
}

/// Compare real prefix activations in the configured projection modes. Each
/// decoder layer stays on the device for all layouts, then is released.
pub fn prefill_prefix(
    g: &mut Gpu,
    pack: &Checkpoint,
    prompts: [&[u32]; 2],
    layers: usize,
    preserve_lanes: bool,
) -> Result<Value> {
    let t = &pack.text;
    ensure!(
        (1..=t.layer_types.len()).contains(&layers)
            && prompts
                .iter()
                .all(|p| (1..=PAGE.min(t.sliding_window)).contains(&p.len()))
            && prompts.iter().map(|p| p.len()).sum::<usize>() <= ROWS,
        "invalid HY4 prefill prefix probe"
    );
    g.full_precision_reduction(true)?;
    g.set_small_matmul_width(VERIFY_ROWS)?;
    g.set_stable_bf16_matmul(!preserve_lanes);
    let window = WindowShape::new(
        t.sliding_window,
        Serving::state_slots_with_parallel_prefill(4),
        ROWS,
        t.max_position_embeddings,
    )?;
    let begin = Instant::now();
    let setup = Instant::now();
    let embed = Embedding::load(g, pack)?;
    let arm = |order: &[usize], candidate: bool| -> Result<_> {
        let mut arm = Arm::new(
            g,
            pack,
            &embed,
            window,
            prompts,
            order,
            candidate && !preserve_lanes,
        )?;
        arm.preserve_lanes = candidate && preserve_lanes;
        Ok(arm)
    };
    let mut control = [arm(&[1], false)?, arm(&[0, 1], false)?];
    let mut candidate = [
        arm(&[0], true)?,
        arm(&[1], true)?,
        arm(&[0, 1], true)?,
        arm(&[1, 0], true)?,
    ];
    g.synchronize()?;
    drop(embed);
    let setup_seconds = setup.elapsed().as_secs_f64();
    let mut reports = Vec::with_capacity(layers);
    for layer in 0..layers {
        let load = Instant::now();
        let block = DecoderLayer::load(g, pack, layer)?;
        let mut work = DecoderLayer::shared_workspace(
            g,
            std::slice::from_ref(&block),
            ROWS,
            t.compressed_indexer_compress_ratio * t.compressed_indexer_group_topk,
            t.sliding_window,
        )?;
        g.synchronize()?;
        let load_seconds = load.elapsed().as_secs_f64();
        let started = Instant::now();
        let [solo, packed] = &mut control;
        let a = solo.layer(g, pack, layer, &block, &mut work)?;
        let b = packed.layer(g, pack, layer, &block, &mut work)?;
        let incumbent = compact(&a[1], &b[1])?;
        let [one, two, together, reversed] = &mut candidate;
        let a = one.layer(g, pack, layer, &block, &mut work)?;
        let b = two.layer(g, pack, layer, &block, &mut work)?;
        let c = together.layer(g, pack, layer, &block, &mut work)?;
        let d = reversed.layer(g, pack, layer, &block, &mut work)?;
        let pairs = [
            (0, [0, 1], &a[0], &c[0]),
            (1, [0, 1], &b[1], &c[1]),
            (0, [1, 0], &a[0], &d[0]),
            (1, [1, 0], &b[1], &d[1]),
        ];
        let stable = pairs
            .into_iter()
            .map(|(lane, order, a, b)| -> Result<_> {
                Ok(json!({"lane":lane, "order":order, "comparison":compact(a, b)?}))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut report = json!({"layer":layer, "kind":t.layer_types[layer], "load_seconds":load_seconds,
            "compare_seconds":started.elapsed().as_secs_f64(), "ordinary_reads":incumbent});
        report[if preserve_lanes {
            "preserved_lanes"
        } else {
            "stable_reads"
        }] = json!(stable);
        reports.push(report);
    }
    Ok(
        json!({"prompt_lengths":prompts.map(<[u32]>::len), "setup_seconds":setup_seconds,
        "elapsed_seconds":begin.elapsed().as_secs_f64(), "preserve_lane_math":preserve_lanes, "layers":reports}),
    )
}
