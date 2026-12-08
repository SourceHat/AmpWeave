use super::{SlidingBatch, SlidingCache};
use crate::native::{
    Gpu,
    hy4::{AttentionWeights, AttentionWorkspace},
};
use ampweave_core::{
    deepseek::{WindowPlan, WindowSequence, WindowShape},
    hy4::{Attention, Text},
    model::WeightArchive,
};
use anyhow::{Result, ensure};
use cudarc::driver::CudaSlice;
use half::bf16;
use serde_json::{Value, json};
use std::{env, fs::File, path::Path, time::Instant};

struct Wave {
    plan: WindowPlan,
    positions: Vec<[u32; 3]>,
    input: CudaSlice<u16>,
}

impl Wave {
    fn new(
        g: &Gpu,
        shape: WindowShape,
        width: usize,
        ranges: [(usize, usize, usize); 2],
    ) -> Result<Self> {
        let plan = WindowPlan::new(
            shape,
            &ranges.map(|(slot, start, rows)| WindowSequence { slot, start, rows }),
        )?;
        let mut seed = ranges[0].1 as u32 + 1937;
        let input = (0..plan.positions().len() * width)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                bf16::from_f32(((seed >> 16) as f32 - 32768.) / 32768.).to_bits()
            })
            .collect::<Vec<_>>();
        let positions = plan.positions().iter().map(|&p| [p; 3]).collect();
        Ok(Self {
            plan,
            positions,
            input: g.upload(&input)?,
        })
    }

    fn evaluate(
        &self,
        g: &Gpu,
        weights: &[AttentionWeights],
        layers: &mut [(SlidingCache, AttentionWorkspace)],
        reuse: bool,
        capture: bool,
        accept: Option<[usize; 2]>,
    ) -> Result<(f64, Vec<Vec<u16>>)> {
        g.synchronize()?;
        let now = Instant::now();
        let shared = reuse
            .then(|| SlidingBatch::new(&self.plan, &self.positions))
            .transpose()?;
        let uploaded = shared.as_ref().map(|b| b.upload(g)).transpose()?;
        let mut observed = Vec::new();
        let mut pending = Vec::new();
        for ((cache, work), weight) in layers.iter_mut().zip(weights) {
            let local;
            let staged;
            let selection = match &uploaded {
                Some(batch) => batch,
                None => {
                    local = SlidingBatch::new(&self.plan, &self.positions)?;
                    staged = local.upload(g)?;
                    &staged
                }
            };
            let projected = weight.project(g, work, &self.input, self.positions.len())?;
            let (state, output) = cache.stage(selection, projected)?;
            pending.push(state);
            if capture {
                observed.push(g.download_prefix(output, self.input.len())?);
            }
        }
        drop(uploaded);
        if let Some(counts) = accept {
            for state in pending {
                state.commit(g, &counts)?;
            }
        }
        g.synchronize()?;
        Ok((now.elapsed().as_secs_f64() * 1000., observed))
    }
}

#[test]
#[ignore = "requires a managed CUDA job with the original HY4 layer weights"]
fn reused_window_matches_independent_layers_and_commits() -> Result<()> {
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some() && uuid.starts_with("GPU-") && !uuid.contains(',')
    );
    let assets = env::var_os("AMPWEAVE_HY4_FIXED").expect("missing HY4 fixed assets");
    let root = Path::new(&assets);
    let config: Value = serde_json::from_reader(File::open(root.join("config.json"))?)?;
    let text: Text = serde_json::from_value(config["text_config"].clone())?;
    let archive = WeightArchive::open(root)?;
    let mut g = Gpu::open_ampweave(&uuid)?;
    g.full_precision_reduction(true)?;
    g.set_small_matmul_width(16)?;
    g.set_stable_bf16_matmul(true);
    let shape = WindowShape::new(text.sliding_window, 3, 1024, text.max_position_embeddings)?;
    let weights = text
        .layer_types
        .iter()
        .enumerate()
        .filter(|(_, kind)| **kind == Attention::SlidingAttention)
        .take(2)
        .map(|(layer, _)| AttentionWeights::load(&g, &archive, &text, layer))
        .collect::<Result<Vec<_>>>()?;
    ensure!(weights.len() == 2 && shape.width() == 512);
    let independent = || {
        weights
            .iter()
            .map(|w| -> Result<_> {
                let mut work = w.workspace(&g, 1024, shape.width())?;
                work.set_stable_reads(true);
                Ok((SlidingCache::new(&g, shape)?, work))
            })
            .collect::<Result<Vec<_>>>()
    };
    let mut control = independent()?;
    let mut candidate = independent()?;
    let wave = |seqs| Wave::new(&g, shape, text.hidden_size, seqs);
    let compare = |control: &mut [_],
                   candidate: &mut [_],
                   wave: Wave,
                   keep,
                   cursors: [usize; 3]|
     -> Result<_> {
        let (_, a) = wave.evaluate(&g, &weights, control, false, true, keep)?;
        let (_, b) = wave.evaluate(&g, &weights, candidate, true, true, keep)?;
        ensure!(
            a == b && a.len() == 2,
            "shared windows changed attention output"
        );
        let mut bytes = 0;
        for ((old, _), (new, _)) in control.iter().zip(candidate) {
            for (lane, pos) in cursors.into_iter().enumerate() {
                ensure!(old.position(lane) == Some(pos) && new.position(lane) == Some(pos));
            }
            let a = g.download(old.kv().encoded())?;
            let b = g.download(new.kv().encoded())?;
            ensure!(a == b, "shared windows changed Q8 cache bytes");
            bytes += a.len();
        }
        Ok((a.iter().map(Vec::len).sum::<usize>(), bytes))
    };
    let mut counts = vec![
        compare(
            &mut control,
            &mut candidate,
            wave([(0, 0, 512), (2, 0, 507)])?,
            Some([512, 507]),
            [512, 0, 507],
        )?,
        compare(
            &mut control,
            &mut candidate,
            wave([(2, 507, 41), (0, 512, 17)])?,
            None,
            [512, 0, 507],
        )?,
        compare(
            &mut control,
            &mut candidate,
            wave([(2, 507, 2), (0, 512, 3)])?,
            Some([1, 0]),
            [512, 0, 508],
        )?,
    ];
    for (cache, _) in control.iter_mut().chain(&mut candidate) {
        cache.fork(&g, 0, 1)?;
    }
    counts.push(compare(
        &mut control,
        &mut candidate,
        wave([(1, 512, 19), (2, 508, 21)])?,
        Some([1, 5]),
        [512, 513, 513],
    )?);
    let mut cases = Vec::new();
    for lengths in [[41, 173], [317, 707]] {
        let batch = wave([(1, 513, lengths[0]), (2, 513, lengths[1])])?;
        batch.evaluate(&g, &weights, &mut control, false, false, None)?;
        batch.evaluate(&g, &weights, &mut candidate, true, false, None)?;
        let mut samples = Vec::new();
        for _ in 0..6 {
            let a = batch
                .evaluate(&g, &weights, &mut control, false, false, None)?
                .0;
            let b = batch
                .evaluate(&g, &weights, &mut candidate, true, false, None)?
                .0;
            let c = batch
                .evaluate(&g, &weights, &mut control, false, false, None)?
                .0;
            samples.push([a, b, c]);
        }
        let bytes = lengths.into_iter().sum::<usize>() * (4 * shape.width() + 16);
        cases.push(
            json!({"rows": lengths, "selection_upload_bytes": [bytes * 2, bytes],
                          "control_reuse_control_ms": samples}),
        );
    }
    let report = env::var_os("AMPWEAVE_HY4_WINDOW_REPORT").expect("missing numeric report path");
    serde_json::to_writer_pretty(
        File::create_new(report)?,
        &json!({"passed": true, "layers": weights.len(), "matched_words_and_cache_bytes": counts, "cases": cases}),
    )?;
    Ok(())
}
