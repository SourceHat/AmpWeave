//! Compare the first three original trunk layers across chunk boundaries.
use ampweave_core::{
    deepseek::{
        AttentionLayout, EngramHash, EngramTable, ExpertLayout, Fp8IndexPages, Fp8MlaPages,
        IndexPlan, IndexSequence, ResidualLayout, Rotary, WindowPlan, WindowSequence, WindowShape,
    },
    model::{Dtype, WeightArchive},
};
use ampweave_cuda::native::{
    Gpu,
    deepseek::{
        Candidates, CompressionCursor, CompressionScratch, Engram, EngramBatch, EngramScratch,
        IndexBatch, IndexCache, IndexOps, IndexProjectionScratch, LatentPages, Layer,
        LayerWorkspace, PackedCompressor, PackedIndexLayer, ResidualBatch, ResidualNorm,
        WindowCache,
    },
};
use anyhow::{Context, Result, ensure};
use half::{bf16, f16};
use serde_json::{Value, json};
use std::{env, io, ops::Range, path::Path};

const PAGE: usize = 32;

struct Trunk {
    layout: ResidualLayout,
    layers: Vec<Layer>,
    final_norm: ResidualNorm,
    engram: Engram,
    hash: EngramHash,
    table: EngramTable,
    compressor: PackedCompressor,
    index: PackedIndexLayer,
    index_ops: IndexOps,
}

struct State {
    windows: Vec<WindowCache>,
    cursor: CompressionCursor,
    latent: LatentPages,
    keys: IndexCache,
}

struct Scratch {
    layer: LayerWorkspace,
    engram: EngramScratch,
    compressor: CompressionScratch,
    index: IndexProjectionScratch,
}

#[derive(Default)]
struct Trace {
    input: Vec<u16>,
    attention: Vec<u16>,
    residual: Vec<u16>,
    routes: Vec<i32>,
}

impl Trunk {
    fn state(&self, g: &Gpu, rotary: &Rotary, shape: WindowShape, pages: usize) -> Result<State> {
        let windows = self
            .layers
            .iter()
            .map(|l| l.attention().window(g, shape, PAGE, rotary))
            .collect::<Result<_>>()?;
        Ok(State {
            windows,
            cursor: self.compressor.cursor(g, 0)?,
            latent: LatentPages::new(g, Fp8MlaPages::new(pages, PAGE)?, rotary, true)?,
            keys: self.index.cache(g, Fp8IndexPages::new(pages, PAGE)?)?,
        })
    }

    fn scratch(&self, g: &Gpu, rows: usize) -> Result<Scratch> {
        Ok(Scratch {
            layer: LayerWorkspace::new(g, &self.layers, rows)?,
            engram: self.engram.scratch(g, rows)?,
            compressor: self.compressor.scratch(g, rows)?,
            index: self.index.scratch(g, rows)?,
        })
    }

    #[expect(clippy::too_many_arguments)]
    fn forward(
        &self,
        g: &Gpu,
        cfg: &AttentionLayout,
        plan: &WindowPlan,
        s: &mut State,
        w: &mut Scratch,
        words: &[u16],
        tokens: &[Option<u32>],
        chunk: Range<usize>,
        pages: &[u32],
        trace: &mut [Trace],
    ) -> Result<Vec<u16>> {
        let rows = chunk.len();
        let wide = self.layout.stream_width();
        let input = g.upload(&words[chunk.start * wide..chunk.end * wide])?;
        let mut batch = ResidualBatch::new(self.layout, rows, input, None)?;
        for ((layer, window), trace) in self.layers.iter().zip(&mut s.windows).zip(trace) {
            if layer.layout().layer == self.table.geometry.layer {
                self.engram.apply(
                    g,
                    &mut w.engram,
                    EngramBatch {
                        table: &self.table,
                        hash: &self.hash,
                        preceding: &tokens[..chunk.start],
                        tokens: &tokens[chunk.clone()],
                        active: None,
                    },
                    batch.stream_values_mut(),
                )?;
            }
            layer.forward(
                g,
                &mut w.layer,
                &mut batch,
                None,
                |attn, scratch, hidden| {
                    let width = rows * self.layout.hidden();
                    trace.input.extend(&g.download(hidden)?[..width]);
                    let projected = attn.project_input(g, scratch, plan, hidden)?;
                    let update = if let Some(shared) = layer.layout().shared {
                        ensure!(
                            layer.layout().writes_kv() && layer.layout().selects_rows(),
                            "probe expects the first compressed cache owner"
                        );
                        let part = self.compressor.append_rows(
                            g,
                            &mut w.compressor,
                            &mut s.cursor,
                            hidden,
                            rows,
                        )?;
                        let physical = part
                            .span
                            .rows
                            .clone()
                            .map(|i| pages[i / PAGE] as usize * PAGE + i % PAGE)
                            .collect::<Vec<_>>();
                        part.publish(
                            g,
                            &physical,
                            &mut s.latent,
                            &self.index,
                            &mut w.index,
                            &self.index_ops,
                            &mut s.keys,
                        )?;
                        let positions = chunk.clone().collect::<Vec<_>>();
                        let queries = [IndexSequence {
                            pages,
                            positions: &positions,
                        }];
                        let layout = IndexPlan::new(
                            s.keys.layout(),
                            shared.compression,
                            plan.shape().context(),
                            &queries,
                        )?;
                        let layout = IndexBatch::upload(g, &layout)?;
                        let queries = self.index.prepare(
                            g,
                            &mut w.index,
                            &self.index_ops,
                            &layout,
                            projected.normalized_query(),
                            hidden,
                        )?;
                        let chosen = self.index_ops.select(
                            g,
                            &s.keys,
                            &queries,
                            cfg.index_top,
                            Candidates::None,
                            false,
                        )?;
                        attn.finish(
                            g,
                            scratch,
                            &projected,
                            window,
                            Some((&s.latent, &chosen)),
                            &[rows],
                        )
                    } else {
                        attn.finish(g, scratch, &projected, window, None, &[rows])
                    }?;
                    trace.attention.extend(g.download(&update)?);
                    Ok(update)
                },
            )?;
            trace.routes.extend(w.layer.inspect_routes(g)?);
            trace.residual.extend(g.download(batch.parts().0)?);
        }
        let mut out = g.zeros(rows * self.layout.hidden())?;
        self.final_norm.forward(g, &batch, &mut out)?;
        g.download(&out)
    }
}

fn stats(cold: &[u16], split: &[u16], width: usize) -> Result<Value> {
    ensure!(
        cold.len() == split.len() && cold.len().is_multiple_of(width),
        "DeepSeek trunk output length mismatch"
    );
    let mut max_rms: f64 = 0.;
    let mut worst = 0;
    let mut last = 0.;
    let mut exact = 0;
    let mut first = None;
    for (i, (a, b)) in cold
        .chunks_exact(width)
        .zip(split.chunks_exact(width))
        .enumerate()
    {
        let mut err = 0.;
        let mut magnitude = 0.;
        for (&x, &y) in a.iter().zip(b) {
            let x = bf16::from_bits(x).to_f32() as f64;
            let y = bf16::from_bits(y).to_f32() as f64;
            ensure!(
                x.is_finite() && y.is_finite(),
                "nonfinite DeepSeek trunk output"
            );
            err += (x - y).powi(2);
            magnitude += x * x;
        }
        last = (err / magnitude.max(1e-30)).sqrt();
        if last > max_rms {
            max_rms = last;
            worst = i;
        }
        if a == b {
            exact += 1;
        } else if first.is_none() {
            first = Some(i);
        }
    }
    Ok(
        json!({"max_row_relative_rms": max_rms, "last_row_relative_rms": last,
        "worst_row": worst, "first_changed_row": first, "exact_rows": exact}),
    )
}

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    ensure!(args.len() == 2, "expected MODEL ENGRAM");
    let (model, engram) = (Path::new(&args[0]), Path::new(&args[1]));
    let layout = ResidualLayout::open(model)?;
    let cfg = AttentionLayout::open(model)?;
    let expert = ExpertLayout::open(model)?;
    let rotary = Rotary::open(model)?;
    let h = layout.hidden();
    let a = WeightArchive::open(model)?;
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        device.starts_with("GPU-") && !device.contains(','),
        "expected one managed GPU"
    );
    let mut g = Gpu::open_ampweave(&device)?;
    g.full_precision_reduction(true)?;
    let model = Trunk {
        layout,
        layers: (0..3)
            .map(|i| Layer::load(&g, &a, &cfg, expert, layout, &rotary, i))
            .collect::<Result<_>>()?,
        final_norm: ResidualNorm::load(&g, &a, layout)?,
        engram: Engram::load(&g, model, &a, 1)?,
        hash: EngramHash::open(model)?,
        table: EngramTable::open(model, engram)?
            .into_iter()
            .find(|e| e.geometry.layer == 1)
            .context("missing first Engram table")?,
        compressor: PackedCompressor::load(&g, &a, &cfg, 2)?,
        index: PackedIndexLayer::load(&g, &a, &cfg, 2)?,
        index_ops: IndexOps::new(&g, &rotary)?,
    };
    let count = cfg.window + 11;
    let shape = WindowShape::new(cfg.window, 1, count, rotary.context())?;
    let embedding = a.tensor("embed.weight")?;
    ensure!(
        embedding.shape.len() == 2
            && embedding.shape[1] == h
            && embedding.shape[0] > 20000
            && matches!(embedding.dtype, Dtype::Bf16 | Dtype::F16),
        "unsupported DeepSeek embedding layout"
    );
    let tokens = (0..count)
        .map(|i| Some((200 + i * 157 % 19800) as u32))
        .collect::<Vec<_>>();
    let mut words = Vec::with_capacity(count * layout.stream_width());
    for &item in &tokens {
        let token = item.context("expected a text token")? as usize;
        let bytes = a.read_slice("embed.weight", (token * 2 * h) as u64, 2 * h)?;
        let mut row = bytes
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect::<Vec<_>>();
        if embedding.dtype == Dtype::F16 {
            for v in &mut row {
                *v = bf16::from_f32(f16::from_bits(*v).to_f32()).to_bits();
            }
        }
        for _ in 0..layout.streams() {
            words.extend_from_slice(&row);
        }
    }
    let pages = (0..count.div_ceil(PAGE) as u32).rev().collect::<Vec<_>>();
    let run = |g: &Gpu, sizes: &[usize]| -> Result<(Vec<u16>, [Trace; 3])> {
        let mut s = model.state(g, &rotary, shape, pages.len())?;
        let mut w = model.scratch(g, count)?;
        let mut start = 0;
        let mut output = Vec::new();
        let mut trace = std::array::from_fn(|_| Trace::default());
        for &rows in sizes {
            let request = [WindowSequence {
                slot: 0,
                start,
                rows,
            }];
            let plan = WindowPlan::new(shape, &request)?;
            output.extend(model.forward(
                g,
                &cfg,
                &plan,
                &mut s,
                &mut w,
                &words,
                &tokens,
                start..start + rows,
                &pages,
                &mut trace,
            )?);
            start += rows;
        }
        ensure!(
            s.cursor.position() == count && s.windows.iter().all(|w| w.position(0) == Some(count)),
            "DeepSeek trunk cache did not reach the expected position"
        );
        Ok((output, trace))
    };
    let mut arms = Vec::new();
    for stable in [false, true] {
        g.set_stable_fp16_matmul(stable);
        let (cold, a) = run(&g, &[count])?;
        let (split, b) = run(&g, &[cfg.window + 3, 7, 1])?;
        ensure!(
            cold.len() == count * h,
            "invalid DeepSeek trunk output span"
        );
        let out = stats(&cold, &split, h)?;
        let mut layers = Vec::new();
        for (i, (a, b)) in a.into_iter().zip(b).enumerate() {
            let mut routes_changed = 0;
            let mut subset_changed = 0;
            let mut first = None;
            for (row, (x, y)) in a
                .routes
                .chunks_exact(expert.top)
                .zip(b.routes.chunks_exact(expert.top))
                .enumerate()
            {
                if x != y {
                    routes_changed += 1;
                    if x.iter().any(|id| !y.contains(id)) {
                        subset_changed += 1;
                        first.get_or_insert(row);
                    }
                }
            }
            layers.push(json!({"layer":i, "input":stats(&a.input, &b.input, h)?,
                "attention":stats(&a.attention, &b.attention, h)?,
                "residual":stats(&a.residual, &b.residual, layout.stream_width())?,
                "changed_routes":routes_changed, "changed_route_sets":subset_changed,
                "first_changed_route_set":first}));
        }
        let passed = out["max_row_relative_rms"]
            .as_f64()
            .is_some_and(|v| v <= 0.02);
        arms.push(json!({"fixed_order_fp16":stable,"passed":passed,"output":out,"layers":layers}));
    }
    let passed = arms.iter().any(|arm| arm["passed"] == true);
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({
            "passed": passed, "layers": 3, "rows": count, "checked_values": count * h,
            "arms": arms, "engram_and_compressed_kv_enabled": true
        }),
    )?;
    ensure!(passed, "DeepSeek trunk chunk drift exceeds the bound");
    Ok(())
}
