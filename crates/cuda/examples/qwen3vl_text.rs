//! Check resident conditioning rows; the comparator consumes output through a pipe.
use ampweave_core::model::WeightArchive;
use ampweave_cuda::native::{
    Gpu,
    qwen3vl::{TextEncoder, VisualFeatures},
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, DeviceRepr};
use half::bf16;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::{collections::BTreeMap, env, io, path::Path, time::Instant};

#[derive(Deserialize)]
struct FeatureFixture<T> {
    tokens: Vec<i32>,
    positions: Vec<[i32; 3]>,
    visual_rows: Vec<i32>,
    features: Vec<Vec<T>>,
    trace_rows: Vec<usize>,
}

trait ProbeScalar: Copy + PartialEq + DeviceRepr + Serialize + DeserializeOwned {
    fn encode(
        g: &Gpu,
        encoder: &TextEncoder,
        fixture: &FeatureFixture<Self>,
        visual: Option<VisualFeatures<'_, Self>>,
        observe: impl FnMut(usize, &str, &CudaSlice<Self>, usize) -> Result<()>,
    ) -> Result<CudaSlice<Self>>;
}

impl ProbeScalar for u16 {
    fn encode(
        g: &Gpu,
        encoder: &TextEncoder,
        fixture: &FeatureFixture<Self>,
        visual: Option<VisualFeatures<'_, Self>>,
        observe: impl FnMut(usize, &str, &CudaSlice<Self>, usize) -> Result<()>,
    ) -> Result<CudaSlice<Self>> {
        encoder.encode_observed(g, &fixture.tokens, &fixture.positions, visual, observe)
    }
}

impl ProbeScalar for f32 {
    fn encode(
        g: &Gpu,
        encoder: &TextEncoder,
        fixture: &FeatureFixture<Self>,
        visual: Option<VisualFeatures<'_, Self>>,
        observe: impl FnMut(usize, &str, &CudaSlice<Self>, usize) -> Result<()>,
    ) -> Result<CudaSlice<Self>> {
        encoder.encode_f32_observed(g, &fixture.tokens, &fixture.positions, visual, observe)
    }
}

fn compare_features<T: ProbeScalar>(
    g: &Gpu,
    encoder: &TextEncoder,
    fixture: FeatureFixture<T>,
) -> Result<Value> {
    ensure!(
        !fixture.trace_rows.is_empty()
            && fixture.trace_rows.iter().all(|&i| i < fixture.tokens.len()),
        "invalid trace rows"
    );
    let features = fixture
        .features
        .iter()
        .map(|f| g.upload(f))
        .collect::<Result<Vec<_>>>()?;
    let visual = || {
        features
            .split_first()
            .map(|(initial, deepstack)| VisualFeatures {
                rows: &fixture.visual_rows,
                initial,
                deepstack,
            })
    };
    let mut trace = BTreeMap::new();
    let output = T::encode(g, encoder, &fixture, visual(), |layer, op, plane, width| {
        let data = g.download(plane)?;
        let sample = fixture
            .trace_rows
            .iter()
            .flat_map(|&i| data[i * width..(i + 1) * width].iter().copied())
            .collect::<Vec<_>>();
        trace.insert(format!("{layer}:{op}"), sample);
        Ok(())
    })?;
    let output = g.download(&output)?;
    let repeat = T::encode(g, encoder, &fixture, visual(), |_, _, _, _| Ok(()))?;
    g.synchronize()?;
    let started = Instant::now();
    let timed = T::encode(g, encoder, &fixture, visual(), |_, _, _, _| Ok(()))?;
    g.synchronize()?;
    let seconds = started.elapsed().as_secs_f64();
    let repeat_exact = output == g.download(&repeat)?;
    Ok(json!({"words":output, "trace":trace,
        "repeat_exact":repeat_exact && output == g.download(&timed)?, "conditioning_s":seconds}))
}

fn fixture_report<T: ProbeScalar>(
    g: &Gpu,
    encoder: &TextEncoder,
    load_s: f64,
    resident: usize,
) -> Result<Value> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Fixtures<T> {
        One(FeatureFixture<T>),
        Multiple(Vec<FeatureFixture<T>>),
    }
    let input: Fixtures<T> = serde_json::from_reader(io::stdin().lock())?;
    match input {
        Fixtures::One(fixture) => compare_features(g, encoder, fixture),
        Fixtures::Multiple(fixtures) => {
            let reports = fixtures
                .into_iter()
                .map(|fixture| compare_features(g, encoder, fixture))
                .collect::<Result<Vec<_>>>()?;
            Ok(json!({"cases": reports, "load_s": load_s, "resident_bytes": resident}))
        }
    }
}

fn main() -> Result<()> {
    let model = env::args_os()
        .nth(1)
        .context("expected Qwen3-VL text encoder path")?;
    let gpu = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        gpu.starts_with("GPU-") && !gpu.contains(','),
        "expected one managed GPU"
    );
    let flags = env::args_os().skip(3).collect::<Vec<_>>();
    let mut g = Gpu::open_ampweave(&gpu)?;
    g.full_precision_reduction(true)?;
    g.set_reference_image_attention(flags.iter().any(|a| a == "--reference-flash"))?;
    let started = Instant::now();
    let model = Path::new(&model);
    let available = g.memory()?.0;
    let mut encoder = if flags.iter().any(|a| a == "--minimax-h3") {
        let archive = WeightArchive::open_shard(
            model
                .parent()
                .context("missing MiniMax checkpoint directory")?,
            model
                .file_name()
                .and_then(|name| name.to_str())
                .context("invalid MiniMax checkpoint filename")?,
        )?;
        TextEncoder::load_minimax_h3(&g, &archive)?
    } else {
        TextEncoder::load(&g, model)?
    };
    encoder.use_precise_attention(flags.iter().any(|a| a == "--precise"));
    encoder.use_reference_f32_weights(flags.iter().any(|a| a == "--reference-f32-weights"));
    g.synchronize()?;
    let load_s = started.elapsed().as_secs_f64();
    let resident = available.saturating_sub(g.memory()?.0);
    if env::args_os()
        .nth(2)
        .is_some_and(|a| a == "--feature-fixture")
    {
        let output = if flags.iter().any(|a| a == "--fp32") {
            fixture_report::<f32>(&g, &encoder, load_s, resident)?
        } else {
            fixture_report::<u16>(&g, &encoder, load_s, resident)?
        };
        serde_json::to_writer(io::stdout().lock(), &output)?;
        return Ok(());
    }
    let mut cases = Vec::new();
    for (rows, axes, mixed) in [
        (1, false, false),
        (23, false, false),
        (129, true, false),
        (63, true, true),
    ] {
        let tokens = (0..rows)
            .map(|i| 31 + (i * 157) % 19200)
            .collect::<Vec<_>>();
        let positions = (0..rows)
            .map(|i| {
                if axes {
                    [i, (i * 7) % rows, i / 3]
                } else {
                    [i; 3]
                }
            })
            .collect::<Vec<_>>();
        let features = |seed: usize| {
            g.upload(
                &(0..4 * encoder.layout().hidden)
                    .map(|i| {
                        bf16::from_f32((((i * 17 + seed * 7) % 31) as f32 - 15.) / 512.).to_bits()
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let visual = mixed
            .then(|| -> Result<_> {
                Ok((features(1)?, [features(2)?, features(3)?, features(4)?]))
            })
            .transpose()?;
        let run = || {
            encoder.encode_with_vision(
                &g,
                &tokens,
                &positions,
                visual.as_ref().map(|(base, features)| VisualFeatures {
                    rows: &[4, 5, 19, 20],
                    initial: base,
                    deepstack: features,
                }),
            )
        };
        let first = run()?;
        let words = g.download(&first)?;
        let started = Instant::now();
        let repeat = g.download(&run()?)?;
        cases.push(
            json!({"rows":rows,"spatial_rotary":axes,"visual_features":mixed,"words":words,
            "repeat_exact":words==repeat,"repeat_s":started.elapsed().as_secs_f64()}),
        );
    }
    serde_json::to_writer(
        io::stdout().lock(),
        &json!({"load_s":load_s,"layers":encoder.layout().layers,"cases":cases}),
    )?;
    Ok(())
}
