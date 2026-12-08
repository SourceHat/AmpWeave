use ampweave_core::{
    minimax_h3::{
        DenoiseLayout, DenoiseTime, DenoiserPack as P, Keyframe, LatentVideo, ReferenceLatents,
    },
    model::WeightArchive,
};
use ampweave_cuda::native::{
    Gpu,
    minimax_h3::{
        BlockKind, DenoiseGeometry, DenoiserBlock, DenoiserWorkspace, finish_text, project_text,
    },
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde_json::json;
use std::{
    collections::BTreeMap,
    env,
    io::{self, Read},
    path::Path,
};

const H: usize = P::HIDDEN;
const INNER: usize = P::HEADS * P::HEAD_WIDTH;
const MLP: usize = P::BRANCHES;
const STAGES: [(&str, usize); 13] = [
    ("attn_norm", H),
    ("qkv", INNER * 3),
    ("query", INNER),
    ("key", INNER),
    ("value", INNER),
    ("attended", INNER),
    ("attn_output", H),
    ("residual", H),
    ("mlp_norm", H),
    ("mlp_up", MLP * 2),
    ("gate", MLP),
    ("mlp_output", H),
    ("state", H),
];

fn words(input: &mut impl Read, len: usize) -> Result<Vec<u16>> {
    let mut data = vec![0; 2 * len];
    input.read_exact(&mut data)?;
    Ok(data
        .chunks_exact(2)
        .map(|a| u16::from_le_bytes([a[0], a[1]]))
        .collect())
}

fn integer(input: &mut impl Read) -> Result<usize> {
    let mut word = [0; 4];
    input.read_exact(&mut word)?;
    Ok(u32::from_le_bytes(word) as usize)
}

#[derive(Default)]
struct Metric {
    count: usize,
    differing: usize,
    squared: f64,
    reference: f64,
    largest: f64,
}

impl Metric {
    fn add(&mut self, run: &[u16], expected: &[u16]) -> Result<()> {
        self.count += run.len();
        for (&a, &b) in run.iter().zip(expected) {
            self.differing += usize::from(a != b);
            let a = f64::from(bf16::from_bits(a).to_f32());
            let b = f64::from(bf16::from_bits(b).to_f32());
            ensure!(a.is_finite() && b.is_finite(), "non-finite H3 intermediate");
            self.squared += (a - b) * (a - b);
            self.reference += b * b;
            self.largest = self.largest.max((a - b).abs());
        }
        Ok(())
    }

    fn summary(&self) -> serde_json::Value {
        json!({"values": self.count, "differing": self.differing,
               "relative_rms": (self.squared / self.reference.max(1e-60)).sqrt(),
               "max_abs": self.largest})
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let refiner = args.first().is_some_and(|a| a == "--refiner");
    let pika_mid = args.first().is_some_and(|a| a == "--pika-mid");
    let args = &args[usize::from(refiner || pika_mid)..];
    ensure!(
        ((1 + usize::from(!refiner))..=3).contains(&args.len()),
        "expected [--refiner] CHECKPOINT [ADAPTER] [flash]"
    );
    let adapter = args
        .get(1)
        .filter(|a| *a != "flash")
        .map(|file| {
            let file = Path::new(file);
            WeightArchive::open_shard(
                file.parent().context("missing adapter directory")?,
                file.file_name()
                    .and_then(|n| n.to_str())
                    .context("invalid adapter name")?,
            )
        })
        .transpose()?;
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some()
            && device.starts_with("GPU-")
            && !device.contains(','),
        "expected one managed GPU"
    );
    let mut gpu = Gpu::open_ampweave(&device)?;
    gpu.full_precision_reduction(true)?;
    gpu.set_reference_image_attention(args.iter().skip(1).any(|x| x == "flash"))?;
    let pack = P::open(Path::new(&args[0]))?;
    let (cond, expected_rows, times) = if refiner {
        (None, None, 0)
    } else {
        let geom = DenoiseGeometry::load(&gpu, &pack)?;
        let layout = DenoiseLayout::new(
            19,
            LatentVideo {
                frames: 3,
                height: 12,
                width: 16,
            },
            17,
            &[Keyframe {
                pixel_frame: 8,
                visual_frames: 1,
                audio_frames: 4,
            }],
            &[ReferenceLatents::Image {
                height: 10,
                width: 8,
            }],
        )?;
        let tags: Vec<_> = (0..19).map(|i| u8::from(i % 5 != 0)).collect();
        let time = layout.time_plan(
            DenoiseTime {
                sigma: if pika_mid { 0.75 } else { 0.5327739 },
                video_shift: 12.,
                audio_shift: 3.,
                visual_reference: if pika_mid { 1. } else { 0.999 },
                audio_reference: 1.,
            },
            Some(&tags),
            None,
            None,
        )?;
        (
            Some(geom.prepare(&gpu, layout.positions(), &time.times, &time.rows)?),
            Some(layout.positions().len()),
            time.times.len(),
        )
    };
    let mut tape = io::BufReader::new(io::stdin().lock());
    let mut magic = [0; 8];
    tape.read_exact(&mut magic)?;
    let rows = integer(&mut tape)?;
    let blocks = integer(&mut tape)?;
    let with_finish = refiner && &magic == b"H3RFIN03";
    let initial = refiner && (&magic == b"H3RFIN02" || with_finish);
    ensure!(
        (&magic == b"H3TAPE01" || initial)
            && (1..=4096).contains(&rows)
            && expected_rows.is_none_or(|n| rows == n)
            && (1..=4).contains(&blocks),
        "invalid H3 replay tape"
    );
    let mut unanchored = None;
    let projection = if initial {
        let input = gpu.upload(&words(&mut tape, rows * 5120)?)?;
        let expected = words(&mut tape, rows * H)?;
        let projected = project_text(&gpu, &pack.weights, &input)?;
        let got = gpu.download(&projected)?;
        if with_finish {
            unanchored = Some(projected);
        }
        let mut m = Metric::default();
        m.add(&got, &expected)?;
        Some(m.summary())
    } else {
        None
    };
    let mut scratch = DenoiserWorkspace::new(
        &gpu,
        rows,
        2048,
        times,
        if adapter.is_some() { 384 } else { 0 },
    )?;
    let mut cases = Vec::with_capacity(blocks);
    for _ in 0..blocks {
        let index = integer(&mut tape)?;
        let mut state = gpu.upload(&words(&mut tape, rows * H)?)?;
        let refs = STAGES
            .iter()
            .map(|&(stage, width)| Ok((stage, (width, words(&mut tape, rows * width)?))))
            .collect::<Result<BTreeMap<_, _>>>()?;
        let kind = if refiner {
            BlockKind::Refine(index)
        } else {
            BlockKind::Denoise(index)
        };
        let b = DenoiserBlock::load(&gpu, &pack, kind, adapter.as_ref())?;
        if let Some(state) = &mut unanchored {
            b.forward(&gpu, state, None, &mut scratch)?;
        }
        let mut stats = BTreeMap::<_, Metric>::new();
        b.replay(
            &gpu,
            &mut state,
            cond.as_ref(),
            &mut scratch,
            |id, start, mut view| {
                let (width, expected) = &refs[id];
                let base = start * width;
                let expected = &expected[base..base + view.len()];
                let got = gpu.download_view(&view.as_view())?;
                stats.entry(id).or_default().add(&got, expected)?;
                gpu.upload_view(expected, &mut view)
            },
        )?;
        ensure!(stats.len() == STAGES.len(), "incomplete H3 replay");
        let stages = stats
            .into_iter()
            .map(|(k, m)| (k, m.summary()))
            .collect::<BTreeMap<_, _>>();
        cases.push(json!({"layer":index,"stages":stages}));
    }
    let final_norm = if let Some(unanchored) = unanchored {
        let anchor = gpu.upload(&words(&mut tape, rows * H)?)?;
        let expected = words(&mut tape, rows * H)?;
        let mut matches = Vec::with_capacity(2);
        for text in [anchor, unanchored] {
            let actual = gpu.download(&finish_text(&gpu, &pack, &text)?)?;
            let mut m = Metric::default();
            m.add(&actual, &expected)?;
            matches.push(m.summary());
        }
        Some(json!({"anchored":matches[0],"full_refiner":matches[1]}))
    } else {
        None
    };
    ensure!(tape.read(&mut [0; 1])? == 0, "extra H3 tape data");
    if let Some(projection) = projection {
        serde_json::to_writer(
            io::stdout().lock(),
            &json!({"projection":projection,"blocks":cases,"final_norm":final_norm}),
        )?;
    } else {
        serde_json::to_writer(io::stdout().lock(), &cases)?;
    }
    Ok(())
}
