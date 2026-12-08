//! Compare target decode shapes on the same independently primed cache.
use ampweave_core::{
    ampweave::PAGE,
    chat::{ChatTokenizer, Message},
    glm5::Checkpoint,
};
use ampweave_cuda::native::{
    Gpu,
    glm5::{
        edge::Embedding,
        rank::{Limits, Rank, Sequence, TracePoint},
        sparse::Precision,
    },
};
use anyhow::{Context, Result, ensure};
use std::{path::Path, time::Instant};

const DECODE_ROWS: usize = 128;

struct Probe<'a> {
    gpu: &'a Gpu,
    table: &'a Embedding,
    rank: &'a mut Rank,
    width: usize,
    pages: [Vec<u32>; 2],
}

impl Probe<'_> {
    fn execute(
        &mut self,
        ids: &[u32],
        slot: usize,
        base: usize,
        checkpoint: Option<usize>,
        trace: bool,
    ) -> Result<Vec<TracePoint>> {
        // Match the serving runner: the residual arena has capacity for a
        // full forward batch, including unused rows of a fixed GEMM tile.
        let mut value = self.gpu.zeros(DECODE_ROWS * self.width)?;
        self.table.expand(self.gpu, ids, &mut value)?;
        let pages = &self.pages[slot][..(base + ids.len()).div_ceil(PAGE)];
        let plan = [Sequence {
            pages,
            base,
            rows: ids.len(),
            slot,
            reset: base == 0,
            checkpoints: checkpoint,
        }];
        if trace {
            self.rank.trace_rows(self.gpu, &mut value, &plan)
        } else {
            self.rank.forward(self.gpu, &mut value, &plan)?;
            Ok(Vec::new())
        }
    }

    fn prefill(&mut self, tokens: &[u32], slot: usize) -> Result<()> {
        for (i, chunk) in tokens.chunks(DECODE_ROWS).enumerate() {
            self.execute(chunk, slot, i * DECODE_ROWS, None, false)?;
        }
        Ok(())
    }
}

fn compare(reference: &[TracePoint], candidate: &[TracePoint], row: usize) -> Result<String> {
    let mut differences = Vec::new();
    ensure!(
        reference.len() == candidate.len(),
        "GLM5 trace points differ"
    );
    for (left, right) in reference.iter().zip(candidate) {
        let w = left.width;
        ensure!(
            left.site == right.site
                && left.layer == right.layer
                && w == right.width
                && left.values.len() == w
                && right.values.len() >= (row + 1) * w,
            "GLM5 trace spans differ"
        );
        let mut changed = 0usize;
        let mut maximum = 0.0f64;
        let (mut error, mut signal) = (0.0f64, 0.0f64);
        for (&a, &b) in left
            .values
            .iter()
            .zip(&right.values[row * w..(row + 1) * w])
        {
            ensure!(a.is_finite() && b.is_finite(), "non-finite GLM5 trace");
            let delta = f64::from(a) - f64::from(b);
            changed += usize::from(a.to_bits() != b.to_bits());
            maximum = maximum.max(delta.abs());
            error += delta * delta;
            signal += f64::from(a).powi(2);
        }
        if changed > 0 {
            differences.push(format!(
                r#"{{"layer":{},"site":"{}","words":{changed},"max_abs":{maximum},"relative_rms":{}}}"#,
                left.layer, left.site, (error / signal.max(1e-24)).sqrt(),
            ));
        }
    }
    Ok(format!("[{}]", differences.join(",")))
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [model, layers, precision, options @ ..] = args.as_slice() else {
        anyhow::bail!(
            "expected model directory, layer count, q8 or fp16, optional matmul width and prefix lengths"
        );
    };
    let precision = match precision.as_str() {
        "q8" => Precision::Q8,
        "fp16" => Precision::Fp16,
        _ => anyhow::bail!("unknown GLM5 cache precision"),
    };
    let root = Path::new(model);
    let pack = Checkpoint::open(root)?;
    let vocab = pack.text.vocab_size;
    let tokenizer = ChatTokenizer::load_glm5(root)?;
    let id = std::env::var("CUDA_VISIBLE_DEVICES").context("select an admitted GPU UUID")?;
    ensure!(
        id.starts_with("GPU-") && !id.contains(','),
        "expected one GPU UUID"
    );
    let mut gpu = Gpu::open_ampweave(&id)?;
    let mut lengths = options.iter();
    if let Some(width) = lengths.next() {
        gpu.set_small_matmul_width(width.parse()?)?;
    }
    let prefixes = lengths
        .map(|r| r.parse::<usize>())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    ensure!(
        prefixes.iter().all(|&p| (30..=16_384).contains(&p)),
        "invalid GLM5 probe prefix"
    );
    let max_prefix = prefixes.iter().copied().max().unwrap_or(120);
    let slot_pages = (max_prefix + 3).div_ceil(PAGE);
    gpu.full_precision_reduction(true)?;
    let start = Instant::now();
    let width = pack.text.hc_mult * pack.text.hidden_size;
    let table = Embedding::load(&gpu, &pack)?;
    let mut rank = Rank::load(
        &gpu,
        &pack,
        0..layers.parse()?,
        Limits {
            batch_rows: DECODE_ROWS,
            recurrent_slots: 3,
            page_tokens: PAGE * slot_pages * 2,
            cache_precision: precision,
            packed_projections: false,
        },
    )?;
    gpu.synchronize()?;
    let load_s = start.elapsed().as_secs_f64();
    let mut probe = Probe {
        gpu: &gpu,
        table: &table,
        rank: &mut rank,
        width,
        pages: std::array::from_fn(|slot| {
            (slot * slot_pages..(slot + 1) * slot_pages)
                .map(|p| p as u32)
                .collect()
        }),
    };
    let mut results = Vec::new();
    let short = ["chess", "quartz", "compass"]
        .into_iter()
        .map(|topic| (topic, None));
    let long = prefixes.into_iter().map(|len| ("chess", Some(len)));
    for (i, (topic, prefix)) in short.chain(long).enumerate() {
        let text = format!(
            "Write a detailed two-paragraph explanation of how {topic} works. Use plain text."
        );
        let mut prompt = tokenizer.encode(&tokenizer.render_chat(
            &[Message::text("user", text)],
            &[],
            None,
        )?)?;
        if let Some(prefix) = prefix {
            let filler =
                tokenizer.encode(" A numbered sample with a different repeated pattern.")?;
            ensure!(
                !filler.is_empty() && prefix >= prompt.len(),
                "invalid GLM5 filler"
            );
            let offset = prompt.len() / 2;
            prompt.splice(
                offset..offset,
                filler.into_iter().cycle().take(prefix - prompt.len()),
            );
        }
        // The row widths, positions and page ownership are the only difference
        // between the two paths. The continuation is fixed before either pass.
        let continuation =
            tokenizer.encode(&format!(" {topic} is a subject with several parts"))?;
        ensure!(
            prompt.len() <= max_prefix
                && continuation.len() >= 3
                && continuation.iter().all(|t| (*t as usize) < vocab),
            "invalid GLM5 shape fixture"
        );
        let base = prompt.len();
        probe.prefill(&prompt, 0)?;
        let single_a = probe.execute(&continuation[..1], 0, base, None, true)?;
        let single_b = probe.execute(&continuation[1..2], 0, base + 1, None, true)?;
        let single_next = probe.execute(&continuation[2..3], 0, base + 2, None, true)?;
        probe.prefill(&prompt, 1)?;
        let wide = probe.execute(&continuation[..2], 1, base, Some(2), true)?;
        let wide_next = probe.execute(&continuation[2..3], 1, base + 2, None, true)?;
        let a = compare(&single_a, &wide, 0)?;
        let b = compare(&single_b, &wide, 1)?;
        let carry = compare(&single_next, &wide_next, 0)?;
        results.push(format!(
            r#"{{"case":{i},"prefix_tokens":{base},"row_0":{a},"row_1":{b},"next_row":{carry}}}"#,
        ));
    }
    println!(r#"{{"load_s":{load_s},"cases":[{}]}}"#, results.join(","));
    Ok(())
}
