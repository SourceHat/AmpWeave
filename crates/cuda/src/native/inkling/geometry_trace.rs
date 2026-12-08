use super::{DecodeInput, ExpertLayer, ExpertPath, Gpu, InklingRunner, Ops, Tensor};
use ampweave_core::{
    ampweave::{Checkpoint, Inkling, PAGE},
    model::{Dtype, SnapshotSeal, WeightArchive},
    scheduler::{Batch, SnapshotKey, Work},
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{cell::RefCell, fs::OpenOptions, io::Write, path::PathBuf};

struct Mark {
    visit: usize,
    name: String,
    values: Vec<u32>,
}

thread_local! {
    static TRACE: RefCell<Option<Vec<Mark>>> = const { RefCell::new(None) };
}

pub(super) fn record(gpu: &Gpu, visit: usize, rows: usize, name: &str, t: &Tensor) -> Result<()> {
    TRACE.with(|trace| {
        let mut trace = trace.borrow_mut();
        let Some(marks) = trace.as_mut() else {
            return Ok(());
        };
        ensure!(
            rows > 0 && t.len().is_multiple_of(rows),
            "invalid trace row shape"
        );
        let cols = t.len() / rows;
        let values = match t {
            Tensor::Bf(words) => gpu
                .download_prefix(words, cols)?
                .into_iter()
                .map(|word| u32::from(word) << 16)
                .collect(),
            Tensor::Half(words) => gpu
                .download_prefix(words, cols)?
                .into_iter()
                .map(|word| half::f16::from_bits(word).to_f32().to_bits())
                .collect(),
            Tensor::Float(words) => gpu
                .download_prefix(words, cols)?
                .into_iter()
                .map(f32::to_bits)
                .collect(),
        };
        marks.push(Mark {
            visit,
            name: name.into(),
            values,
        });
        Ok(())
    })
}

fn trace(f: impl FnOnce() -> Result<()>) -> Result<Vec<Mark>> {
    TRACE.with(|trace| {
        ensure!(
            trace.replace(Some(Vec::new())).is_none(),
            "nested geometry trace"
        );
        Ok::<_, anyhow::Error>(())
    })?;
    let result = f();
    let marks = TRACE.with(|trace| trace.take().unwrap());
    result?;
    Ok(marks)
}

fn differences(reference: &Mark, candidate: &Mark) -> Result<Value> {
    ensure!(
        reference.visit == candidate.visit
            && reference.name == candidate.name
            && reference.values.len() == candidate.values.len()
            && !reference.values.is_empty(),
        "geometry trace stages do not align"
    );
    let mut changed = 0;
    let mut max_abs = 0_f64;
    let mut squared = 0_f64;
    for (&a, &b) in reference.values.iter().zip(&candidate.values) {
        changed += usize::from(a != b);
        let delta = f64::from(f32::from_bits(a)) - f64::from(f32::from_bits(b));
        ensure!(delta.is_finite(), "non-finite trace value");
        max_abs = max_abs.max(delta.abs());
        squared += delta * delta;
    }
    Ok(json!({
        "visit": reference.visit,
        "stage": reference.name,
        "words": reference.values.len(),
        "different_bits": changed,
        "max_abs": max_abs,
        "rms": (squared / reference.values.len() as f64).sqrt(),
    }))
}

fn compare(reference: &[Mark], candidate: &[Mark]) -> Result<Value> {
    ensure!(
        reference.len() == candidate.len() && !reference.is_empty(),
        "missing trace stages"
    );
    let mut first = Value::Null;
    let mut watch = Vec::new();
    let mut changed = 0;
    for (a, b) in reference.iter().zip(candidate) {
        let stats = differences(a, b)?;
        if stats["different_bits"] != 0 {
            changed += 1;
            if first.is_null() {
                first = stats.clone();
            }
        }
        if a.visit == 0
            && matches!(
                a.name.as_str(),
                "q8_attention" | "attention_output" | "expert_output" | "layer_output"
            )
        {
            watch.push(stats);
        }
    }
    Ok(json!({
        "stages": reference.len(),
        "changed_stages": changed,
        "first_difference": first,
        "visit_zero": watch,
    }))
}

const PREFIX: usize = 1024;
const CONTEXT: usize = 2048;
const POOL: usize = 4096;

fn block(id: u64, start: usize, rows: usize, tail_page: u32, prefill: bool) -> Batch {
    let mut pages: Vec<_> = (0..(start + rows).div_ceil(PAGE) as u32).collect();
    if start == PREFIX {
        *pages.last_mut().unwrap() = tail_page;
    }
    Batch {
        epoch: 0,
        items: vec![Work {
            id,
            start_pos: start,
            tokens: (start..start + rows)
                .map(|p| 40 + (p % 131) as u32)
                .collect(),
            pages: pages.into(),
            logits: !prefill,
            prefill,
            save_state: false,
        }],
    }
}

fn evaluate_arm(
    runner: &mut InklingRunner,
    seed: SnapshotKey,
    id: u64,
    rows: usize,
    replay_input: bool,
    page: u32,
) -> Result<Vec<Mark>> {
    runner.schedule(&[1, id], &[(id, seed)], &[seed])?;
    let batch = block(id, PREFIX, rows, page, rows > 1);
    let input = if replay_input {
        let key = runner.decode_key(&batch)?.context("decode key for trace")?;
        let slot = key.lanes()[0].slot;
        runner.scratch.page_tables[slot].stage(&runner.gpu, &batch.items[0], CONTEXT, POOL)?;
        Some(DecodeInput {
            token: runner.gpu.upload(&[batch.items[0].tokens[0] as i32])?,
            position: runner.gpu.upload(&[PREFIX as i32])?,
            key,
        })
    } else {
        None
    };
    let marks = trace(|| runner.evaluate(&batch, input.as_ref()).map(|_| ()))?;
    runner.schedule(&[1], &[], &[seed])?;
    Ok(marks)
}

fn run(phase: &mut &'static str) -> Result<Value> {
    let dir = PathBuf::from(std::env::var_os("AMPWEAVE_CHECKPOINT").context("checkpoint path")?);
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    *phase = "load";
    let seal = SnapshotSeal::read(&dir.join("snapshot.lock.json"))?;
    let checkpoint = Checkpoint::prepare_streaming(&dir, &seal)?;
    let window = checkpoint.config.text_config.sliding_window_size;
    let gpu = Gpu::open_ampweave(&uuid)?;
    let mut runner = InklingRunner::load(gpu, checkpoint, CONTEXT, POOL, 2, PAGE, Some(40 << 30))?;
    *phase = "shared_prefix";
    runner.schedule(&[1], &[], &[])?;
    for start in (0..PREFIX).step_by(PAGE) {
        runner.forward(&block(1, start, PAGE, 0, true))?;
    }
    let seed = SnapshotKey {
        request: 1,
        tokens: PREFIX,
    };
    runner.snapshot(seed)?;
    *phase = "trace";
    let narrow = evaluate_arm(&mut runner, seed, 2, 1, true, 4)?;
    let wide = evaluate_arm(&mut runner, seed, 3, PAGE, false, 5)?;
    let narrow_again = evaluate_arm(&mut runner, seed, 4, 1, true, 6)?;
    let eager = evaluate_arm(&mut runner, seed, 5, 1, false, 7)?;
    *phase = "compare";
    let control = compare(&narrow, &narrow_again)?;
    let bulk = compare(&narrow, &wide)?;
    let eager = compare(&narrow, &eager)?;
    let fixed = if std::env::var_os("AMPWEAVE_GEOMETRY_FIXED_BF16").is_some_and(|on| on == "1") {
        *phase = "fixed_bf16_trace";
        runner.gpu.set_stable_bf16_matmul(true);
        let one = evaluate_arm(&mut runner, seed, 6, 1, true, 8)?;
        let many = evaluate_arm(&mut runner, seed, 7, PAGE, false, 9)?;
        let again = evaluate_arm(&mut runner, seed, 8, 1, true, 10)?;
        let repeat = compare(&one, &again)?;
        ensure!(repeat["changed_stages"] == 0, "fixed BF16 control changed");
        let query_projection = one
            .iter()
            .zip(&many)
            .find(|(a, _)| a.visit == 0 && a.name == "model.llm.layers.0.attn.wq_du.weight")
            .context("missing fixed query projection")?;
        let query_projection = differences(query_projection.0, query_projection.1)?;
        ensure!(
            query_projection["different_bits"] == 0,
            "fixed BF16 query changed"
        );
        json!({
            "control_repeat": repeat,
            "query_projection": query_projection,
            "bulk_vs_decode": compare(&one, &many)?,
            "fixed_vs_default_decode": compare(&narrow, &one)?,
        })
    } else {
        Value::Null
    };
    let ordered = if std::env::var_os("AMPWEAVE_GEOMETRY_ORDERED").is_some_and(|on| on == "1") {
        *phase = "ordered_attention_trace";
        runner.gpu.set_stable_bf16_matmul(true);
        runner.set_ordered_attention(true);
        let one = evaluate_arm(&mut runner, seed, 9, 1, true, 11)?;
        let many = evaluate_arm(&mut runner, seed, 10, PAGE, false, 12)?;
        let again = evaluate_arm(&mut runner, seed, 11, 1, true, 13)?;
        let repeat = compare(&one, &again)?;
        ensure!(
            repeat["changed_stages"] == 0,
            "ordered attention control changed"
        );
        let bulk = compare(&one, &many)?;
        let q8 = bulk["visit_zero"]
            .as_array()
            .context("missing first layer comparisons")?
            .iter()
            .find(|x| x["stage"] == "q8_attention")
            .context("missing Q8 comparison")?;
        ensure!(
            q8["different_bits"] == 0,
            "first local attention visit changed"
        );
        json!({"control_repeat":repeat,"bulk_vs_decode":bulk})
    } else {
        Value::Null
    };
    Ok(json!({
        "passed": control["changed_stages"] == 0,
        "checkpoint_revision": seal.revision,
        "shared_prefix_tokens": PREFIX,
        "local_window_tokens": window,
        "wide_rows": PAGE,
        "narrow_rows": 1,
        "replay_inputs_used_without_graph_capture": true,
        "control_repeat": control,
        "bulk_vs_decode": bulk,
        "eager_vs_decode": eager,
        "fixed_bf16": fixed,
        "ordered_attention": ordered,
        "timing_claim": false,
    }))
}

#[test]
#[ignore = "requires one admitted CUDA GPU and an AmpWeave checkpoint"]
fn decode_and_prefill_first_row_geometry() -> Result<()> {
    let path = PathBuf::from(std::env::var_os("AMPWEAVE_GEOMETRY_REPORT").context("report path")?);
    let mut phase = "configure";
    let report = run(&mut phase).unwrap_or_else(|_| json!({"passed": false, "failure_site":phase}));
    let mut out = OpenOptions::new().create_new(true).write(true).open(path)?;
    serde_json::to_writer_pretty(&mut out, &report)?;
    writeln!(out)?;
    ensure!(
        report["passed"] == true,
        "geometry trace did not produce a repeatable control"
    );
    Ok(())
}

fn projection() -> Result<Value> {
    let dir = PathBuf::from(std::env::var_os("AMPWEAVE_CHECKPOINT").context("checkpoint path")?);
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    let config = Inkling::read(&dir)?;
    let text = &config.text_config;
    let archive = WeightArchive::open(&dir)?;
    let (heads, _, head_dim) = text.heads(0);
    let h = text.hidden_size;
    let output = heads * head_dim;
    let vocab = text.vocab_size;
    let names = [
        "model.llm.embed.weight",
        "model.llm.embed_norm.weight",
        "model.llm.layers.0.attn_norm.weight",
        "model.llm.layers.0.attn.wq_du.weight",
    ];
    ensure!(text.is_local(0));
    for (name, shape) in names
        .iter()
        .zip([&[vocab, h][..], &[h], &[h], &[output, h]])
    {
        archive.require(name, Dtype::Bf16, shape)?;
    }
    let mut gpu = Gpu::open_ampweave(&uuid)?;
    let mut input = Vec::with_capacity(PAGE * h);
    for p in PREFIX..PREFIX + PAGE {
        let token = 40 + p % 131;
        let bytes = archive.read_slice(names[0], (token * h * 2) as u64, h * 2)?;
        input.extend(
            bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]])),
        );
    }
    let tensor = |name| -> Result<Tensor> { Ok(gpu.upload(&archive.read_u16(name)?)?.into()) };
    let hidden = Tensor::from(gpu.upload(&input)?);
    let hidden = Ops(&gpu).norm(&hidden, Some(&tensor(names[1])?), h, text.rms_norm_eps)?;
    let hidden = Ops(&gpu).norm(&hidden, Some(&tensor(names[2])?), h, text.rms_norm_eps)?;
    let weight = tensor(names[3])?;
    let project = |gpu: &Gpu, rows, input: &Tensor| -> Result<Tensor> {
        Ops(gpu).project(input, &weight, (rows, h, output), true, false)
    };
    let sample_rows = [0, 1, 15, 16, 143, PAGE - 1];
    let words = |numbers: Vec<u16>| numbers.into_iter().map(|w| u32::from(w) << 16).collect();
    let make = |gpu: &Gpu, row, out: &Tensor| -> Result<Mark> {
        Ok(Mark {
            visit: 0,
            name: names[3].into(),
            values: words(gpu.download_view(&out.bf()?.slice(row * output..(row + 1) * output))?),
        })
    };
    let scan = |gpu: &Gpu| -> Result<Vec<(Mark, Mark)>> {
        let wide = project(gpu, PAGE, &hidden)?;
        let mut compared = Vec::new();
        for row in sample_rows {
            let mut own = gpu.zeros::<u16>(h)?;
            gpu.stream
                .memcpy_dtod(&hidden.bf()?.slice(row * h..(row + 1) * h), &mut own)?;
            let narrow = project(gpu, 1, &own.into())?;
            compared.push((make(gpu, 0, &narrow)?, make(gpu, row, &wide)?));
        }
        Ok(compared)
    };
    let baseline = scan(&gpu)?;
    gpu.set_stable_bf16_matmul(true);
    let fixed = scan(&gpu)?;
    let mut cases = Vec::new();
    for ((row, (b1, bwide)), (c1, cwide)) in sample_rows.into_iter().zip(&baseline).zip(&fixed) {
        cases.push(json!({
            "row": row,
            "cublas_narrow_vs_wide": differences(b1, bwide)?,
            "fixed_narrow_vs_wide": differences(c1, cwide)?,
            "fixed_vs_cublas_narrow": differences(b1, c1)?,
        }));
    }
    let passed = cases
        .iter()
        .all(|s| s["fixed_narrow_vs_wide"]["different_bits"] == 0)
        && cases
            .iter()
            .any(|s| s["cublas_narrow_vs_wide"]["different_bits"] != 0);
    Ok(json!({
        "passed": passed,
        "input_width": h,
        "output_width": output,
        "wide_rows": PAGE,
        "production_weights": true,
        "cases": cases,
        "timing_claim": false,
    }))
}

#[test]
#[ignore = "requires one admitted CUDA GPU and the Inkling query projection"]
fn fixed_bf16_query_projection_is_row_count_invariant() -> Result<()> {
    let path =
        PathBuf::from(std::env::var_os("AMPWEAVE_PROJECTION_REPORT").context("report path")?);
    let report = projection()?;
    let mut out = OpenOptions::new().create_new(true).write(true).open(path)?;
    serde_json::to_writer_pretty(&mut out, &report)?;
    writeln!(out)?;
    ensure!(
        report["passed"] == true,
        "fixed-order BF16 projection control did not pass"
    );
    Ok(())
}

fn experts() -> Result<Value> {
    let dir = PathBuf::from(std::env::var_os("AMPWEAVE_CHECKPOINT").context("checkpoint path")?);
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    let config = Inkling::read(&dir)?;
    let text = &config.text_config;
    let shape = text.experts();
    let archive = WeightArchive::open_shard(&dir, "ampweave-layer-000.safetensors")?;
    let gpu = Gpu::open_ampweave(&uuid)?;
    let expert = ExpertLayer::load(&gpu, &archive, 0, shape)?;
    let h = shape.hidden;
    let top = shape.top_k;
    let input = (0..PAGE * h)
        .map(|i| {
            let mixed = (i as u32).wrapping_mul(0x9e37_79b9).rotate_left(20);
            half::bf16::from_f32((mixed >> 16) as f32 / 32768. - 1.).to_bits()
        })
        .collect::<Vec<_>>();
    let ids = (0..PAGE)
        .flat_map(|r| (0..top).map(move |k| ((19 * k + 31 * r) % shape.count) as i32))
        .collect::<Vec<_>>();
    let routes = (0..PAGE * top)
        .map(|i| ((i % top) + 1) as f32 / (top * (top + 1) / 2) as f32)
        .collect::<Vec<_>>();
    let input = gpu.upload(&input)?;
    let ids = gpu.upload(&ids)?;
    let routes = gpu.upload(&routes)?;
    let mut scratch = gpu.zeros::<u8>(ExpertLayer::workspace_bytes(PAGE, shape)?)?;
    let mut arm = |width: usize, path: ExpertPath| -> Result<Mark> {
        let mut result = gpu.zeros::<u16>(PAGE * h)?;
        let mut x = gpu.zeros::<u16>(width * h)?;
        let mut selected = gpu.zeros::<i32>(width * top)?;
        let mut weight = gpu.zeros::<f32>(width * top)?;
        let mut y = gpu.zeros::<u16>(width * h)?;
        for row in (0..PAGE).step_by(width) {
            let values = row * h..(row + width) * h;
            let pairs = row * top..(row + width) * top;
            gpu.stream
                .memcpy_dtod(&input.slice(values.clone()), &mut x)?;
            gpu.stream
                .memcpy_dtod(&ids.slice(pairs.clone()), &mut selected)?;
            gpu.stream.memcpy_dtod(&routes.slice(pairs), &mut weight)?;
            expert.forward(
                &gpu,
                &x,
                &selected,
                &weight,
                &mut y,
                &mut scratch,
                width,
                text.mlp_gate_softcap,
                text.mlp_up_softcap,
                path,
            )?;
            gpu.stream.memcpy_dtod(&y, &mut result.slice_mut(values))?;
        }
        Ok(Mark {
            visit: 0,
            name: "expert_output".into(),
            values: gpu
                .download(&result)?
                .into_iter()
                .map(|x| u32::from(x) << 16)
                .collect(),
        })
    };
    let direct = arm(1, ExpertPath::Direct)?;
    let integer = arm(PAGE, ExpertPath::Integer)?;
    let one = arm(1, ExpertPath::Tensor)?;
    let two = arm(2, ExpertPath::Tensor)?;
    let wide = arm(PAGE, ExpertPath::Tensor)?;
    let repeat = arm(PAGE, ExpertPath::Tensor)?;
    let control = differences(&wide, &repeat)?;
    let single = differences(&wide, &one)?;
    let pair = differences(&wide, &two)?;
    Ok(json!({
        "passed": control["different_bits"]==0 && single["different_bits"]==0 && pair["different_bits"]==0,
        "rows": PAGE,
        "expert_count": shape.count,
        "top_k": top,
        "repeat":control,
        "tensor_one_vs_bulk":single,
        "tensor_two_vs_bulk":pair,
        "default_one_vs_bulk":differences(&direct,&integer)?,
        "tensor_vs_direct":differences(&direct,&one)?,
        "tensor_vs_integer":differences(&integer,&wide)?,
        "timing_claim":false,
    }))
}

#[test]
#[ignore = "requires one admitted CUDA GPU and Inkling expert weights"]
fn bf16_mixed_experts_keep_order_across_batch_width() -> Result<()> {
    let path = PathBuf::from(std::env::var_os("AMPWEAVE_EXPERT_REPORT").context("report path")?);
    let report = experts()?;
    let mut out = OpenOptions::new().create_new(true).write(true).open(path)?;
    serde_json::to_writer_pretty(&mut out, &report)?;
    writeln!(out)?;
    ensure!(
        report["passed"] == true,
        "expert accumulation changed across widths"
    );
    Ok(())
}
