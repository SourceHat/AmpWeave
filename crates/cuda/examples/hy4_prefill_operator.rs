use ampweave_core::{
    chat::{ChatTokenizer, Message},
    hy4::Checkpoint,
};
use ampweave_cuda::native::{
    Gpu,
    hy4::pipeline::diagnostic::{layer_zero, prefill_math_matrix, prefill_prefix},
};
use anyhow::{Context, Result, ensure};
use std::{env, fs::OpenOptions, io::Write, path::Path};

fn main() -> Result<()> {
    let mut a = env::args_os().skip(1).collect::<Vec<_>>();
    let prefix = if a.len() == 6 && (a[4] == "--prefix-layers" || a[4] == "--prefix-lanes") {
        let preserve_lanes = a[4] == "--prefix-lanes";
        let count = a[5]
            .to_str()
            .context("invalid layer count")?
            .parse::<usize>()?;
        a.truncate(4);
        Some((count, preserve_lanes))
    } else {
        None
    };
    let stable = a.last().is_some_and(|x| x == "--stable-projections");
    let matrix = a.last().is_some_and(|x| x == "--math-matrix");
    let lane_pair = a.last().is_some_and(|x| x == "--lane-pair");
    if stable || matrix || lane_pair {
        a.pop();
    }
    let [fixed, experts, engram, output] = a.as_slice() else {
        anyhow::bail!(
            "expected FIXED EXPERTS ENGRAM REPORT [--stable-projections | --prefix-layers N | --prefix-lanes N | --math-matrix | --lane-pair]"
        );
    };
    let device = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        env::var_os("MESHIFY_JOB_ID").is_some()
            && device.starts_with("GPU-")
            && !device.contains(','),
        "use a managed single GPU job"
    );
    let fixed = Path::new(fixed);
    let p = Checkpoint::open(fixed, Path::new(experts), Path::new(engram))?;
    let chat = ChatTokenizer::load_hy4(fixed)?;
    let [a, b] = [
        "List the integers from 11 up to 75, separated by commas. Include each once.",
        "Write a short, three-paragraph explanation of why shadows move across a sundial.",
    ]
    .map(|text| {
        chat.render(&[Message::text("user", text)], &[])
            .and_then(|s| chat.encode(&s))
    });
    let (a, b) = (a?, b?);
    let mut g = Gpu::open_ampweave(&device)?;
    g.set_stable_bf16_matmul(stable);
    let report = match prefix {
        Some((layers, true)) => prefill_prefix(&mut g, &p, [&a[..7], &b], layers, true)?,
        Some((layers, false)) => prefill_prefix(&mut g, &p, [&a, &b], layers, false)?,
        None if matrix => prefill_math_matrix(&mut g, &p, [&a, &b], 0, true)?,
        None if lane_pair => {
            let short = prefill_math_matrix(&mut g, &p, [&a, &b], 0, false)?;
            let text = format!(
                "Summarize the explanation in a sentence. {}",
                "A sundial marks the apparent motion of the sun as its shadow crosses the dial face. ".repeat(8),
            );
            let longer = chat.encode(&chat.render(&[Message::text("user", &text)], &[])?)?;
            let sliding = prefill_math_matrix(&mut g, &p, [&a, &longer], 3, false)?;
            serde_json::json!({"indexed":short,"sliding":sliding})
        }
        None => layer_zero(&mut g, &p, [&a, &b])?,
    };
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    serde_json::to_writer_pretty(
        &mut file,
        &serde_json::json!({"stable_projections":stable || prefix.is_some_and(|(_,preserve)|!preserve),"comparison":report}),
    )?;
    writeln!(file)?;
    Ok(())
}
