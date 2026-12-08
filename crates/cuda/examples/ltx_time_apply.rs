use ampweave_core::ltx::{Checkpoint, Geometry, TimeMask, TimeStep};
use ampweave_cuda::native::{Gpu, ltx_time::TimeBank};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{env, path::Path};

fn main() -> Result<()> {
    let device = env::var("CUDA_VISIBLE_DEVICES").context("select the admitted device")?;
    ensure!(
        device.starts_with("GPU-") && !device.contains(','),
        "select one GPU UUID"
    );
    let paths: Vec<_> = env::args_os().skip(1).collect();
    let [dit, video, audio] = paths.as_slice() else {
        anyhow::bail!("expected denoiser, video VAE and audio VAE paths");
    };
    let c = Checkpoint::open(Path::new(dit), Path::new(video), Path::new(audio))?;
    let v = Geometry::new(1920, 1088, 241)?;
    let a = c.audio_layout.geometry(241, 24)?;
    let carry = |n| {
        (0..n)
            .map(|i| if i < 2 { 0. } else { 1. })
            .collect::<Vec<_>>()
    };
    let vm = carry(v.latent[0]);
    let am = carry(a.shape[1]);
    let plan = TimeStep::new(
        c.time,
        (v, 0.84217, TimeMask::Frames(&vm)),
        (a, 0.60637, TimeMask::Frames(&am)),
    )?;
    let g = Gpu::open_ampweave(&device)?;
    g.full_precision_reduction(true)?;
    let bank = TimeBank::load(&g, &c)?;
    let mut work = bank.workspace(&g, &plan)?;
    let output = bank.forward(&g, &plan, &mut work)?;
    for (device, host) in [(&output.video, &plan.video), (&output.audio, &plan.audio)] {
        let (indices, stride) = host.index_table();
        ensure!(device.rows == host.rows() && device.stride == stride);
        ensure!(g.download(device.slots.as_ref().context("expected a carry mask")?)? == indices);
    }
    let mut items = Vec::new();
    for row in output.clocks {
        items.push(json!({
            "role":row.role,"modulation":g.download(&row.modulation)?,
            "embedded":row.embedded.as_ref().map(|x|g.download(x)).transpose()?,
        }));
    }
    println!("{}", json!({"blocks":items}));
    Ok(())
}
