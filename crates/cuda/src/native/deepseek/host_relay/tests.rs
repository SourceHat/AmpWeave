use super::*;
use ampweave_core::deepseek::ResidualLayout;
use anyhow::Context;
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, path::Path};

fn run(fixture: &Path, site: &mut &'static str) -> Result<Value> {
    let visible = std::env::var("CUDA_VISIBLE_DEVICES")?;
    let (from, to) = visible.split_once(',').context("two admitted UUIDs")?;
    ensure!(from.starts_with("GPU-") && to.starts_with("GPU-") && !to.contains(','));
    let (source, dest) = (Gpu::open_ampweave(from)?, Gpu::open_ampweave(to)?);
    let layout = ResidualLayout::open(fixture)?;
    *site = "create_relay";
    let mut relay = HostRelay::available(&source, &dest)?.context("portable pinned relay")?;
    let per_row = layout.stream_width() * size_of::<u16>();
    let with_mix = per_row + layout.streams() * size_of::<f32>();
    let large = 3 * (CHUNK / with_mix) + 1;
    let cases = [
        (1, false),
        (2, true),
        (CHUNK / per_row, false),
        (large, true),
        (large, false),
    ];

    *site = "blocking_control";
    let mut inputs = Vec::new();
    let mut reference = Vec::new();
    for (case, (rows, mixer)) in cases.into_iter().cycle().take(2 * cases.len()).enumerate() {
        let word = |i: usize| (i as u32).wrapping_mul(0x85eb_ca6b) ^ (case as u32 + 3) * 131_071;
        let hidden = (0..rows * layout.stream_width())
            .map(|i| word(i) as u16)
            .collect::<Vec<_>>();
        let previous = mixer.then(|| {
            (0..rows * layout.streams())
                .map(|i| f32::from_bits(0x3e00_0000 | (word(i) & 0x003f_ffff)))
                .collect::<Vec<_>>()
        });
        let input = ResidualBatch::new(
            layout,
            rows,
            source.upload(&hidden)?,
            previous.as_ref().map(|p| source.upload(p)).transpose()?,
        )?;
        reference.push(input.transfer(&source, &dest)?);
        inputs.push(input);
    }

    *site = "queue_and_drop_source";
    let mut queued = Vec::new();
    let mut chunks = 0;
    for input in &inputs {
        let (hidden, mix) = input.parts();
        let transient = ResidualBatch::new(
            layout,
            input.rows(),
            hidden.try_clone()?,
            mix.map(CudaSlice::try_clone).transpose()?,
        )?;
        chunks += input
            .rows()
            .div_ceil(CHUNK / if mix.is_some() { with_mix } else { per_row });
        queued.push(relay.transfer(&dest, &transient)?);
        drop(transient);
    }
    // Keep the results on the destination stream and let the relay retire
    // its own pinned buffers while the last transfers are still outstanding.
    drop(relay);
    source.ctx.check_err()?;
    dest.ctx.check_err()?;

    *site = "compare_destination";
    let (mut hidden_words, mut mixer_words) = (0, 0);
    for (actual, expected) in queued.iter().zip(&reference) {
        let ((hidden, mixer), (control_hidden, control_mixer)) = (actual.parts(), expected.parts());
        ensure!(dest.download(hidden)? == dest.download(control_hidden)?);
        hidden_words += hidden.len();
        match (mixer, control_mixer) {
            (Some(values), Some(control)) => {
                ensure!(
                    dest.download(values)?
                        .into_iter()
                        .map(f32::to_bits)
                        .eq(dest.download(control)?.into_iter().map(f32::to_bits))
                );
                mixer_words += values.len();
            }
            (None, None) => {}
            _ => anyhow::bail!("relay changed mixer presence"),
        }
    }
    Ok(json!({
        "passed": true, "peer_enabled_by_probe": false, "transfers": queued.len(),
        "chunks": chunks, "hidden_words": hidden_words, "mixer_words": mixer_words,
        "pinned_bytes": 2 * CHUNK,
    }))
}

#[test]
#[ignore = "requires two Meshify-admitted GPUs"]
fn queued_host_relay_matches_blocking_both_planes() -> Result<()> {
    let path = std::env::var_os("AMPWEAVE_HOST_RELAY_REPORT").context("report")?;
    let path = Path::new(&path);
    let fixture = path.parent().context("report directory")?.join("fixture");
    let mut site = "open_devices";
    let report = run(&fixture, &mut site).unwrap_or_else(|error| {
        json!({
            "passed": false, "failure_site": site,
            "driver_status": error.downcast_ref::<DriverError>().map(|e| e.0 as u32),
        })
    });
    let mut out = OpenOptions::new().write(true).create_new(true).open(path)?;
    serde_json::to_writer_pretty(&mut out, &report)?;
    writeln!(out)?;
    ensure!(report["passed"] == true, "host relay parity failed");
    Ok(())
}
