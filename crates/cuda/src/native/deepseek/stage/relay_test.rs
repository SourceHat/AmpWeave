use super::*;
use crate::native::deepseek::host_relay::HostRelay;
use ampweave_core::deepseek::{Fp8IndexPages, Fp8MlaPages};
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, path::Path};

fn exercise(model: &Path, site: &mut &'static str) -> Result<Value> {
    let visible = std::env::var("CUDA_VISIBLE_DEVICES")?;
    let (from, to) = visible.split_once(',').context("two admitted UUIDs")?;
    ensure!(from.starts_with("GPU-") && to.starts_with("GPU-") && !to.contains(','));
    let (source, dest) = (Gpu::open_ampweave(from)?, Gpu::open_ampweave(to)?);
    *site = "transport_binding";
    let model_layout = AttentionLayout::open(model)?;
    let residual_layout = ResidualLayout::open(model)?;
    let stages = [0..10, 10..21, 21..32, 32..40]
        .into_iter()
        .map(|range| Ok((range.clone(), model_layout.dependencies(range)?)))
        .collect::<Result<Vec<_>>>()?;
    ensure!(stages[3].1.remote_candidates == Some(20));
    let relay = HostRelay::available(&source, &dest)?.context("portable pinned relay")?;
    let mut relays = HostRelays::from([((1, 3), relay)]);
    let links = Links::new([
        ((1, 2), ampweave_core::transport::Route::Host),
        ((1, 3), ampweave_core::transport::Route::HostFallback),
    ]);
    let mut transport = LinkTransport::Routed(&links, &mut relays);
    ensure!(matches!(
        transport.receive(&stages, 20, 2)?,
        mirror::Receive::Routed(_, None)
    ));
    let mut path = transport.receive(&stages, 20, 3)?;
    let mirror::Receive::Routed(_, Some(residual_relay)) = &mut path else {
        anyhow::bail!("skip rank did not select the queued host relay");
    };
    let hidden = (0..79 * residual_layout.stream_width())
        .map(|i| (i as u16).wrapping_mul(17).wrapping_add(11))
        .collect::<Vec<_>>();
    let residual = ResidualBatch::new(residual_layout, 79, source.upload(&hidden)?, None)?;
    let received = residual_relay.transfer(&dest, &residual)?;
    drop(residual);

    *site = "publish_typed_payload";
    let mut moved_words = 0;
    let mut moved = Vec::new();
    for (seed, words) in [1280 * 512, 1280 * 512, 1280 * 2048, 4 * 512]
        .into_iter()
        .enumerate()
    {
        let values = (0..words)
            .map(|i| {
                (i as i32)
                    .wrapping_mul(0x5b82_70a1)
                    .wrapping_add(73 * seed as i32)
            })
            .collect::<Vec<_>>();
        let data = source.upload(&values)?;
        let wire = mirror::Payload::capture(&source, &data, true)?;
        drop(data);
        let actual = wire.import(&dest, &mut path)?;
        let fallback = if seed == 3 {
            Some(wire.import(&dest, &mut mirror::Receive::Host(None))?)
        } else {
            None
        };
        drop(wire);
        moved.push((actual, fallback, values));
        moved_words += words;
    }

    *site = "publish_cache_rows";
    let mut remapped = Vec::new();
    let mut rows_checked = 0;
    for (geo, bytes) in [
        {
            let p = Fp8MlaPages::new(8, 256)?;
            (mirror::Geometry::latent(p), p.bytes())
        },
        {
            let p = Fp8IndexPages::new(8, 256)?;
            (mirror::Geometry::index(p), p.bytes())
        },
    ] {
        let slots = (0..2048).filter(|n| n % 5 <= 2).collect::<Vec<_>>();
        let host = (0..bytes).map(|i| (i % 251) as u8).collect::<Vec<_>>();
        let initial = vec![0xab; bytes];
        let mut before = dest.upload(&initial)?;
        let mut after = dest.upload(&initial)?;
        let data = source.upload(&host)?;
        let blocking = geo.export(&source, &data, &slots, false)?;
        let queued = geo.export(&source, &data, &slots, true)?;
        geo.import(
            &dest,
            &mut before,
            &slots,
            &blocking,
            &mut mirror::Receive::Host(None),
        )?;
        geo.import(&dest, &mut after, &slots, &queued, &mut path)?;
        drop(queued);
        remapped.push((before, after));
        rows_checked += slots.len();
    }
    drop(relays);

    *site = "compare_destinations";
    ensure!(dest.download(received.parts().0)? == hidden);
    let mut cache_bytes = 0;
    for (old, new) in remapped {
        ensure!(dest.download(&old)? == dest.download(&new)?);
        cache_bytes += old.len();
    }
    for (queued, fallback, expected) in moved {
        ensure!(dest.download(&queued)? == expected);
        if let Some(plain) = fallback {
            ensure!(dest.download(&plain)? == expected);
        }
    }
    source.ctx.check_err()?;
    dest.ctx.check_err()?;
    Ok(json!({
        "passed":true, "residual_words":hidden.len(), "selection_candidate_words":moved_words,
        "checked_cache_bytes":cache_bytes, "mirrored_rows":rows_checked,
        "skip_rank_tested":true, "pageable_fallback_tested":true
    }))
}

#[test]
#[ignore = "requires two Meshify-admitted GPUs"]
fn queued_stage_payloads_match_blocking_host_transport() -> Result<()> {
    let mut site = "open_devices";
    let root = std::env::var_os("AMPWEAVE_STAGE_RELAY_MODEL").context("model")?;
    let result = exercise(Path::new(&root), &mut site).unwrap_or_else(|e| {
        json!({
            "passed":false,"failure_site":site,
            "driver_status":e.downcast_ref::<cudarc::driver::DriverError>().map(|d| d.0 as u32),
        })
    });
    let path = std::env::var_os("AMPWEAVE_STAGE_RELAY_REPORT").context("report")?;
    let mut out = OpenOptions::new().create_new(true).write(true).open(path)?;
    serde_json::to_writer_pretty(&mut out, &result)?;
    writeln!(out)?;
    ensure!(
        result["passed"] == true,
        "queued stage payload parity failed"
    );
    Ok(())
}
