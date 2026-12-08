use ampweave_core::deepseek::{Fp8MlaPages, Rotary};
use ampweave_cuda::native::{
    Gpu,
    deepseek::{CacheWrite, LatentPages},
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::json;
use std::{io, path::PathBuf};

#[derive(Deserialize)]
struct Fixture {
    ratio: usize,
    pages: usize,
    page_rows: usize,
    latent: Vec<u16>,
    slots: Vec<Option<usize>>,
    positions: Vec<usize>,
    gather: Vec<usize>,
}

fn main() -> Result<()> {
    let root = PathBuf::from(std::env::args_os().nth(1).context("DeepSeek model dir")?);
    let rotary = Rotary::open(&root)?;
    let gpu = Gpu::open_ampweave(&std::env::var("CUDA_VISIBLE_DEVICES")?)?;
    let fixtures: Vec<Fixture> = serde_json::from_reader(io::stdin().lock())?;
    let mut results = Vec::new();
    for f in fixtures {
        ensure!(
            f.ratio <= 2 && f.slots.len() == f.positions.len(),
            "bad fixture"
        );
        let layout = Fp8MlaPages::new(f.pages, f.page_rows)?;
        let mut cache = LatentPages::new(&gpu, layout, &rotary, f.ratio > 0)?;
        let stride = f.ratio.max(1);
        let writes = f
            .slots
            .iter()
            .zip(f.positions)
            .map(|(&slot, position)| {
                slot.filter(|_| (position + 1).is_multiple_of(stride))
                    .map(|slot| CacheWrite {
                        slot,
                        position: position / stride * stride,
                    })
            })
            .collect::<Vec<_>>();
        let latent = gpu.upload(&f.latent)?;
        cache.insert(&gpu, &latent, &writes)?;
        let before = gpu.download(cache.bytes())?;
        let skipped = vec![None; writes.len()];
        cache.insert(&gpu, &latent, &skipped)?;
        let first = writes
            .iter()
            .flatten()
            .next()
            .copied()
            .context("missing fixture write")?;
        let mut invalid = skipped;
        invalid[0] = Some(first);
        invalid[1] = Some(first);
        ensure!(
            cache.insert(&gpu, &latent, &invalid).is_err(),
            "accepted duplicate writes"
        );
        ensure!(
            cache.gather(&gpu, &[layout.slots()]).is_err(),
            "accepted invalid gather"
        );
        ensure!(
            before == gpu.download(cache.bytes())?,
            "skipped or rejected writes changed the page"
        );
        let gathered = gpu.download(&cache.gather(&gpu, &f.gather)?)?;
        ensure!(
            gathered == gpu.download(&cache.gather(&gpu, &f.gather)?)?,
            "repeat gather changed the rows"
        );
        results.push(json!({"page_bytes": layout.page_bytes(), "bytes": before,
                            "gathered": gathered, "skip_and_repeat_exact": true}));
    }
    serde_json::to_writer(io::stdout().lock(), &results)?;
    Ok(())
}
