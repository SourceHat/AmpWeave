use super::*;
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, path::PathBuf};

fn probe(site: &mut &'static str) -> Result<Value> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    let input = PathBuf::from(std::env::var_os("AMPWEAVE_WEIGHT_RUN_MODEL").context("checkpoint")?);
    let spec = DeepSeekExperts::open(&input)?;
    let archive = WeightArchive::open(&input)?;
    let g = Gpu::open_ampweave(&uuid)?;
    let sampled = 12;
    let prefix = "layers.0.ffn";
    let scope = g.staging_scope();
    *site = "upload_banks";
    let banks = RoutedMlp::banks(
        &g,
        &archive,
        prefix,
        DEEPSEEK_KEYS,
        (sampled, spec.hidden, spec.intermediate),
    )?;
    scope.finish()?;
    *site = "check_banks";
    let mut checked = 0;
    for (bank, projection) in banks.iter().zip(DEEPSEEK_KEYS) {
        for (suffix, data) in [
            ("trellis", &bank.packed),
            ("suh", &bank.input_scale),
            ("svh", &bank.output_scale),
        ] {
            let actual = g.download(data)?;
            let words = actual.len() / sampled;
            for (expert, received) in actual.chunks_exact(words).enumerate() {
                let name = format!("{prefix}.experts.{expert}.{projection}.{suffix}");
                ensure!(received == archive.read_u16(&name)?);
            }
            checked += actual.len();
        }
    }
    *site = "check_failed_scatter";
    let mut dst = g.zeros::<u8>(1024)?;
    let mut other = g.zeros::<u8>(1024)?;
    let mut stager = Stager::new(&g)?;
    let first = [79u8; 1024];
    let err = stager.read_block(&mut &first[..], first.len(), |block| {
        block.copy(0, &mut dst.slice_mut(..))?;
        block.copy(1, &mut other.slice_mut(..))
    });
    ensure!(err.is_err());
    let second = [139u8; 1024];
    stager.fill(&mut other.slice_mut(..), &mut &second[..], |_| Ok(()))?;
    drop(stager);
    ensure!(g.download(&dst)? == first && g.download(&other)? == second);

    Ok(
        json!({"passed":true,"experts":sampled,"checked_words":checked,"failed_scatter_drained":true}),
    )
}

#[test]
#[ignore = "requires one Meshify-admitted GPU and an installed DeepSeek EXL3 checkpoint"]
fn coalesced_bank_reads_keep_packed_weights_and_scales_exact() -> Result<()> {
    let mut site = "open_fixture";
    let result = probe(&mut site).unwrap_or_else(|error| json!({
        "passed": false, "failure_site": site,
        "driver_status": error.downcast_ref::<cudarc::driver::DriverError>().map(|e| e.0 as u32),
    }));
    let path = std::env::var_os("AMPWEAVE_WEIGHT_RUN_REPORT").context("report path")?;
    let mut out = OpenOptions::new().create_new(true).write(true).open(path)?;
    serde_json::to_writer_pretty(&mut out, &result)?;
    writeln!(out)?;
    ensure!(
        result["passed"] == true,
        "coalesced expert load parity failed"
    );
    Ok(())
}
