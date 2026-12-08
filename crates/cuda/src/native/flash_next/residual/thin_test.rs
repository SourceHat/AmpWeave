use super::*;
use ampweave_core::{
    flash_next::{DecoderLayout, open_draft_mixer},
    qwen_hybrid::TEXT,
};
use half::f16;
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, path::Path};

#[derive(Clone, Copy)]
enum Trial {
    Thin,
    Fused,
}

fn compare(gpu: &mut Gpu, mixer: &Mixer, trial: Trial) -> Result<Value> {
    let shape = mixer.shape;
    let sizes = match trial {
        Trial::Thin => &[1, 2, 6, 8, 9, 16, 17][..],
        Trial::Fused => &[1, 2, 6, 16, 17, 31, 32, 33, 128][..],
    };
    let mut work = mixer.workspace(gpu, *sizes.last().unwrap())?;
    let mut cases = Vec::new();
    for &rows in sizes {
        let input = (0..rows * shape.width())
            .map(|i| ((i * 37 + i / shape.hidden * 17) % 193) as f32 / 128. - 0.75)
            .collect::<Vec<_>>();
        let residual = (0..rows * shape.hidden)
            .map(|i| (i % 83) as f32 / 256. - 0.125)
            .collect::<Vec<_>>();
        let update = gpu.upload(&residual)?;
        let mut run = |candidate| -> Result<_> {
            gpu.use_fp16_thin = candidate && matches!(trial, Trial::Thin);
            let fused = matches!(trial, Trial::Fused);
            gpu.fuse_flash_next_residual = candidate && fused;
            if fused {
                gpu.stream.memset_zeros(&mut work.logits)?;
            }
            let mut streams = gpu.upload(&input)?;
            let mut mixed = gpu.zeros(rows * shape.hidden)?;
            let injected =
                if let Some(gate) = mixer.mix(gpu, &mut work, &streams, &mut mixed, rows)? {
                    let words = gpu.download_view(&gate.gate.slice(..rows * shape.streams))?;
                    gate.add(gpu, &mut streams, &update)?;
                    words.into_iter().map(f32::to_bits).collect::<Vec<_>>()
                } else {
                    Vec::new()
                };
            if fused {
                let staged = gpu.download_view(&work.logits.slice(..rows * shape.width()))?;
                ensure!(
                    staged.iter().any(|&word| word != 0.) != candidate,
                    "Flash Next fused residual projection touched its dense scratch"
                );
            }
            Ok((
                gpu.download(&mixed)?,
                gpu.download_view(&work.dots.slice(..rows * shape.down_rows()))?
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
                injected,
                gpu.download(&streams)?
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
            ))
        };
        let reference = run(false)?;
        let candidate = run(true)?;
        ensure!(
            reference == candidate,
            "Flash Next residual projection changed values"
        );
        ensure!(
            candidate.0.iter().all(|&x| f16::from_bits(x).is_finite())
                && candidate.0.iter().any(|&x| x & 0x7fff != 0)
        );
        cases.push(json!({
            "rows":rows, "fp16_words":candidate.0.len(),
            "fp32_words":candidate.1.len()+candidate.2.len()+candidate.3.len(),
        }));
    }
    Ok(
        json!({"input_columns":shape.width(),"projection_columns":shape.down_rows(),
        "inject":shape.inject,"cases":cases}),
    )
}

#[test]
#[ignore = "requires one Meshify-admitted GPU and original Flash Next mixer weights"]
fn narrow_runtime_matches_prefetched_original_mixers() -> Result<()> {
    original_mixers(Trial::Thin)
}

#[test]
#[ignore = "requires one Meshify-admitted GPU and original Flash Next mixer weights"]
fn fused_residual_matches_original_mixers_without_dense_scratch() -> Result<()> {
    original_mixers(Trial::Fused)
}

fn original_mixers(trial: Trial) -> Result<()> {
    let mut site = "open_device";
    let report = (|| -> Result<_> {
        let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
        ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
        let mut gpu = Gpu::open_ampweave(&uuid)?;
        gpu.set_stable_fp16_matmul(true);
        gpu.use_fp16_prefetch = true;
        site = "open_checkpoint";
        let dir = std::env::var_os("AMPWEAVE_FLASH_THIN_MODEL").context("model")?;
        let dir = Path::new(&dir);
        let layout = DecoderLayout::read(dir)?;
        let archive = WeightArchive::open(dir)?;
        let draft = open_draft_mixer(dir)?;
        let shape = (layout.text.hidden_size, layout.streams, layout.text.rms_norm_eps);
        let mixers = [
            (&archive, format!("{TEXT}.layers.0.attn_hyper_connection"), true),
            (&archive, format!("{TEXT}.layers.{}.mlp_hyper_connection", layout.text.num_hidden_layers - 1), true),
            (&archive, format!("{TEXT}.hyper_connection_mixer"), false),
            (&draft, "mtp.hyper_connection_mixer".to_string(), false),
        ];
        let mut cases = Vec::new();
        for (archive, prefix, inject) in mixers {
            site = "load_original_mixer";
            let mixer = Mixer::load(&gpu, archive, &prefix, shape, inject)?;
            site = "compare_original_mixer";
            cases.push(compare(&mut gpu, &mixer, trial)?);
        }
        Ok(json!({"passed":true,"mixers":cases}))
    })().unwrap_or_else(|error| json!({
        "passed":false,"failure_site":site,
        "native_status":error.chain().find_map(|c| c.to_string().rsplit_once(" returned native status ")?.1.parse::<i32>().ok()),
        "driver_status":error.downcast_ref::<cudarc::driver::DriverError>().map(|e| e.0 as u32),
    }));
    let path = std::env::var_os("AMPWEAVE_FLASH_THIN_REPORT").context("report path")?;
    let mut out = OpenOptions::new().create_new(true).write(true).open(path)?;
    serde_json::to_writer_pretty(&mut out, &report)?;
    writeln!(out)?;
    ensure!(
        report["passed"] == true,
        "Flash Next residual parity failed"
    );
    Ok(())
}
