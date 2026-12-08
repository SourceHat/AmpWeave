use super::*;
use ampweave_core::{
    flash_next::DecoderLayout,
    qwen_hybrid::{LayerKind, TEXT},
};
use half::f16;
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, path::PathBuf};

fn probe() -> Result<Value> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    let dir = PathBuf::from(std::env::var_os("AMPWEAVE_FLASH_QSA_MODEL").context("model")?);
    let mut gpu = Gpu::open_ampweave(&uuid)?;
    let layout = DecoderLayout::read(&dir)?;
    let spec = layout.index;
    let archive = WeightArchive::open(&dir)?;
    let layer = layout
        .text
        .layer_types
        .iter()
        .position(|&kind| kind == LayerKind::FullAttention)
        .context("missing Flash Next attention layer")?;
    let indexer = Indexer::load(
        &gpu,
        &archive,
        &format!("{TEXT}.layers.{layer}.self_attn.indexer"),
        spec,
    )?;
    let cutoff = spec.group * spec.blocks;
    let capacity = (cutoff + 8 * spec.group).next_multiple_of(PAGE);
    let pages = PageTable::new(
        &gpu,
        &(0..(capacity / PAGE) as u32).rev().collect::<Vec<_>>(),
        capacity,
    )?;
    let full = (spec.heads + 1) * spec.width;
    let mut modes = Vec::new();
    for (fixed, packed) in [(false, false), (true, false), (true, true)] {
        gpu.set_stable_fp16_matmul(fixed);
        gpu.set_packed_fp16(packed)?;
        ensure!(gpu.use_packed_fp16 == packed);
        let mut w = indexer.workspace(&gpu, PAGE)?;
        let mut cache = [
            indexer.cache(&gpu, capacity, 1, 2)?,
            indexer.cache(&gpu, capacity, 1, 2)?,
        ];
        let (mut checked, mut scored) = (0, 0);
        let mut visit = |position: usize, rows: usize, attend: bool, seed: usize| -> Result<()> {
            // Verify packed row offsets as well as a span starting at row zero.
            let first = usize::from(rows < PAGE);
            let total = first + rows;
            let values = (0..total * spec.hidden)
                .map(|i| {
                    f16::from_f32((((i * 37 + position * 73 + seed) % 517) as f32 - 258.) / 517.)
                        .to_bits()
                })
                .collect::<Vec<_>>();
            let input = gpu.upload(&values)?;
            let span = Span {
                rows: first..total,
                position,
                slot: 0,
                reset: position == 0,
                pages: &pages,
            };
            let queries = attend && indexer.needs_queries(position + rows);
            indexer.project(&gpu, &mut w, &input, total)?;
            let original = w.inspect_projection(&gpu)?;
            ensure!(w.stride == full);
            indexer.append(&gpu, &mut w, &mut cache[0], &span)?;
            let selection = if attend {
                Some(
                    indexer
                        .select(&gpu, &mut w, &cache[0], &span, 0..rows.min(SLAB), None)?
                        .inspect_pools(&gpu)?,
                )
            } else {
                None
            };

            indexer.project_for(&gpu, &mut w, &input, total, queries)?;
            ensure!(w.stride == if fixed && !queries { spec.width } else { full });
            let next = w.inspect_projection(&gpu)?;
            for (a, b) in original.chunks_exact(full).zip(next.chunks_exact(w.stride)) {
                ensure!(
                    a[full - spec.width..] == b[w.stride - spec.width..],
                    "different raw keys"
                );
            }
            checked += total * spec.width;
            indexer.append(&gpu, &mut w, &mut cache[1], &span)?;
            if let Some(expected) = selection {
                let picked = indexer
                    .select(&gpu, &mut w, &cache[1], &span, 0..rows.min(SLAB), None)?
                    .inspect_pools(&gpu)?;
                ensure!(expected == picked, "different selected pools");
                scored += picked.iter().map(Vec::len).sum::<usize>();
            }
            Ok(())
        };
        let mut position = 0;
        for width in [1, 2, 6, 17, 33] {
            visit(position, width, true, 17)?;
            position += width;
        }
        while position < cutoff {
            let width = PAGE.min(cutoff - position);
            visit(position, width, true, 31)?;
            position += width;
        }
        visit(cutoff, spec.group - 1, true, 41)?;
        visit(cutoff + spec.group - 1, 1, true, 43)?;
        // Teach beyond the cutoff without a query, then overwrite the last
        // speculative row before selecting from the committed cache again.
        visit(cutoff + spec.group, 3, false, 57)?;
        visit(cutoff + spec.group + 2, 2, true, 67)?;
        ensure!(
            gpu.download(&cache[0].pool)? == gpu.download(&cache[1].pool)?,
            "different pooled key cache"
        );
        ensure!(
            gpu.download(&cache[0].ring)? == gpu.download(&cache[1].ring)?,
            "different raw key ring"
        );
        modes.push(json!({"fixed":fixed,"packed":packed,"raw_words":checked,"pooled_words":cache[1].pool.len(),"ring_words":cache[1].ring.len(),"selected_ids":scored}));
    }
    Ok(
        json!({"passed":true,"layer":layer,"cutoff_tokens":cutoff,"group":spec.group,"query_heads":spec.heads,"modes":modes}),
    )
}

#[test]
#[ignore = "requires one admitted GPU and the original Flash Next index projection"]
fn key_projection_and_rewind_match_full_qk() -> Result<()> {
    let result = probe().unwrap_or_else(|error| {
        json!({
            "passed":false,
            "failure_site":error.to_string(),
            "driver_status":error.downcast_ref::<cudarc::driver::DriverError>().map(|e|e.0 as u32),
        })
    });
    let report = std::env::var_os("AMPWEAVE_FLASH_QSA_REPORT").context("report path")?;
    let mut out = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(report)?;
    serde_json::to_writer_pretty(&mut out, &result)?;
    writeln!(out)?;
    ensure!(
        result["passed"] == true,
        "Flash Next key projection comparison failed"
    );
    Ok(())
}
