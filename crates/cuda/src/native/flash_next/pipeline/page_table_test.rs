use super::*;
use crate::native::inkling_q8::{AttentionScratch, Q8};
use half::f16;
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, path::PathBuf};

fn probe() -> Result<Value> {
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    let dir = PathBuf::from(std::env::var_os("AMPWEAVE_FLASH_PAGE_MODEL").context("model")?);
    let layout = DecoderLayout::read(&dir)?;
    let spec = layout.index;
    let start = (spec.group * spec.blocks).next_multiple_of(PAGE) + PAGE;
    let n = start / PAGE as usize;
    let pool = (n + 3) * PAGE;
    let limits = Limits {
        context: start + PAGE,
        pool,
        rows: PAGE,
        slots: 2,
        rewind: 2,
        cache_encoding: Encoding::Rotated,
        partitioned_projections: false,
        vision: false,
        draft: None,
        vram_limit_bytes: None,
        reserve_bytes: 0,
        workspace_bytes: 0,
    };
    let (qh, kvh, d) = (
        layout.text.num_attention_heads,
        layout.text.num_key_value_heads,
        layout.text.head_dim,
    );
    let mut gpu = Gpu::open_ampweave(&uuid)?;
    gpu.set_stable_fp16_matmul(true);
    let archive = WeightArchive::open(&dir)?;
    let layer = layout
        .text
        .layer_types
        .iter()
        .position(|&kind| kind == LayerKind::FullAttention)
        .context("index layer")?;
    let indexer = super::super::qsa::Indexer::load(
        &gpu,
        &archive,
        &format!("{TEXT}.layers.{layer}.self_attn.indexer"),
        spec,
    )?;
    let mut w = indexer.workspace(&gpu, PAGE)?;
    let mut s = AttentionScratch::with_head_dim(&gpu, qh, kvh, d, PAGE)?;
    let mut indices = [
        indexer.cache(&gpu, pool, limits.slots, limits.rewind)?,
        indexer.cache(&gpu, pool, limits.slots, limits.rewind)?,
    ];
    let mut caches = [
        Q8::with_encoding(&gpu, kvh, d, pool, limits.cache_encoding)?,
        Q8::with_encoding(&gpu, kvh, d, pool, limits.cache_encoding)?,
    ];
    let prefix = (0..n as u32).rev();
    let own = prefix.clone().chain([n as u32]).collect::<PageIds>();
    let fork = prefix.clone().chain([n as u32 + 1]).collect::<PageIds>();
    let reused = prefix.chain([n as u32 + 2]).collect::<PageIds>();
    let mut tables = RankPages::new(&gpu, limits)?;
    let mut checked = (0, 0, 0);

    let mut visit = |position, slot, ids: PageIds, rows, reset, score, salt| -> Result<()> {
        let segment = Segment {
            preceding: &[],
            tokens: &[1; PAGE][..rows],
            position,
            slot,
            pages: ids,
            reset,
            score,
        };
        let jobs = [segment];
        let packed = Packed::new(limits, &jobs, None)?;
        let resident = tables.stage(&gpu, &jobs)?;
        let next = tables.stage(&gpu, &jobs)?;
        ensure!(Rc::ptr_eq(&resident[0], &next[0]));
        ensure!(gpu.download_view(&resident[0].device_view())? == jobs[0].pages.as_slice());
        checked.0 += jobs[0].pages.len();
        let fresh = [Rc::new(PageTable::new(&gpu, &jobs[0].pages, pool)?)];
        let make = |width, salt| {
            let src = (0..rows * width)
                .map(|i| {
                    let x = ((i * 73 + position * 57 + salt) % 917) as f32;
                    f16::from_f32((x - 458.) / 917.).to_bits()
                })
                .collect::<Vec<_>>();
            gpu.upload(&src)
        };
        indexer.project(&gpu, &mut w, &make(spec.hidden, salt)?, rows)?;
        let (k, v) = (make(kvh * d, salt + 17)?, make(kvh * d, salt + 31)?);
        let mut compared = Vec::new();
        for (arm, pages) in [&fresh[..], &resident[..]].into_iter().enumerate() {
            let batch = spans(&jobs, &packed, pages);
            let span = &batch[0];
            indexer.append(&gpu, &mut w, &mut indices[arm], span)?;
            s.append_paged(
                &gpu,
                &mut caches[arm],
                &k,
                &v,
                0..rows,
                position,
                span.pages,
            )?;
            if score {
                let q = make(qh * d, salt + 47)?;
                let mut y = gpu.zeros(rows * qh * d)?;
                let selected = indexer.select(&gpu, &mut w, &indices[arm], span, 0..rows, None)?;
                s.attend_selected(
                    &gpu,
                    &mut caches[arm],
                    &q,
                    &mut y,
                    qh,
                    &selected,
                    None,
                    None,
                )?;
                let picks = selected.inspect_pools(&gpu)?;
                ensure!(picks.iter().all(|p| p.len() == spec.blocks));
                compared.push((picks, gpu.download(&y)?));
            }
        }
        if score {
            ensure!(compared[0] == compared[1] && compared[0].1.iter().any(|&x| x != 0));
            checked.1 += compared[0].0.iter().map(Vec::len).sum::<usize>();
            checked.2 += compared[0].1.len();
        }
        Ok(())
    };
    for pos in (0..start).step_by(PAGE) {
        visit(
            pos,
            0,
            own.prefix(pos / PAGE + 1).unwrap(),
            PAGE,
            pos == 0,
            false,
            1,
        )?;
    }
    visit(start, 0, own.clone(), 3, false, true, 7)?;
    visit(start + 1, 0, own, 2, false, true, 13)?;
    visit(start, 1, fork, 4, true, true, 23)?;
    visit(start, 0, reused, 4, true, true, 37)?;
    Ok(json!({
        "passed": true, "page_ids_checked": checked.0,
        "pool_ids_checked": checked.1, "attention_words_checked": checked.2,
        "prefix_tokens": start, "rewind_tokens": 2, "slots": limits.slots,
    }))
}

#[test]
#[ignore = "requires one Meshify-admitted GPU and the installed Flash Next QSA indexer"]
fn qsa_uses_the_same_pages_after_growth_rewind_and_restore() -> Result<()> {
    let result = probe().unwrap_or_else(|error| json!({
        "passed": false,
        "driver_status": error.downcast_ref::<cudarc::driver::DriverError>().map(|e| e.0 as u32),
        "native_status": error.chain().find_map(|cause| cause.to_string()
            .rsplit_once(" returned native status ")?.1.parse::<i32>().ok()),
    }));
    let report = std::env::var_os("AMPWEAVE_FLASH_PAGE_REPORT").context("report")?;
    let mut out = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(report)?;
    serde_json::to_writer_pretty(&mut out, &result)?;
    writeln!(out)?;
    ensure!(
        result["passed"] == true,
        "Flash Next page table parity failed"
    );
    Ok(())
}
