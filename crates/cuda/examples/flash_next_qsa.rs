//! In-memory QSA evidence with real indexer weights and generated KV states.
use ampweave_core::{ampweave::PAGE, flash_next::IndexLayout, model::WeightArchive};
use ampweave_cuda::native::{
    Gpu,
    flash_next::qsa::{Indexer, Span},
    inkling_q8::{AttentionScratch, Encoding, PageTable, Q8},
};
use anyhow::{Context, Result, ensure};
use half::{bf16, f16};
use serde_json::Value;
use std::{
    env,
    fs::File,
    io::{self, Write},
    path::Path,
    time::Instant,
};

fn sample(position: usize, col: usize, seed: u32) -> f32 {
    let bits =
        (position as u32).wrapping_mul(0xa511_e9b3) ^ (col as u32).wrapping_mul(0x63d8_3595) ^ seed;
    let bits = (bits ^ (bits >> 16)).wrapping_mul(0x7feb_352d);
    let bits = (bits ^ (bits >> 15)).wrapping_mul(0x846c_a68b);
    ((bits ^ (bits >> 16)) as u8 as i32 - 128) as f32 / 96.
}

fn words<W: Write>(out: &mut W, values: &[u16]) -> Result<()> {
    for &x in values {
        out.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

fn main() -> Result<()> {
    const END: usize = 16_395;
    const REWIND: usize = 2;
    const REPLAY: usize = 9;
    let arg = env::args_os()
        .nth(1)
        .context("expected Flash Next checkpoint")?;
    let dir = Path::new(&arg);
    let spec = IndexLayout::read(dir)?;
    let cfg: Value = serde_json::from_reader(File::open(dir.join("config.json"))?)?;
    let cfg = &cfg["text_config"];
    let read = |key| -> Result<usize> {
        Ok(cfg[key]
            .as_u64()
            .context("missing QSA probe dimension")?
            .try_into()?)
    };
    let qh = read("num_attention_heads")?;
    let kvh = read("num_key_value_heads")?;
    let d = read("head_dim")?;
    ensure!(
        d == 256 && spec.group == 4 && spec.blocks == 512 && kvh == 2 && qh == 24,
        "unexpected Flash Next QSA probe checkpoint"
    );
    let uuid = env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(
        uuid.starts_with("GPU-") && !uuid.contains(','),
        "expected one GPU UUID"
    );
    let gpu = Gpu::open_ampweave(&uuid)?;
    let archive = WeightArchive::open(dir)?;
    let indexer = Indexer::load(
        &gpu,
        &archive,
        "model.language_model.layers.3.self_attn.indexer",
        spec,
    )?;
    let pages_n = (END + REPLAY).div_ceil(PAGE);
    let capacity = (pages_n + 1) * PAGE;
    let ids = (1..=pages_n as u32).rev().collect::<Vec<_>>();
    let pages = PageTable::new(&gpu, &ids, capacity)?;
    let mut index_cache = indexer.cache(&gpu, capacity, 2, REWIND)?;
    let rotated = env::args_os().any(|v| v == "--rotated-q8");
    let encoding = if rotated {
        Encoding::Rotated
    } else {
        Encoding::Direct
    };
    let mut cache = Q8::with_encoding(&gpu, kvh, d, capacity, encoding)?;
    let mut attention = AttentionScratch::with_head_dim(&gpu, qh, kvh, d, 512)?;
    let mut w = indexer.workspace(&gpu, 512)?;
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    writeln!(
        stdout,
        "{} {} {} {} {} {}",
        END,
        REWIND,
        REPLAY,
        spec.heads,
        spec.width,
        index_cache.bytes()
    )?;

    let mut phases = Vec::new();
    let mut pos = 0;
    for (base, len) in [(0, 7), (2044, 16), (16379, 16)] {
        while pos < base {
            let count = (base - pos).min(509);
            phases.push((pos, count, 0, pos == 0, false, false));
            pos += count;
        }
        phases.push((base, len, 0, base == 0, true, false));
        pos = base + len;
    }
    ensure!(pos == END, "invalid QSA probe phases");
    phases.push((END - REWIND, REPLAY, 0, false, true, true));
    // Fork at a full page, preserving its physical IDs and giving the new
    // request a different writable page and no raw-key history.
    let restore_base = END / PAGE * PAGE;
    let mut fork_ids = ids[..restore_base / PAGE].to_vec();
    fork_ids.push(0);
    let fork = PageTable::new(&gpu, &fork_ids, capacity)?;
    phases.push((restore_base, REPLAY, 1, true, true, true));

    let make = |range: std::ops::Range<usize>, width, seed| {
        range.flat_map(move |p| (0..width).map(move |c| sample(p, c, seed)))
    };
    for (base, rows, slot, reset, examine, replay) in phases {
        let range = base..base + rows;
        let change = if replay { 0x1733_9e6d } else { 0 };
        let x = make(range.clone(), spec.hidden, 15 ^ change)
            .map(|v| f16::from_f32(v).to_bits())
            .collect::<Vec<_>>();
        indexer.project(&gpu, &mut w, &gpu.upload(&x)?, rows)?;
        let span = Span {
            rows: 0..rows,
            position: base,
            slot,
            reset,
            pages: if slot == 0 { &pages } else { &fork },
        };
        indexer.append(&gpu, &mut w, &mut index_cache, &span)?;
        let dense = |width, seed| {
            gpu.upload(
                &make(range.clone(), width, seed)
                    .map(|v| {
                        if rotated {
                            f16::from_f32(v).to_bits()
                        } else {
                            bf16::from_f32(v).to_bits()
                        }
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let (k, v) = (dense(kvh * d, 83 ^ change)?, dense(kvh * d, 245 ^ change)?);
        attention.append_paged(&gpu, &mut cache, &k, &v, 0..rows, base, span.pages)?;
        writeln!(
            stdout,
            "{base} {rows} {slot} {} {}",
            i32::from(examine),
            i32::from(replay)
        )?;
        words(&mut stdout, &w.inspect_projection(&gpu)?)?;
        if examine {
            let query = dense(qh * d, 1835 ^ change)?;
            let mut out = gpu.zeros(rows * qh * d)?;
            let start = Instant::now();
            let selection = indexer.select(&gpu, &mut w, &index_cache, &span, 0..rows, None)?;
            attention.attend_selected_pools(&gpu, &mut cache, &query, &mut out, qh, &selection)?;
            gpu.synchronize()?;
            writeln!(stdout, "{:.6}", start.elapsed().as_secs_f64() * 1e3)?;
            for ids in selection.inspect_pools(&gpu)? {
                stdout.write_all(&u32::try_from(ids.len())?.to_le_bytes())?;
                for id in ids {
                    stdout.write_all(&id.to_le_bytes())?;
                }
            }
            words(&mut stdout, &gpu.download(&out)?)?;
        }
    }
    Ok(())
}
