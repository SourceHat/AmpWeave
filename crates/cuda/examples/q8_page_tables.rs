//! Exercise resident page tables on the native Q8 attention path without model weights.
use ampweave_core::{ampweave::PAGE, scheduler::PageIds};
use ampweave_cuda::native::{
    Gpu,
    inkling_q8::{AttentionScratch, PageTable, Q8, ResidentPageTable},
};
use anyhow::{Result, ensure};
use cudarc::driver::DriverError;
use half::bf16;
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, rc::Rc};

const POOL: usize = PAGE * 8;
const MAX_PAGES: usize = 4;
const DIM: usize = 256;
const Q_HEADS: usize = 24;
const KV_HEADS: usize = 4;
const SEED_ROWS: usize = 32;
const START: usize = 2 * PAGE - 1;
const CHECK_ROWS: usize = 4;

fn check_table(gpu: &Gpu, table: &PageTable, ids: &[u32]) -> Result<()> {
    ensure!(gpu.download_view(&table.device_view())? == ids);
    Ok(())
}

fn check_reuse(gpu: &Gpu) -> Result<usize> {
    let mut slot = ResidentPageTable::new(gpu, MAX_PAGES, POOL)?;
    let initial: PageIds = vec![5, 1].into();
    let first = slot.stage(gpu, &initial)?;
    let owner = Rc::as_ptr(&first);
    let same = slot.stage(gpu, &initial)?;
    let equal_input: PageIds = initial.to_vec().into();
    let equal = slot.stage(gpu, &equal_input)?;
    ensure!(Rc::ptr_eq(&first, &same) && Rc::ptr_eq(&first, &equal));

    let grown: PageIds = vec![5, 1, 7].into();
    let coexist = slot.stage(gpu, &grown)?;
    ensure!(!Rc::ptr_eq(&first, &coexist));
    check_table(gpu, &coexist, &grown)?;
    check_table(gpu, &first, &initial)?;
    drop((first, same, equal, coexist));

    let same_buffer = slot.stage(gpu, &grown)?;
    ensure!(Rc::as_ptr(&same_buffer) == owner);
    check_table(gpu, &same_buffer, &grown)?;
    drop(same_buffer);
    ensure!(slot.stage(gpu, &vec![5, 1, 8].into()).is_err());
    let retained = slot.stage(gpu, &grown)?;
    ensure!(Rc::as_ptr(&retained) == owner);
    check_table(gpu, &retained, &grown)?;
    drop(retained);

    let shorter: PageIds = vec![5, 6].into();
    let reassigned = slot.stage(gpu, &shorter)?;
    ensure!(Rc::as_ptr(&reassigned) == owner);
    check_table(gpu, &reassigned, &shorter)?;
    drop(reassigned);
    let regrown: PageIds = vec![5, 6, 3].into();
    let appended = slot.stage(gpu, &regrown)?;
    ensure!(Rc::as_ptr(&appended) == owner);
    check_table(gpu, &appended, &regrown)?;
    Ok(16)
}

fn input(words: usize, salt: usize) -> Vec<u16> {
    (0..words)
        .map(|i| {
            let x = ((i * 371 + salt) % 197) as f32;
            bf16::from_f32((x - 98.) / 128.).to_bits()
        })
        .collect()
}

fn attention(
    gpu: &Gpu,
    slot: &mut ResidentPageTable,
    ids: [u32; 3],
    salt: usize,
    phase: &mut &'static str,
) -> Result<usize> {
    *phase = "allocate_q8_reference";
    let mut previous = Q8::with_head_dim(gpu, KV_HEADS, DIM, POOL)?;
    *phase = "allocate_q8_candidate";
    let mut candidate = Q8::with_head_dim(gpu, KV_HEADS, DIM, POOL)?;
    *phase = "allocate_attention_scratch";
    let mut scratch = AttentionScratch::with_head_dim(gpu, Q_HEADS, KV_HEADS, DIM, SEED_ROWS)?;
    *phase = "upload_attention_query";
    let query = gpu.upload(&input(CHECK_ROWS * Q_HEADS * DIM, salt))?;
    *phase = "upload_attention_key";
    let key = gpu.upload(&input(SEED_ROWS * KV_HEADS * DIM, salt + 51))?;
    *phase = "upload_attention_value";
    let value = gpu.upload(&input(SEED_ROWS * KV_HEADS * DIM, salt + 173))?;
    *phase = "allocate_attention_output";
    let mut a = gpu.zeros(CHECK_ROWS * Q_HEADS * DIM)?;
    let mut b = gpu.zeros(CHECK_ROWS * Q_HEADS * DIM)?;
    let prefix: PageIds = ids[..2].to_vec().into();
    let full: PageIds = ids.to_vec().into();

    for (resident, cache) in [(false, &mut previous), (true, &mut candidate)] {
        *phase = if resident {
            "seed_with_resident_table"
        } else {
            "seed_with_fresh_table"
        };
        let pages = if resident {
            slot.stage(gpu, &prefix)?
        } else {
            Rc::new(PageTable::new(gpu, &prefix, POOL)?)
        };
        for base in (0..START).step_by(SEED_ROWS) {
            let count = SEED_ROWS.min(START - base);
            scratch.append_paged(gpu, cache, &key, &value, 0..count, base, &pages)?;
        }
    }

    // A one-row step in the old page, then a three-row verification in the new page.
    for (rows, ids) in [(0..1, &prefix), (1..CHECK_ROWS, &full)] {
        *phase = "stage_attention_tables";
        let fresh = PageTable::new(gpu, ids, POOL)?;
        let reused = slot.stage(gpu, ids)?;
        for (resident, cache, out, pages) in [
            (false, &mut previous, &mut a, &fresh),
            (true, &mut candidate, &mut b, &*reused),
        ] {
            *phase = match (resident, rows.len()) {
                (false, 1) => "fresh_decode",
                (true, 1) => "resident_decode",
                (false, _) => "fresh_verification",
                (true, _) => "resident_verification",
            };
            scratch.forward_paged(
                gpu,
                cache,
                &query,
                &key,
                &value,
                out,
                rows.clone(),
                START + rows.start,
                Q_HEADS,
                pages,
            )?;
            gpu.synchronize()?;
        }
    }
    *phase = "download_attention";
    let a = gpu.download(&a)?;
    let b = gpu.download(&b)?;
    *phase = "attention_mismatch";
    ensure!(a == b);
    *phase = "empty_attention";
    ensure!(a.iter().any(|&word| word != 0));
    Ok(a.len())
}

fn run(phase: &mut &'static str) -> Result<Value> {
    *phase = "open_device";
    let uuid = std::env::var("CUDA_VISIBLE_DEVICES")?;
    ensure!(uuid.starts_with("GPU-") && !uuid.contains(','));
    let gpu = Gpu::open_ampweave(&uuid)?;
    *phase = "resident_table_lifetime";
    let words = check_reuse(&gpu)?;
    *phase = "q8_attention_comparison";
    let mut slots = [
        ResidentPageTable::new(&gpu, MAX_PAGES, POOL)?,
        ResidentPageTable::new(&gpu, MAX_PAGES, POOL)?,
    ];
    let compared = attention(&gpu, &mut slots[0], [4, 1, 6], 11, phase)?
        + attention(&gpu, &mut slots[1], [5, 0, 3], 29, phase)?
        + attention(&gpu, &mut slots[0], [4, 7, 2], 47, phase)?;
    Ok(json!({
        "passed": true,
        "checked_device_words": words,
        "bitwise_attention_values": compared,
        "allocated_slots": 2,
        "slot_reassignments": 1,
        "verification_rows": 3,
        "timing_claim": false,
    }))
}

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or_else(|| anyhow::anyhow!("report path required"))?;
    let mut phase = "configure";
    let result = run(&mut phase).unwrap_or_else(|err| {
        let driver_status = err.downcast_ref::<DriverError>().map(|e| e.0 as u32);
        let status = err.chain().find_map(|cause| {
            let text = cause.to_string();
            text.rsplit_once(" returned native status ")?
                .1
                .parse::<i32>()
                .ok()
        });
        json!({"passed":false,"failure_site":phase,"native_status":status,"driver_status":driver_status})
    });
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    serde_json::to_writer_pretty(&mut file, &result)?;
    writeln!(file)?;
    ensure!(
        result["passed"] == true,
        "resident page table comparison failed"
    );
    Ok(())
}
