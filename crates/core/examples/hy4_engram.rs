//! Numeric readback of the native Engram path against the original HY4 assets.
use ampweave_core::{hy4::Checkpoint, sha256};
use anyhow::{Result, ensure};
use serde_json::json;
use std::{env, path::Path};

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    let (fixed, experts, table, bulk) = match args.as_slice() {
        [fixed, experts, table] => (fixed, experts, table, false),
        [fixed, experts, table, flag] if flag == "--bulk" => (fixed, experts, table, true),
        _ => anyhow::bail!("expected HY4 FIXED EXPERTS ENGRAM_MANIFEST [--bulk]"),
    };
    let pack = Checkpoint::open(Path::new(fixed), Path::new(experts), Path::new(table))?;
    let t = &pack.text;
    let ids = (0..if bulk { 256 } else { 12 })
        .map(|i| match i % 6 {
            1 => t.engram_pad_id,
            4 => u32::MAX,
            _ => ((i * 7919 + 19) % t.vocab_size) as u32,
        })
        .collect::<Vec<_>>();
    let mut layers = Vec::new();
    for (&i, l) in &pack.engram.layers {
        let mut rows = l.hash.select(&[], 0, &ids)?;
        let n = 5;
        let mut split = l.hash.select(&[], 0, &ids[..n])?;
        split.extend(l.hash.select(&ids[..n], n, &ids[n..])?);
        ensure!(rows == split, "HY4 Engram hash changed at a chunk boundary");
        let mut boundary_rows = 0;
        for (a, b) in l.table.shard_bounds() {
            rows.extend([
                Some(b - 1),
                Some(a),
                Some((a + 1).min(b - 1)),
                Some(a),
                None,
            ]);
            boundary_rows += 5;
        }
        let encoded = rows
            .iter()
            .flat_map(|n| n.unwrap_or(u64::MAX).to_le_bytes())
            .collect::<Vec<_>>();
        let packed = l.table.gather(&rows)?;
        if bulk {
            let stride = l.table.width + 2;
            for (read, wanted) in rows.chunks(512).zip(packed.chunks(512 * stride)) {
                ensure!(
                    l.table.gather(read)? == wanted,
                    "bulk HY4 Engram read differs from small reads",
                );
            }
        }
        let values = l
            .table
            .decode_bf16(&packed)?
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        layers.push(json!({"layer":i+1,"rows":rows.len(),"boundary_rows":boundary_rows,"hash_exact_across_chunks":true,
                    "masked_rows":rows.iter().filter(|n| n.is_none()).count(),"row_digest":sha256(&encoded),
                    "packed_digest":sha256(&packed),"decoded_digest":sha256(&values)}));
    }
    println!("{}", json!({"layers":layers}));
    Ok(())
}
