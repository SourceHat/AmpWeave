use ampweave_core::{
    deepseek::{EngramHash, EngramTable},
    hash_ids, sha256,
};
use anyhow::{Result, ensure};
use serde_json::json;
use std::{env, path::Path};

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [model, tables] = args.as_slice() else {
        anyhow::bail!("expected MODEL_DIR ENGRAM_DIR");
    };
    let hash = EngramHash::open(Path::new(model))?;
    let tables = EngramTable::open(Path::new(model), Path::new(tables))?;
    let cases: &[&[Option<u32>]] = &[
        &[Some(0), Some(1), Some(2), Some(17), Some(128017), Some(41)],
        &[
            Some(65000),
            Some(98),
            None,
            Some(64),
            Some(0),
            Some(2),
            None,
            Some(0),
        ],
    ];
    let mut checks = Vec::new();
    for table in tables {
        let id = table.geometry.layer;
        for tokens in cases {
            let all = hash.rows(id, &[], tokens)?;
            for cut in 0..=tokens.len() {
                let mut chunked = hash.rows(id, &[], &tokens[..cut])?;
                chunked.extend(hash.rows(id, &tokens[..cut], &tokens[cut..])?);
                ensure!(all == chunked, "Engram chunk boundary changes addresses");
            }
            let values = table.lookup(&hash, &[], tokens)?;
            let ids = all
                .iter()
                .copied()
                .map(u32::try_from)
                .collect::<Result<Vec<_>, _>>()?;
            let words = values
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>();
            checks.push(json!({
                "layer": id,
                "addresses": ids.len(),
                "values": values.len(),
                "row_digest": hash_ids(&ids),
                "bf16_digest": sha256(&words),
                "chunk_splits": tokens.len() + 1,
            }));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "token_map_count": hash.token_map().len(),
            "token_map_digest": hash_ids(hash.token_map()),
            "checks": checks,
        }))?
    );
    Ok(())
}
