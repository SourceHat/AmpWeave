use ampweave_core::{deepseek::EngramTable, sha256};
use anyhow::{Result, ensure};
use serde_json::json;
use std::{env, path::Path};

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    let [checkpoint, tables] = args.as_slice() else {
        anyhow::bail!("expected CHECKPOINT ENGRAM_TABLES");
    };
    let mut checks = Vec::new();
    for table in EngramTable::open(Path::new(checkpoint), Path::new(tables))? {
        let rows = table.geometry.rows;
        ensure!(rows >= 2, "expected at least two rows in the test table");
        let selection = [0, 1, rows / 2, rows - 1, rows - 1, 0];
        let actual = table.read_bf16(&selection)?;
        let bytes = actual
            .iter()
            .flat_map(|n| n.to_le_bytes())
            .collect::<Vec<_>>();
        ensure!(
            table.read_bf16(&[rows]).is_err(),
            "out-of-bounds row accepted"
        );
        checks.push(json!({
            "table": table.geometry, "values": actual.len(),
            "bf16_digest": sha256(&bytes),
        }));
    }
    println!("{}", serde_json::to_string_pretty(&checks)?);
    Ok(())
}
