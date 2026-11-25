#![cfg(feature = "native")]

use anyhow::Result;
use serde_json::json;
use std::{fs, process::Command};

#[test]
fn incomplete_trace_group_fails_before_device_or_model_access() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let cases = dir.path().join("cases.jsonl");
    let out = dir.path().join("trace.jsonl");
    let manifest = (0..6)
        .map(|id| json!({"id": id.to_string(), "input_ids": [1], "steps": 1}).to_string())
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(&cases, manifest)?;

    let result = Command::new(env!("CARGO_BIN_EXE_meshify-engine"))
        .current_dir(dir.path())
        .args([
            "trace",
            "--device",
            "no-device",
            "--model-dir",
            "missing-model",
            "--snapshot-lock",
            "missing-seal",
            "--decode-width",
            "4",
            "--fixed",
        ])
        .arg("--cases")
        .arg(&cases)
        .arg("--out")
        .arg(&out)
        .output()?;
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(!result.status.success());
    assert!(
        stderr.contains("last trace group has fewer than 4 requests"),
        "{stderr}"
    );
    assert!(!out.exists());
    Ok(())
}
