use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{fs, path::Path};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Pack {
    pub repo: String,
    pub revision: String,
    pub files_sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Device {
    pub uuid: String,
    pub name: String,
    pub driver: String,
    pub memory_mib: u64,
    pub sm_count: u32,
    pub power_limit_w: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Allocation {
    pub context: u32,
    pub slots: u32,
    pub kv_tokens: u32,
    pub kv_dtype: String,
    pub page_tokens: u32,
    pub peak_limit_mib: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArmLock {
    pub schema: u32,
    pub lane: String,
    pub engine: String,
    pub version: String,
    pub source_revision: String,
    pub artifact_sha256: String,
    pub dependencies_sha256: String,
    pub launch_config_sha256: String,
    pub launch_argv: Vec<String>,
    pub pack: Pack,
    pub device: Device,
    pub allocation: Allocation,
    pub allocation_evidence_sha256: String,
}

fn hex_digest(value: &str, len: usize) -> bool {
    value.len() == len && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

impl ArmLock {
    pub fn load(path: &Path) -> Result<Self> {
        let lock: Self = serde_json::from_slice(&fs::read(path)?)?;
        lock.validate()?;
        Ok(lock)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.schema == 1
                && !self.engine.is_empty()
                && !self.version.is_empty()
                && !self.launch_argv.is_empty()
                && self.device.uuid.starts_with("GPU-")
                && self.device.memory_mib > 0
                && self.device.sm_count > 0
                && self.device.power_limit_w.is_finite()
                && self.device.power_limit_w > 0.
                && !self.device.driver.is_empty()
                && hex_digest(&self.source_revision, 40)
                && hex_digest(&self.pack.revision, 40)
                && hex_digest(&self.pack.files_sha256, 64)
                && hex_digest(&self.artifact_sha256, 64)
                && hex_digest(&self.dependencies_sha256, 64)
                && hex_digest(&self.launch_config_sha256, 64)
                && hex_digest(&self.allocation_evidence_sha256, 64),
            "incomplete arm lock"
        );
        let (repo, rev, dtype, ctx, slots, default_pool, mib) = match self.lane.as_str() {
            "awq" => (
                "Qwen/Qwen3-14B-AWQ",
                "31c69efc29464b6bb0aee1398b5a7b50a99340c3",
                "bf16",
                32768,
                4,
                49152,
                22528,
            ),
            "exl3" => (
                "async0x42/Qwen3-14B-exl3_4.0bpw",
                "87661e96d18480ca71dc0383dab17dc4cc70a3ab",
                "fp16",
                32768,
                4,
                49152,
                22528,
            ),
            "compact" => (
                "Qwen/Qwen3-4B-AWQ",
                "74d4bd2bd4bff9cafc9345221320bffb08b406a3",
                "bf16",
                8192,
                2,
                16384,
                7168,
            ),
            _ => anyhow::bail!("unknown engine lane"),
        };
        let a = &self.allocation;
        ensure!(
            self.pack.repo == repo
                && self.pack.revision == rev
                && a.kv_dtype == dtype
                && a.context == ctx
                && a.slots == slots
                && a.peak_limit_mib == mib
                && (a.kv_tokens == default_pool || (ctx == 32768 && a.kv_tokens == 40960))
                && a.page_tokens > 0
                && a.kv_tokens.is_multiple_of(a.page_tokens)
                && (self.lane != "exl3" || a.page_tokens == 256)
                && (!matches!(self.engine.as_str(), "ampweave" | "meshify")
                    || self.lane == "exl3"
                    || a.page_tokens == 16),
            "arm lock does not match the approved lane"
        );
        Ok(())
    }

    pub fn require_match(&self, other: &Self) -> Result<()> {
        let a = &self.allocation;
        let b = &other.allocation;
        ensure!(
            self.lane == other.lane
                && self.device == other.device
                && self.pack.repo == other.pack.repo
                && self.pack.revision == other.pack.revision
                && self.pack.files_sha256 == other.pack.files_sha256
                && (
                    a.context,
                    a.slots,
                    a.kv_tokens,
                    &a.kv_dtype,
                    a.peak_limit_mib
                ) == (
                    b.context,
                    b.slots,
                    b.kv_tokens,
                    &b.kv_dtype,
                    b.peak_limit_mib
                ),
            "comparison changes card, power, pack, or resource budget"
        );
        Ok(())
    }
}

pub fn create_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    use std::io::{BufWriter, Write};
    let file = fs::File::create_new(path).with_context(|| format!("create {}", path.display()))?;
    let mut out = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut out, value)?;
    writeln!(&mut out)?;
    out.flush()?;
    Ok(())
}
