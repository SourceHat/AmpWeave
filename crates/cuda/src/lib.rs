use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::process::Command;

#[cfg(feature = "native")]
pub mod native;
#[cfg(feature = "native")]
pub mod probes;
#[cfg(feature = "native")]
pub mod runner;

#[cfg(feature = "native")]
pub const INKLING_ARCHS: &str = env!("AMPWEAVE_INKLING_CUDA_ARCHS");
#[cfg(not(feature = "native"))]
pub const INKLING_ARCHS: &str = "";

/// Explicit allocation marker for opt-in GPU tests and examples.
/// The caller must reserve the devices before setting it.
pub fn gpu_job_id() -> Result<String> {
    let job = std::env::var("AMPWEAVE_JOB_ID")
        .or_else(|err| match err {
            std::env::VarError::NotPresent => std::env::var("MESHIFY_JOB_ID"),
            err => Err(err),
        })
        .context("set AMPWEAVE_JOB_ID for an allocated GPU job")?;
    ensure!(!job.trim().is_empty(), "empty GPU job ID");
    Ok(job)
}

#[derive(Debug, Serialize)]
pub struct DeviceInfo {
    pub uuid: String,
    pub name: String,
    pub driver: String,
    pub memory_mib: u64,
    pub power_limit_w: f64,
    pub compute: String,
    pub occupied: bool,
}

fn smi(query: &str) -> Result<String> {
    let result = Command::new("nvidia-smi")
        .args([query, "--format=csv,noheader,nounits"])
        .output()
        .context("run nvidia-smi")?;
    ensure!(result.status.success(), "nvidia-smi query failed");
    Ok(String::from_utf8(result.stdout)?)
}

pub fn inventory() -> Result<Vec<DeviceInfo>> {
    let apps = smi("--query-compute-apps=gpu_uuid,pid")?;
    let gpu = smi("--query-gpu=uuid,name,driver_version,memory.total,power.limit,compute_cap")?;
    gpu.lines()
        .map(|line| {
            let fields = line.split(',').map(str::trim).collect::<Vec<_>>();
            ensure!(fields.len() == 6, "invalid nvidia-smi device record");
            Ok(DeviceInfo {
                uuid: fields[0].into(),
                name: fields[1].into(),
                driver: fields[2].into(),
                memory_mib: fields[3].parse()?,
                power_limit_w: fields[4].parse()?,
                compute: fields[5].into(),
                occupied: apps.lines().any(|row| {
                    row.split(',')
                        .next()
                        .is_some_and(|uuid| uuid.trim() == fields[0])
                }),
            })
        })
        .collect()
}

pub fn check_released(uuid: &str) -> Result<DeviceInfo> {
    ensure!(
        uuid.starts_with("GPU-"),
        "select the explicitly released card by GPU UUID"
    );
    let gpu = inventory()?
        .into_iter()
        .find(|device| device.uuid == uuid)
        .context("GPU UUID was not found")?;
    ensure!(
        !gpu.occupied,
        "{uuid} is already running a compute workload"
    );
    ensure!(
        matches!(gpu.compute.as_str(), "8.0" | "12.0"),
        "only SM80 or SM120 is built"
    );
    Ok(gpu)
}
