use crate::command_output;
use ampweave_replay::receipt::ArmLock;
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

fn query(field: &str) -> Result<Vec<Vec<String>>> {
    let result =
        command_output(Command::new("nvidia-smi").args([field, "--format=csv,noheader,nounits"]))?;
    Ok(String::from_utf8(result)?
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| line.split(',').map(|v| v.trim().to_owned()).collect())
        .collect())
}

#[derive(Serialize, Deserialize)]
pub struct Card {
    pub uuid: String,
    pub name: String,
    pub driver: String,
    pub memory_mib: u64,
    pub power_limit_w: f64,
    pub used_mib: u64,
}

pub fn card(uuid: &str) -> Result<Card> {
    ensure!(uuid.starts_with("GPU-"), "a GPU UUID is required");
    for row in query(
        "--query-gpu=uuid,name,driver_version,memory.total,power.limit,compute_cap,memory.used",
    )? {
        let [device, name, driver, memory, power, capability, used] = row.as_slice() else {
            bail!("invalid nvidia-smi GPU record");
        };
        if device == uuid {
            ensure!(
                matches!(capability.as_str(), "8.0" | "12.0"),
                "unsupported compute capability: {capability}"
            );
            return Ok(Card {
                uuid: device.clone(),
                name: name.clone(),
                driver: driver.clone(),
                memory_mib: memory.parse()?,
                power_limit_w: power.parse()?,
                used_mib: used.parse()?,
            });
        }
    }
    bail!("GPU UUID not found: {uuid}")
}

fn applications() -> Result<Vec<Vec<String>>> {
    let apps = query("--query-compute-apps=gpu_uuid,pid,process_name")?;
    ensure!(
        apps.iter().all(|row| row.len() == 3),
        "invalid nvidia-smi compute application record"
    );
    Ok(apps)
}

pub fn ensure_idle(uuid: &str) -> Result<()> {
    ensure!(
        applications()?.iter().all(|row| row[0] != uuid),
        "released GPU is occupied"
    );
    Ok(())
}

#[derive(Serialize)]
pub struct Observation {
    at_unix: f64,
    gpu: Vec<String>,
    apps: Vec<Vec<String>>,
    pub used_mib: u64,
}

pub fn observe(
    lock: &ArmLock,
    previous: Option<&BTreeSet<u32>>,
    diagnostic: bool,
) -> Result<(Observation, BTreeSet<u32>)> {
    let expected = &lock.device;
    let apps = applications()?;
    let pids = apps
        .iter()
        .filter(|row| row[0] == expected.uuid)
        .map(|row| row[1].parse())
        .collect::<Result<BTreeSet<u32>, _>>()?;
    ensure!(!pids.is_empty(), "benchmark GPU process is absent");
    ensure!(
        diagnostic || (pids.len() == 1 && apps.iter().all(|row| row[0] == expected.uuid)),
        "another GPU compute process is active"
    );
    ensure!(
        previous.is_none_or(|old| old == &pids),
        "benchmark GPU process set changed"
    );
    let row =
        query("--query-gpu=uuid,power.limit,memory.used,temperature.gpu,clocks.sm,clocks.mem")?
            .into_iter()
            .find(|row| row.first() == Some(&expected.uuid))
            .context("locked GPU is absent")?;
    ensure!(
        row.get(1)
            .context("GPU power limit missing")?
            .parse::<f64>()?
            == expected.power_limit_w,
        "GPU board power limit changed"
    );
    let used_mib = row
        .get(2)
        .context("GPU memory usage missing")?
        .parse::<u64>()?;
    ensure!(
        used_mib <= u64::from(lock.allocation.peak_limit_mib),
        "GPU sampled above the arm VRAM cap"
    );
    Ok((
        Observation {
            at_unix: SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64(),
            gpu: row,
            apps,
            used_mib,
        },
        pids,
    ))
}
