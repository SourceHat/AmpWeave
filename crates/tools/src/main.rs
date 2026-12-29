mod ampweave;
mod comparator;
mod fixed_replays;
mod forward_load;
mod gpu;
mod native;
mod process;
mod replay;
mod snapshot;
mod traces;
mod venv;

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Parser)]
#[command(version, about = "AmpWeave native build and benchmark tools")]
struct Cli {
    #[command(subcommand)]
    command: Tool,
}

#[derive(Subcommand)]
enum Tool {
    AmpweavePack(ampweave::Pack),
    PrepareNative(native::Prepare),
    SealSnapshot(snapshot::Seal),
    Comparator {
        #[command(subcommand)]
        command: comparator::Comparator,
    },
    Sweep(replay::Sweep),
    VerifyReference(replay::Reference),
    CompareTraces(traces::Compare),
    CompareFixedReplays(fixed_replays::Compare),
    AuditForwards(forward_load::Audit),
}

#[tokio::main]
async fn main() -> Result<()> {
    match Cli::parse().command {
        Tool::AmpweavePack(args) => ampweave::pack(&args),
        Tool::PrepareNative(args) => native::prepare(&args),
        Tool::SealSnapshot(args) => snapshot::seal(&args).await,
        Tool::Comparator { command } => command.run().await,
        Tool::Sweep(args) => replay::sweep(&args).await,
        Tool::VerifyReference(args) => replay::verify_reference(&args).await,
        Tool::CompareTraces(args) => traces::compare(&args),
        Tool::CompareFixedReplays(args) => fixed_replays::compare(&args),
        Tool::AuditForwards(args) => forward_load::audit(&args),
    }
}

fn root() -> PathBuf {
    // A distributed binary cannot use the workspace path of its build machine.
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    cwd.ancestors()
        .find(|dir| {
            dir.join("crates/tools/Cargo.toml").is_file() && dir.join("Cargo.lock").is_file()
        })
        .map(Path::to_owned)
        .unwrap_or(cwd)
}

fn command_output(command: &mut Command) -> Result<Vec<u8>> {
    let output = command
        .output()
        .with_context(|| format!("run {command:?}"))?;
    ensure!(
        output.status.success(),
        "{command:?}: {}",
        String::from_utf8_lossy(&output.stderr).trim()
    );
    Ok(output.stdout)
}

fn git(dir: &Path, args: &[&str]) -> Result<Vec<u8>> {
    command_output(Command::new("git").arg("-C").arg(dir).args(args))
}
