use crate::{
    gpu,
    process::{ManagedChild, Stop, exit_code},
    root,
};
use ampweave_core::hash_ids;
use ampweave_replay::{
    fixtures::{Manifest, Suite},
    receipt::{ArmLock, create_json},
    report,
};
use anyhow::{Context, Result, bail, ensure};
use clap::Args;
use reqwest::{Client, Url};
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::HashSet,
    fs,
    io::Write,
    os::unix::fs::DirBuilderExt,
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

#[derive(Args)]
#[command(about = "Replay ordered fixtures with device isolation and API receipts")]
pub struct Sweep {
    #[arg(long)]
    arm_lock: PathBuf,
    #[arg(long)]
    model_dir: PathBuf,
    #[arg(long)]
    endpoint: Url,
    #[arg(long)]
    model: String,
    #[arg(long)]
    out: PathBuf,
    #[arg(long)]
    replay: Option<PathBuf>,
    #[arg(
        long,
        help = "Collect unscored smoke receipts while peer GPUs are occupied"
    )]
    diagnostic_peers: bool,
    #[arg(required = true)]
    manifests: Vec<PathBuf>,
}

fn local_route(url: &Url, route: &str) -> Result<Url> {
    ensure!(
        url.scheme() == "http"
            && matches!(url.host_str(), Some("127.0.0.1" | "[::1]"))
            && url.username().is_empty()
            && url.password().is_none()
            && url.query().is_none()
            && url.fragment().is_none(),
        "the benchmark endpoint must be on loopback"
    );
    let mut endpoint = url.clone();
    endpoint.set_path(&format!("{}/{}", url.path().trim_end_matches('/'), route));
    Ok(endpoint)
}

async fn metrics(client: &Client, url: &Url, path: &Path) -> Result<()> {
    let mut response = client
        .get(url.clone())
        .timeout(Duration::from_secs(5))
        .send()
        .await?
        .error_for_status()?;
    let mut file = fs::File::create_new(path)?;
    let mut remaining = 4 * 1024 * 1024;
    while let Some(chunk) = response.chunk().await? {
        let bytes = chunk.len().min(remaining);
        file.write_all(&chunk[..bytes])?;
        remaining -= bytes;
        if remaining == 0 {
            break;
        }
    }
    Ok(())
}

pub async fn sweep(args: &Sweep) -> Result<()> {
    let metrics_url = local_route(&args.endpoint, "metrics")?;
    let lock = ArmLock::load(&args.arm_lock)?;
    let replay = args.replay.clone().unwrap_or_else(|| {
        std::env::current_exe()
            .ok()
            .map(|path| path.with_file_name("ampweave-replay"))
            .filter(|path| path.is_file())
            .unwrap_or_else(|| root().join("target/release/ampweave-replay"))
    });
    let client = Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .build()?;
    let mut stop = Stop::listen()?;
    let mut stems = HashSet::new();
    let mut cases = Vec::new();
    for path in &args.manifests {
        let stem = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .context("invalid manifest filename")?;
        ensure!(stems.insert(stem), "duplicate manifest name: {stem}");
        let suite = Manifest::read(path)?.header.suite;
        cases.push((path, stem, suite));
    }
    // Check once before creating the receipt directory, then preserve process identity.
    let (_, pids) = gpu::observe(&lock, None, args.diagnostic_peers)?;
    fs::DirBuilder::new().mode(0o700).create(&args.out)?;
    if args.diagnostic_peers {
        create_json(&args.out.join("diagnostic-allocation.json"), &lock)?;
    }
    for (path, stem, suite) in cases {
        let out = args.out.join(stem);
        let (before, _) = gpu::observe(&lock, Some(&pids), args.diagnostic_peers)?;
        let mut peak = before.used_mib;
        let mut samples = 1;
        create_json(&args.out.join(format!("{stem}.before.json")), &before)?;
        metrics(
            &client,
            &metrics_url,
            &args.out.join(format!("{stem}.before.prom")),
        )
        .await?;
        let mut command = Command::new(&replay);
        command
            .args(["replay", "--model-dir"])
            .arg(&args.model_dir)
            .arg("--manifest")
            .arg(path)
            .arg("--endpoint")
            .arg(args.endpoint.as_str())
            .args(["--model", &args.model, "--out"])
            .arg(&out);
        if suite == Suite::Tool {
            command.args(["--smoke", "--native-tool-check"]);
            if matches!(lock.engine.as_str(), "vllm" | "sglang") {
                command.arg("--template-kwargs");
            }
        } else {
            command.arg("--rendered");
            if args.diagnostic_peers {
                command.arg("--smoke");
            } else {
                command.arg("--arm-lock").arg(&args.arm_lock);
            }
        }

        let mut child = ManagedChild::spawn(&mut command)?;
        let mut last_observed = tokio::time::Instant::now();
        loop {
            tokio::select! {
                _ = stop.wait() => {
                    child.stop().await?;
                    bail!("sweep interrupted");
                },
                _ = tokio::time::sleep(Duration::from_millis(250)) => {},
            }
            if let Some(status) = child.status()? {
                ensure!(
                    status.success(),
                    "replay exited with status {}",
                    exit_code(status)
                );
                break;
            }
            if last_observed.elapsed() >= Duration::from_secs(5) {
                match gpu::observe(&lock, Some(&pids), args.diagnostic_peers) {
                    Ok((sample, _)) => {
                        samples += 1;
                        peak = peak.max(sample.used_mib);
                    }
                    Err(error) => {
                        child.stop().await?;
                        return Err(error).context("sweep lost GPU isolation");
                    }
                }
                last_observed = tokio::time::Instant::now();
            }
        }
        let (after, _) = gpu::observe(&lock, Some(&pids), args.diagnostic_peers)?;
        samples += 1;
        peak = peak.max(after.used_mib);
        create_json(&args.out.join(format!("{stem}.after.json")), &after)?;
        metrics(
            &client,
            &metrics_url,
            &args.out.join(format!("{stem}.after.prom")),
        )
        .await?;
        let (receipt, rows) = report::load(&out)?;
        let report = report::summarize(&receipt, &rows);
        create_json(&out.join("report.json"), &report)?;
        if suite != Suite::Tool && !args.diagnostic_peers {
            let completed_lock = receipt
                .lock
                .as_ref()
                .context("scored sweep lost its arm lock")?;
            ensure!(&lock == completed_lock, "arm lock changed during sweep");
            report::record_isolation(&out, completed_lock, samples, peak)?;
        }
        let outcome = if suite == Suite::Mixed {
            format!("mixed SLO={}", report.mixed_slo_pass)
        } else {
            format!("{:?}", report.failures)
        };
        println!(
            "{stem} {}/{} {outcome}",
            report.valid_completions, report.offered
        );
    }
    Ok(())
}

#[derive(Args)]
#[command(about = "Check rendered prompt IDs against a local comparator's /tokenize endpoint")]
pub struct Reference {
    #[arg(long)]
    endpoint: Url,
    #[arg(long)]
    model: String,
    #[arg(required = true)]
    manifests: Vec<PathBuf>,
}

pub async fn verify_reference(args: &Reference) -> Result<()> {
    #[derive(Deserialize)]
    struct Tokens {
        count: usize,
        tokens: Vec<u32>,
    }
    let endpoint = local_route(&args.endpoint, "tokenize")?;
    let client = Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(30))
        .build()?;
    let mut count = 0;
    for path in &args.manifests {
        let manifest = Manifest::read(path)?;
        let prompts = manifest
            .header
            .primers
            .iter()
            .map(|p| (&p.id, &p.prompt))
            .chain(manifest.fixtures.iter().map(|p| (&p.id, &p.prompt)));
        for (id, prompt) in prompts {
            let tokens: Tokens = client
                .post(endpoint.clone())
                .json(&json!({
                    "model": args.model,
                    "messages": prompt.messages,
                    "tools": (!prompt.tools.is_empty()).then_some(&prompt.tools),
                    "add_generation_prompt": true,
                    "add_special_tokens": false,
                    "chat_template_kwargs": {"enable_thinking": false},
                }))
                .send()
                .await?
                .error_for_status()?
                .json()
                .await?;
            ensure!(
                tokens.count == prompt.tokens
                    && tokens.tokens.len() == prompt.tokens
                    && hash_ids(&tokens.tokens) == prompt.ids_sha256,
                "{}: comparator token mismatch on {id}",
                path.display()
            );
            count += 1;
        }
    }
    println!(
        "reference matched {count} prompts across {} manifests",
        args.manifests.len()
    );
    Ok(())
}
