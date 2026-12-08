use crate::{
    git, gpu,
    process::{ManagedChild, Stop, exit_code},
    root, snapshot, venv,
};
use ampweave_core::{model::SnapshotSeal, sha256, sha256_file};
use ampweave_replay::receipt::{Allocation, ArmLock, Device, Pack, create_json};
use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    os::unix::fs::DirBuilderExt,
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

const CAP: u32 = 22 * 1024;

#[derive(Subcommand)]
pub enum Comparator {
    #[command(about = "Pin one comparator launch and its resource envelope")]
    Stage(Stage),
    #[command(about = "Run a pinned comparator on an explicitly released GPU")]
    Launch {
        #[arg(long)]
        launch: PathBuf,
        #[arg(long)]
        released_gpu: String,
    },
    #[command(about = "Seal the observed allocation for scored replays")]
    Seal {
        #[arg(long)]
        launch: PathBuf,
        #[arg(long)]
        evidence: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    #[command(about = "Record comparator wheel metadata without running Python")]
    PackageReceipt {
        #[arg(long)]
        python: PathBuf,
    },
}

impl Comparator {
    pub async fn run(&self) -> Result<()> {
        match self {
            Self::Stage(args) => stage(args),
            Self::Launch {
                launch: path,
                released_gpu,
            } => launch(path, released_gpu).await,
            Self::Seal {
                launch,
                evidence,
                out,
            } => seal(launch, evidence, out),
            Self::PackageReceipt { python } => {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&venv::inventory(python)?)?
                );
                Ok(())
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
enum Engine {
    Vllm,
    Sglang,
    Tabby,
}

impl Engine {
    fn name(self) -> &'static str {
        match self {
            Self::Vllm => "vllm",
            Self::Sglang => "sglang",
            Self::Tabby => "tabby",
        }
    }

    fn lane(self) -> &'static str {
        if self == Self::Tabby { "exl3" } else { "awq" }
    }

    fn dtype(self) -> &'static str {
        if self == Self::Tabby { "fp16" } else { "bf16" }
    }
}

#[derive(Deserialize)]
struct Pins {
    models: BTreeMap<String, snapshot::Pin>,
    comparators: BTreeMap<String, Pin>,
}

#[derive(Deserialize)]
struct Pin {
    model: String,
    version: String,
    revision: String,
    exllamav3_version: Option<String>,
}

fn pins() -> Result<Pins> {
    Ok(serde_json::from_str(snapshot::PINS)?)
}

#[derive(Args)]
pub struct Stage {
    #[arg(value_enum)]
    engine: Engine,
    #[arg(long)]
    model_dir: PathBuf,
    #[arg(long)]
    snapshot_lock: PathBuf,
    #[arg(long)]
    executable: PathBuf,
    #[arg(long)]
    python: PathBuf,
    #[arg(long)]
    artifact: PathBuf,
    #[arg(long)]
    dependencies: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long)]
    checkout: Option<PathBuf>,
    #[arg(long)]
    port: u16,
    #[arg(long, default_value_t = 512)]
    chunk: u32,
    #[arg(long, default_value_t = 49152)]
    kv_tokens: u32,
    #[arg(long, default_value_t = 65536)]
    card_memory_mib: u64,
    #[arg(long)]
    eager: bool,
    #[arg(long)]
    attention: Option<String>,
    #[arg(long)]
    cuda_glibc_shim: bool,
}

#[derive(PartialEq, Eq, Serialize, Deserialize)]
struct Requested {
    context: u32,
    slots: u32,
    kv_tokens: u32,
    kv_dtype: String,
    peak_limit_mib: u32,
}

#[derive(Serialize, Deserialize)]
struct Launch {
    schema: u32,
    engine: Engine,
    version: String,
    source_revision: String,
    pack: Pack,
    artifact_sha256: String,
    dependencies_sha256: String,
    lane: String,
    allocation: Requested,
    launch_argv: Vec<String>,
    cwd: PathBuf,
    model_dir: PathBuf,
    card_memory_mib: u64,
    service_model: String,
    artifact: PathBuf,
    dependencies: PathBuf,
    snapshot_lock: PathBuf,
    version_python: PathBuf,
    #[serde(skip_serializing_if = "Option::is_none")]
    config_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    launch_env: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    build_files: BTreeMap<PathBuf, String>,
}

fn text(path: &Path) -> Result<&str> {
    path.to_str().context("comparator paths must be UTF-8")
}

fn tabby_checkout(dir: &Path, revision: &str) -> Result<()> {
    let head = git(dir, &["rev-parse", "HEAD"])?;
    ensure!(
        String::from_utf8(head)?.trim() == revision,
        "Tabby source is not pinned"
    );
    git(dir, &["diff", "--quiet", "HEAD"]).context("external Tabby checkout changed")?;
    Ok(())
}

fn stage(args: &Stage) -> Result<()> {
    ensure!(
        matches!(args.chunk, 128 | 256 | 512 | 896 | 1024 | 2048)
            && matches!(args.kv_tokens, 49152 | 40960)
            && args.port > 0
            && args.card_memory_mib >= u64::from(CAP),
        "unsupported comparator tuning or GPU budget"
    );
    ensure!(
        args.executable.is_file() && args.python.is_file(),
        "comparator executable or interpreter is missing"
    );
    let pins = pins()?;
    let pin = &pins.comparators[args.engine.name()];
    let pack = &pins.models[&pin.model];
    let snapshot_lock = args.snapshot_lock.canonicalize()?;
    let seal = SnapshotSeal::read(&snapshot_lock)?;
    ensure!(
        seal.repo == pack.repo && seal.revision == pack.revision,
        "model lock does not match this comparator"
    );
    let model_dir = args.model_dir.canonicalize()?;
    let model = text(&model_dir)?;
    let model_name = text(Path::new(
        model_dir
            .file_name()
            .context("missing model directory name")?,
    ))?;
    let artifact = args.artifact.canonicalize()?;
    let dependencies = args.dependencies.canonicalize()?;
    let port = args.port.to_string();
    let chunk = args.chunk.to_string();
    let pool = args.kv_tokens.to_string();
    let fraction = (f64::from(CAP) / args.card_memory_mib as f64).to_string();
    let executable = std::path::absolute(&args.executable)?;
    let mut argv = vec![text(&executable)?.to_owned()];
    let mut add = |items: &[&str]| argv.extend(items.iter().map(|s| (*s).to_owned()));
    let mut config = None;
    match args.engine {
        Engine::Vllm => {
            add(&[
                "serve",
                model,
                "--host",
                "127.0.0.1",
                "--port",
                &port,
                "--served-model-name",
                &pack.repo,
                "--dtype",
                "bfloat16",
                "--kv-cache-dtype",
                "auto",
                "--quantization",
                "awq_marlin",
                "--max-model-len",
                "32768",
                "--max-num-seqs",
                "4",
                "--kv-cache-memory-bytes",
                &(u64::from(args.kv_tokens) * 163840).to_string(),
                "--gpu-memory-utilization",
                &fraction,
                "--enable-chunked-prefill",
                "--max-num-batched-tokens",
                &chunk,
                "--enable-prefix-caching",
                "--enable-prompt-tokens-details",
                "--generation-config",
                "vllm",
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                "hermes",
            ]);
            if args.eager {
                add(&["--enforce-eager"]);
            } else {
                add(&["--cudagraph-capture-sizes", "1", "2", "4"]);
            }
            if let Some(backend) = &args.attention {
                add(&["--attention-backend", &backend.to_ascii_uppercase()]);
            }
        }
        Engine::Sglang => {
            add(&[
                "-m",
                "sglang.launch_server",
                "--model-path",
                model,
                "--host",
                "127.0.0.1",
                "--port",
                &port,
                "--served-model-name",
                &pack.repo,
                "--dtype",
                "bfloat16",
                "--kv-cache-dtype",
                "bf16",
                "--quantization",
                "awq_marlin",
                "--context-length",
                "32768",
                "--max-running-requests",
                "4",
                "--max-total-tokens",
                &pool,
                "--mem-fraction-static",
                &fraction,
                "--chunked-prefill-size",
                &chunk,
                "--enable-cache-report",
                "--enable-metrics",
                "--tool-call-parser",
                "qwen",
            ]);
            if args.eager {
                add(&["--disable-cuda-graph"]);
            } else {
                add(&["--cuda-graph-max-bs-decode", "4"]);
            }
            if let Some(backend) = &args.attention {
                add(&["--attention-backend", &backend.to_ascii_lowercase()]);
            }
        }
        Engine::Tabby => {
            ensure!(
                !args.eager && args.attention.is_none(),
                "Tabby uses its native graph and attention settings"
            );
            ensure!(
                !model_dir.join("tabby_config.yml").exists(),
                "model-local Tabby override would invalidate this arm"
            );
            let source = args
                .checkout
                .clone()
                .unwrap_or_else(|| root().join(".work/upstream/tabbyapi"))
                .canonicalize()?;
            tabby_checkout(&source, &pin.revision)?;
            add(&[text(&source.join("main.py"))?]);
            // Tabby reads JSON mappings as YAML from the staged working directory.
            config = Some(json!({
                "network": {"host":"127.0.0.1", "port": args.port, "disable_auth": true,
                            "allowed_origins": [], "disable_fetch_requests": true, "enable_metrics": true},
                "logging": {"log_prompt": false, "log_requests": false, "log_auth_keys": false,
                            "log_chat_completion_requests": false, "log_live_status": false},
                "model": {"model_dir": model_dir.parent(), "model_name": model_name, "backend": "exllamav3",
                          "max_seq_len": 32768, "cache_size": args.kv_tokens, "cache_mode": "FP16",
                          "max_batch_size": 4, "chunk_size": args.chunk, "gpu_split_auto": true},
            }));
        }
    }
    let mut launch_env = BTreeMap::new();
    let mut build_files = BTreeMap::new();
    if args.cuda_glibc_shim {
        let shim = root().join("native/cuda_glibc_compat.h").canonicalize()?;
        launch_env.insert("CUDA_HOME".to_owned(), "/usr/local/cuda-13.1".to_owned());
        launch_env.insert(
            "NVCC_PREPEND_FLAGS".to_owned(),
            format!(
                "-U_GNU_SOURCE -D_DEFAULT_SOURCE -include {}",
                shim.display()
            ),
        );
        build_files.insert(shim.clone(), sha256_file(&shim)?);
    }

    let mut record = Launch {
        schema: 1,
        engine: args.engine,
        version: pin.version.clone(),
        source_revision: pin.revision.clone(),
        pack: Pack {
            repo: seal.repo,
            revision: seal.revision,
            files_sha256: sha256_file(&snapshot_lock)?,
        },
        artifact_sha256: sha256_file(&artifact)?,
        dependencies_sha256: sha256_file(&dependencies)?,
        lane: args.engine.lane().to_owned(),
        allocation: Requested {
            context: 32768,
            slots: 4,
            kv_tokens: args.kv_tokens,
            kv_dtype: args.engine.dtype().to_owned(),
            peak_limit_mib: CAP,
        },
        launch_argv: argv,
        cwd: std::path::absolute(&args.out)?,
        model_dir: model_dir.clone(),
        card_memory_mib: args.card_memory_mib,
        service_model: if args.engine == Engine::Tabby {
            model_name.to_owned()
        } else {
            pack.repo.clone()
        },
        artifact,
        dependencies,
        snapshot_lock,
        version_python: std::path::absolute(&args.python)?,
        config_sha256: None,
        launch_env,
        build_files,
    };
    fs::DirBuilder::new().mode(0o700).create(&record.cwd)?;
    record.cwd = record.cwd.canonicalize()?;
    if let Some(config) = &config {
        let path = record.cwd.join("config.yml");
        create_json(&path, config)?;
        record.config_sha256 = Some(sha256_file(&path)?);
    }
    create_json(&record.cwd.join("launch.json"), &record)
}

fn load(path: &Path) -> Result<Launch> {
    let arm: Launch = serde_json::from_reader(File::open(path)?)?;
    let pins = pins()?;
    let pin = &pins.comparators[arm.engine.name()];
    let pack = &pins.models[&pin.model];
    ensure!(
        arm.schema == 1
            && arm.version == pin.version
            && arm.source_revision == pin.revision
            && arm.pack.repo == pack.repo
            && arm.pack.revision == pack.revision
            && arm.lane == arm.engine.lane()
            && arm.allocation.kv_dtype == arm.engine.dtype()
            && arm.allocation.context == 32768
            && arm.allocation.slots == 4
            && matches!(arm.allocation.kv_tokens, 49152 | 40960)
            && arm.allocation.peak_limit_mib == CAP
            && !arm.launch_argv.is_empty(),
        "comparator launch does not match the pinned lane"
    );
    for (file, expected) in [
        (&arm.artifact, &arm.artifact_sha256),
        (&arm.dependencies, &arm.dependencies_sha256),
        (&arm.snapshot_lock, &arm.pack.files_sha256),
    ]
    .into_iter()
    .chain(&arm.build_files)
    {
        ensure!(
            sha256_file(file)? == *expected,
            "locked digest changed: {}",
            file.display()
        );
    }
    if arm.engine == Engine::Tabby {
        let expected = arm
            .config_sha256
            .as_deref()
            .context("missing Tabby config digest")?;
        ensure!(
            sha256_file(&arm.cwd.join("config.yml"))? == expected,
            "Tabby config changed"
        );
        ensure!(
            !arm.model_dir.join("tabby_config.yml").exists(),
            "model-local Tabby override would invalidate this arm"
        );
        let file = arm.launch_argv.get(1).context("missing Tabby entrypoint")?;
        tabby_checkout(
            Path::new(file)
                .parent()
                .context("missing Tabby source directory")?,
            &arm.source_revision,
        )?;
    }
    Ok(arm)
}

async fn launch(path: &Path, uuid: &str) -> Result<()> {
    let arm = load(path)?;
    let gpu = gpu::card(uuid)?;
    ensure!(
        gpu.memory_mib == arm.card_memory_mib,
        "staged GPU memory differs from the released card"
    );
    gpu::ensure_idle(uuid)?;
    let inventory = venv::inventory(&arm.version_python)?;
    let name = if arm.engine == Engine::Tabby {
        "exllamav3"
    } else {
        arm.engine.name()
    };
    let pins = pins()?;
    let version = pins.comparators[arm.engine.name()]
        .exllamav3_version
        .as_deref()
        .unwrap_or(&arm.version);
    let installed = &inventory
        .packages
        .get(name)
        .context("pinned comparator package is missing")?
        .version;
    ensure!(
        installed.split('+').next() == Some(version),
        "{name} is {installed}, expected {version}"
    );
    let expected: venv::Receipt = serde_json::from_reader(File::open(&arm.dependencies)?)?;
    ensure!(
        inventory == expected,
        "installed comparator dependencies changed"
    );

    let locks = root().join(".work/gpu-locks");
    fs::create_dir_all(&locks)?;
    let lock = OpenOptions::new()
        .append(true)
        .create(true)
        .open(locks.join(uuid))?;
    lock.try_lock().context("released GPU is already locked")?;
    gpu::ensure_idle(uuid)?;
    let receipt = path
        .parent()
        .context("launch file needs a parent directory")?;
    create_json(&receipt.join("hardware-start.json"), &gpu)?;
    let log = File::create_new(receipt.join("server.log"))?;
    let mut stop = Stop::listen()?;
    let mut proc = ManagedChild::spawn(
        Command::new(&arm.launch_argv[0])
            .args(&arm.launch_argv[1..])
            .current_dir(&arm.cwd)
            .envs(&arm.launch_env)
            .env_remove("PYTHONPATH")
            .env_remove("PYTHONHOME")
            .env("PYTHONNOUSERSITE", "1")
            .env("CUDA_VISIBLE_DEVICES", uuid)
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .stdout(log.try_clone()?)
            .stderr(log),
    )?;
    let mut peak = gpu.used_mib;
    let mut breached = false;
    let mut changed = false;
    let monitor = loop {
        match proc.status() {
            Ok(Some(status)) => break Ok(Some(status)),
            Ok(None) => {}
            Err(error) => break Err(error),
        }
        let current = match gpu::card(uuid) {
            Ok(card) => card,
            Err(error) => break Err(error),
        };
        peak = peak.max(current.used_mib);
        breached |= peak > u64::from(CAP);
        changed |= current.power_limit_w != gpu.power_limit_w;
        if breached || changed {
            break Ok(None);
        }
        tokio::select! {
            _ = stop.wait() => break Ok(None),
            _ = tokio::time::sleep(Duration::from_millis(500)) => {},
        }
    };
    let status = match &monitor {
        Ok(Some(status)) => *status,
        _ => proc.stop().await?,
    };
    create_json(
        &receipt.join("hardware-end.json"),
        &json!({
            "peak_mib_sampled": peak,
            "cap_exceeded": breached,
            "power_changed": changed,
            "engine_exit_status": exit_code(status),
        }),
    )?;
    if breached || changed {
        bail!("run invalid: exceeded VRAM cap or power limit changed");
    }
    if monitor?.is_some() {
        ensure!(
            status.success(),
            "comparator exited with status {}; see server.log",
            exit_code(status)
        );
    }
    Ok(())
}

fn seal(path: &Path, evidence: &Path, out: &Path) -> Result<()> {
    #[derive(Deserialize)]
    struct Evidence {
        #[serde(flatten)]
        requested: Requested,
        gpu_uuid: String,
        sm_count: u32,
        page_tokens: u32,
    }
    let arm = load(path)?;
    let bytes = fs::read(evidence)?;
    let observed: Evidence = serde_json::from_slice(&bytes)?;
    let card: gpu::Card =
        serde_json::from_reader(File::open(path.with_file_name("hardware-start.json"))?)?;
    ensure!(
        observed.requested == arm.allocation,
        "observed allocation differs from the requested match"
    );
    ensure!(
        observed.gpu_uuid == card.uuid && observed.sm_count > 0,
        "observed device differs from the locked card"
    );
    let config = sha256(&serde_json::to_vec(&json!({
        "argv": arm.launch_argv, "config_sha256": arm.config_sha256, "env": arm.launch_env, "build_files": arm.build_files,
    }))?);
    let lock = ArmLock {
        schema: arm.schema,
        lane: arm.lane,
        engine: arm.engine.name().to_owned(),
        version: arm.version,
        source_revision: arm.source_revision,
        artifact_sha256: arm.artifact_sha256,
        dependencies_sha256: arm.dependencies_sha256,
        launch_config_sha256: config,
        launch_argv: arm.launch_argv,
        pack: arm.pack,
        device: Device {
            uuid: card.uuid,
            name: card.name,
            driver: card.driver,
            memory_mib: card.memory_mib,
            power_limit_w: card.power_limit_w,
            sm_count: observed.sm_count,
        },
        allocation: Allocation {
            context: arm.allocation.context,
            slots: arm.allocation.slots,
            kv_tokens: arm.allocation.kv_tokens,
            kv_dtype: arm.allocation.kv_dtype,
            page_tokens: observed.page_tokens,
            peak_limit_mib: CAP,
        },
        allocation_evidence_sha256: sha256(&bytes),
    };
    lock.validate()?;
    create_json(out, &lock)
}
