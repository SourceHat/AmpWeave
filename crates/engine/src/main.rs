use anyhow::{Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use meshify_core::model::{Snapshot, SnapshotSeal};
use serde_json::json;
use std::{net::SocketAddr, path::PathBuf};

#[cfg(feature = "native")]
mod trace;

#[derive(Parser)]
#[command(version, about = "Meshify Engine: standalone Qwen3 inference")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, ValueEnum)]
enum Projection {
    Eager,
    /// AWQ eager diagnostic with FP32 cuBLAS reduction.
    EagerFp32,
    Marlin,
    /// EXL3 single-row attention GEMV on SM80.
    Exl3Attention,
    /// EXL3 single-row attention and original-basis MLP on SM80.
    Exl3SingleRow,
    /// EXL3 single-row paths plus fused MLP for two to four decoders on SM80.
    Exl3MultiRow,
}

#[cfg(feature = "native")]
impl Projection {
    fn mode(self) -> meshify_cuda::runner::ProjectionMode {
        use meshify_cuda::runner::ProjectionMode;
        match self {
            Self::Eager | Self::EagerFp32 => ProjectionMode::Eager,
            Self::Marlin => ProjectionMode::Marlin,
            Self::Exl3Attention => ProjectionMode::Exl3Attention,
            Self::Exl3SingleRow => ProjectionMode::Exl3SingleRow,
            Self::Exl3MultiRow => ProjectionMode::Exl3MultiRow,
        }
    }

    fn open_gpu(
        self,
        device: &str,
        layout: meshify_core::model::Layout,
    ) -> Result<meshify_cuda::native::Gpu> {
        let gpu = meshify_cuda::native::Gpu::open_released(device)?;
        if matches!(self, Self::EagerFp32) {
            ensure!(
                layout == meshify_core::model::Layout::Awq,
                "eager-fp32 requires the AWQ layout"
            );
            gpu.full_precision_reduction(true)?;
        }
        Ok(gpu)
    }
}

#[derive(Subcommand)]
enum Command {
    Doctor,
    Calibrate {
        #[arg(long)]
        device: String,
    },
    InspectModel {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        snapshot_lock: Option<PathBuf>,
    },
    Probe {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        snapshot_lock: PathBuf,
        #[arg(long)]
        device: String,
        #[arg(long, default_value_t = 4)]
        rows: usize,
        #[arg(long, help = "AWQ projection tensor prefix (default: layer 0 Q)")]
        weight: Option<String>,
    },
    Trace {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        snapshot_lock: PathBuf,
        #[arg(long)]
        device: String,
        #[arg(long)]
        cases: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 512)]
        idle_chunk: usize,
        #[arg(
            long,
            default_value_t = 1,
            help = "Trace this many requests in lockstep (requires --fixed above one)"
        )]
        decode_width: usize,
        #[arg(long, value_enum, default_value = "eager")]
        projection: Projection,
        #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u32).range(..=4096),
              help = "Extra MiB for resident BF16 MLP weights on 14B AWQ eager")]
        awq_resident_mib: u32,
        #[arg(long, default_value_t = 0, value_parser = parse_exl3_resident_mib,
              help = "Net MiB for resident FP16 MLP weights on 14B EXL3 multi-row (0, 3072 or 4096)")]
        exl3_resident_mib: u32,
        #[arg(long)]
        gpu_greedy: bool,
        #[arg(long)]
        fixed: bool,
    },
    Serve {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        snapshot_lock: PathBuf,
        #[arg(long)]
        device: String,
        #[arg(long)]
        max_context: usize,
        #[arg(long)]
        max_running: usize,
        #[arg(long)]
        kv_tokens: usize,
        #[arg(long, default_value_t = 512)]
        idle_chunk: usize,
        #[arg(long, default_value_t = 256)]
        mixed_chunk: usize,
        #[arg(long, value_enum, default_value = "eager")]
        projection: Projection,
        #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u32).range(..=4096),
              help = "Extra MiB for resident BF16 MLP weights on 14B AWQ eager")]
        awq_resident_mib: u32,
        #[arg(long, default_value_t = 0, value_parser = parse_exl3_resident_mib,
              help = "Net MiB for resident FP16 MLP weights on 14B EXL3 multi-row (0, 3072 or 4096)")]
        exl3_resident_mib: u32,
        #[arg(long)]
        gpu_greedy: bool,
        /// Opt in to wider EXL3 prefill tiles for the validated mixed batch.
        #[arg(long)]
        exl3_wide_prefill: bool,
        #[arg(long, default_value = "127.0.0.1:8080")]
        bind: SocketAddr,
        #[arg(long, default_value = "MESHIFY_API_TOKEN")]
        api_token_env: String,
    },
}

fn check_awq_residency(
    mib: u32,
    seal: &SnapshotSeal,
    projection: &Projection,
    gpu_greedy: bool,
    matched_geometry: bool,
) -> Result<()> {
    ensure!(
        mib <= 3072
            || (mib == 4096
                && seal.repo == "Qwen/Qwen3-14B-AWQ"
                && matches!(projection, Projection::Eager)
                && gpu_greedy
                && matched_geometry),
        "4096 MiB AWQ residency requires the pinned 14B eager pack, GPU greedy and the validated profile"
    );
    Ok(())
}

fn parse_exl3_resident_mib(value: &str) -> Result<u32, &'static str> {
    match value.parse() {
        Ok(mib @ (0 | 3072 | 4096)) => Ok(mib),
        _ => Err("expected 0, 3072 or 4096 MiB"),
    }
}

fn check_pin(seal: &SnapshotSeal) -> Result<()> {
    let valid = matches!(
        (seal.repo.as_str(), seal.revision.as_str()),
        (
            "Qwen/Qwen3-14B-AWQ",
            "31c69efc29464b6bb0aee1398b5a7b50a99340c3"
        ) | (
            "Qwen/Qwen3-4B-AWQ",
            "74d4bd2bd4bff9cafc9345221320bffb08b406a3"
        ) | (
            "async0x42/Qwen3-14B-exl3_4.0bpw",
            "87661e96d18480ca71dc0383dab17dc4cc70a3ab"
        )
    );
    ensure!(
        valid,
        "snapshot lock does not match a verified Qwen3 revision"
    );
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Doctor => {
            let devices = meshify_cuda::inventory()?;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "native_build":cfg!(feature = "native"),
                    "kernel_architectures":["sm_80","sm_120"],"cuda_toolkit":"13.1","cudarc":"0.19.10","devices":devices,
                }))?
            );
        }
        Command::Calibrate { device } => {
            let gpu_info = meshify_cuda::check_released(&device)?;
            #[cfg(feature = "native")]
            {
                let gpu = meshify_cuda::native::Gpu::open_released(&device)?;
                let timing = meshify_cuda::probes::calibrate(&gpu)?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "device":gpu_info,"sm_count":gpu.sm_count,"calibration":timing,
                    }))?
                );
            }
            #[cfg(not(feature = "native"))]
            {
                let _ = gpu_info;
                anyhow::bail!("calibrate requires --features native");
            }
        }
        Command::InspectModel {
            model_dir,
            snapshot_lock,
        } => {
            let seal = snapshot_lock.map(|p| SnapshotSeal::read(&p)).transpose()?;
            if let Some(s) = &seal {
                check_pin(s)?;
            }
            let snapshot = Snapshot::open(&model_dir, seal.as_ref())?;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "layout":snapshot.layout,"config":snapshot.config,
                    "sealed":seal.is_some(),"files":snapshot.files,"tensors":snapshot.tensors.len(),
                    "stored_bytes":snapshot.stored_bytes(),"kv_bytes_per_token":snapshot.config.kv_bytes_per_token(),
                }))?
            );
        }
        Command::Probe {
            model_dir,
            snapshot_lock,
            device,
            rows,
            weight,
        } => {
            meshify_cuda::check_released(&device)?;
            let seal = SnapshotSeal::read(&snapshot_lock)?;
            check_pin(&seal)?;
            let snapshot = Snapshot::open(&model_dir, Some(&seal))?;
            #[cfg(feature = "native")]
            {
                use meshify_core::model::Layout;
                use meshify_cuda::{native::Gpu, probes};
                let gpu = Gpu::open_released(&device)?;
                let projection = match snapshot.layout {
                    Layout::Awq => serde_json::to_value(probes::awq_rows(
                        &gpu,
                        &snapshot,
                        rows,
                        weight.as_deref(),
                    )?)?,
                    Layout::Exl3 => {
                        ensure!(weight.is_none(), "--weight is only supported for AWQ");
                        serde_json::to_value(probes::exl3(&gpu, &snapshot)?)?
                    }
                };
                let attention = probes::attention(
                    &gpu,
                    snapshot.config.num_attention_heads,
                    snapshot.config.num_key_value_heads,
                    snapshot.layout == Layout::Exl3,
                )?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "device":device,"sm_count":gpu.sm_count,"pack":seal.repo,"revision":seal.revision,
                    "layout":snapshot.layout,"rows":if snapshot.layout == Layout::Awq { rows } else { 1 },
                    "weight":weight,
                    "projection":projection,"attention":attention,
                    }))?
                );
            }
            #[cfg(not(feature = "native"))]
            {
                let _ = (snapshot, rows, weight);
                anyhow::bail!("probe requires --features native");
            }
        }
        Command::Trace {
            model_dir,
            snapshot_lock,
            device,
            cases,
            out,
            idle_chunk,
            decode_width,
            projection,
            awq_resident_mib,
            exl3_resident_mib,
            gpu_greedy,
            fixed,
        } => {
            #[cfg(feature = "native")]
            {
                use meshify_core::{chat::ChatTokenizer, model::Layout, scheduler::Scheduler};
                use meshify_cuda::runner::Eager;
                let cases = trace::Cases::read(&cases, decode_width, fixed)?;
                let seal = SnapshotSeal::read(&snapshot_lock)?;
                check_pin(&seal)?;
                check_awq_residency(
                    awq_resident_mib,
                    &seal,
                    &projection,
                    gpu_greedy,
                    fixed && idle_chunk == 512,
                )?;
                meshify_cuda::check_released(&device)?;
                let compact = seal.repo == "Qwen/Qwen3-4B-AWQ";
                let (context, pool, slots, cap) = if compact {
                    (8192, 16384, 2, 7168u64)
                } else {
                    (32768, 49152, 4, 22528u64)
                };
                ensure!(decode_width <= slots, "decode width exceeds profile slots");
                let snapshot = Snapshot::open(&model_dir, Some(&seal))?;
                let chat = ChatTokenizer::load(&model_dir)?;
                let mut eos = vec![snapshot.config.eos_token_id];
                eos.extend(
                    ["<|im_end|>", "<|endoftext|>"]
                        .into_iter()
                        .filter_map(|e| chat.id(e)),
                );
                let page = if snapshot.layout == Layout::Awq {
                    16
                } else {
                    256
                };
                let mut scheduler = Scheduler::new(page, pool, slots, context)?;
                scheduler.set_chunks(idle_chunk, 256)?;
                let mut model = Eager::load(
                    projection.open_gpu(&device, snapshot.layout)?,
                    snapshot,
                    page,
                    pool,
                    slots,
                    idle_chunk.max(256),
                    cap * 1024 * 1024,
                    awq_resident_mib,
                    exl3_resident_mib,
                    projection.mode(),
                    gpu_greedy,
                    false,
                )?;
                model.warmup()?;
                trace::run(&mut model, &mut scheduler, cases, &out, &eos, fixed)?;
            }
            #[cfg(not(feature = "native"))]
            {
                let _ = (
                    model_dir,
                    snapshot_lock,
                    device,
                    cases,
                    out,
                    idle_chunk,
                    decode_width,
                    projection,
                    awq_resident_mib,
                    exl3_resident_mib,
                    gpu_greedy,
                    fixed,
                );
                anyhow::bail!("trace requires --features native");
            }
        }
        Command::Serve {
            model_dir,
            snapshot_lock,
            device,
            max_context,
            max_running,
            kv_tokens,
            idle_chunk,
            mixed_chunk,
            projection,
            awq_resident_mib,
            exl3_resident_mib,
            gpu_greedy,
            exl3_wide_prefill,
            bind,
            api_token_env,
        } => {
            let token = std::env::var(api_token_env).ok().filter(|t| !t.is_empty());
            ensure!(
                bind.ip().is_loopback() || token.is_some(),
                "non-loopback serving requires an API token"
            );
            ensure!(
                !exl3_wide_prefill
                    || (matches!(projection, Projection::Exl3MultiRow)
                        && mixed_chunk == 256
                        && max_running >= 3),
                "--exl3-wide-prefill requires exl3-multi-row, a 256-row mixed chunk and at least three slots"
            );
            let seal = SnapshotSeal::read(&snapshot_lock)?;
            check_pin(&seal)?;
            check_awq_residency(
                awq_resident_mib,
                &seal,
                &projection,
                gpu_greedy,
                max_context == 32_768
                    && max_running == 4
                    && kv_tokens == 49_152
                    && idle_chunk == 512
                    && mixed_chunk == 256,
            )?;
            let compact = seal.repo == "Qwen/Qwen3-4B-AWQ";
            let (context_limit, slot_limit, limit_mib) = if compact {
                (8192, 2, 7168)
            } else {
                (32768, 4, 22528)
            };
            ensure!(
                max_context <= context_limit
                    && max_running <= slot_limit
                    && if compact {
                        kv_tokens <= 16384
                    } else {
                        kv_tokens <= 49152
                    },
                "profile exceeds its budget"
            );
            meshify_cuda::check_released(&device)?;
            #[cfg(feature = "native")]
            serve(
                model_dir,
                seal,
                device,
                max_context,
                max_running,
                kv_tokens,
                idle_chunk,
                mixed_chunk,
                projection,
                awq_resident_mib,
                exl3_resident_mib,
                gpu_greedy,
                exl3_wide_prefill,
                bind,
                token,
                limit_mib,
            )
            .await?;
            #[cfg(not(feature = "native"))]
            {
                let _ = (
                    model_dir,
                    idle_chunk,
                    mixed_chunk,
                    limit_mib,
                    projection,
                    awq_resident_mib,
                    exl3_resident_mib,
                    gpu_greedy,
                    exl3_wide_prefill,
                );
                anyhow::bail!("serve requires --features native");
            }
        }
    }
    Ok(())
}

#[cfg(feature = "native")]
fn trace_top(values: &[f32]) -> Result<(u32, f32, u32, f32)> {
    ensure!(values.len() >= 2, "no trace logits");
    let mut largest = f32::NEG_INFINITY;
    let mut second = largest;
    let mut winner = 0;
    let mut runner_up = 0;
    for (index, &value) in values.iter().enumerate() {
        ensure!(value.is_finite(), "non-finite trace logit");
        if value > largest {
            runner_up = winner;
            second = largest;
            winner = index;
            largest = value;
        } else if value > second {
            runner_up = index;
            second = value;
        }
    }
    Ok((winner.try_into()?, largest, runner_up.try_into()?, second))
}

#[cfg(feature = "native")]
#[allow(clippy::too_many_arguments)]
async fn serve(
    model_dir: PathBuf,
    seal: SnapshotSeal,
    device: String,
    context: usize,
    slots: usize,
    pool: usize,
    idle_chunk: usize,
    mixed_chunk: usize,
    projection: Projection,
    awq_resident_mib: u32,
    exl3_resident_mib: u32,
    gpu_greedy: bool,
    exl3_wide_prefill: bool,
    bind: SocketAddr,
    token: Option<String>,
    limit_mib: u64,
) -> Result<()> {
    use anyhow::Context;
    use meshify_core::{chat::ChatTokenizer, model::Layout, scheduler::Scheduler, sha256};
    use meshify_cuda::runner::Eager;
    use meshify_engine::{
        http::Http,
        worker::{self, Metrics},
    };
    use std::sync::{Arc, atomic::Ordering::Release};
    use tokio::sync::mpsc;
    let verified = Snapshot::open(&model_dir, Some(&seal))?;
    let chat = Arc::new(ChatTokenizer::load(&model_dir)?);
    let mut eos = vec![verified.config.eos_token_id];
    for token in ["<|im_end|>", "<|endoftext|>"] {
        if let Some(id) = chat.id(token) {
            eos.push(id);
        }
    }
    let page = if verified.layout == Layout::Awq {
        16
    } else {
        256
    };
    let mut scheduler = Scheduler::new(page, pool, slots, context)?;
    scheduler.set_chunks(idle_chunk, mixed_chunk)?;
    let pack = sha256(&serde_json::to_vec(&seal)?);
    let listener = tokio::net::TcpListener::bind(bind)
        .await
        .context("bind Meshify HTTP server")?;
    let metrics = Arc::new(Metrics::default());
    let (tx, rx) = mpsc::channel(32);
    let http = Http::new(
        chat.clone(),
        tx.clone(),
        seal.repo,
        context,
        &pack,
        token.as_deref(),
        metrics.clone(),
    );
    let m = metrics.clone();
    let (exit, mut exited) = tokio::sync::oneshot::channel();
    let owner = std::thread::Builder::new()
        .name("meshify-cuda-owner".into())
        .spawn(move || {
            let result = (|| {
                let gpu = projection.open_gpu(&device, verified.layout)?;
                let mut model = Eager::load(
                    gpu,
                    verified,
                    page,
                    pool,
                    slots,
                    idle_chunk.max(mixed_chunk),
                    limit_mib * 1024 * 1024,
                    awq_resident_mib,
                    exl3_resident_mib,
                    projection.mode(),
                    gpu_greedy,
                    exl3_wide_prefill,
                )?;
                model.warmup()?;
                m.ready.store(true, Release);
                worker::run(model, &chat, &eos, scheduler, rx, m.clone())
            })();
            m.ready.store(false, Release);
            let _ = exit.send(());
            result
        })?;
    let server = axum::serve(listener, http.router()).with_graceful_shutdown(async move {
        tokio::select! {
            _ = shutdown_signal() => {
                metrics.ready.store(false, Release);
                let _ = tx.send(worker::Command::Shutdown).await;
            }
            _ = &mut exited => {}
        }
    });
    server.await?;
    tokio::task::spawn_blocking(move || {
        owner
            .join()
            .map_err(|_| anyhow::anyhow!("GPU owner thread panicked"))?
    })
    .await??;
    Ok(())
}

#[cfg(feature = "native")]
async fn shutdown_signal() {
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .expect("register SIGTERM");
    tokio::select! { _ = tokio::signal::ctrl_c() => {}, _ = term.recv() => {} }
}
