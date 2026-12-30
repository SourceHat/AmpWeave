use ampweave::worker::{self, StartupStage};
use ampweave_core::{
    chat::{ChatTokenizer, deepseek41},
    scheduler::Scheduler,
    sha256,
};
use ampweave_cuda::native::deepseek::{
    pipeline::{Checkpoint, LoadProgress, Pipeline, Settings, Transport},
    serving::Serving,
};
use anyhow::{Context, Result, ensure};
use std::{
    fs,
    net::{IpAddr, SocketAddr},
    path::PathBuf,
    sync::Arc,
};

#[derive(Clone, Copy, clap::ValueEnum)]
enum Link {
    Host,
    RequirePeer,
    PreferPeer,
}

#[derive(clap::Args)]
pub(super) struct Args {
    #[arg(long)]
    model_dir: PathBuf,
    #[arg(long)]
    engram_dir: PathBuf,
    /// Use the December 14 prompt encoding with literal user and tool text.
    #[arg(long)]
    prompt_1214: bool,
    /// Encode images on the CPU using the 1214 BF16 tower and aligner.
    #[arg(long, requires = "prompt_1214")]
    vision: bool,
    /// Matching 1214 checkpoint containing dense vision weights (required for FITQ).
    #[arg(long, requires = "vision")]
    vision_model_dir: Option<PathBuf>,
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u8).range(1..=64))]
    vision_threads: u8,
    /// Ordered GPU UUIDs, defaulting to CUDA_VISIBLE_DEVICES.
    #[arg(long)]
    device: Vec<String>,
    #[arg(long, value_parser = super::parse_served_name)]
    served_model_name: String,
    #[arg(long, value_parser = super::parse_served_name)]
    model_alias: Vec<String>,
    #[command(flatten)]
    allocation: super::ServingAllocation,
    /// Grow --kv-tokens to fill the limiting GPU after the workspace reserve.
    /// For multiple active slots set this to the same floor as --kv-tokens.
    #[arg(long)]
    auto_kv_slot_budget: Option<usize>,
    /// Keep EXL3 projections in spare rank memory after sizing the full KV pool.
    #[arg(long, requires = "auto_kv_slot_budget")]
    resident_projections: bool,
    /// Use the checkpoint's built-in drafter for greedy decode.
    #[arg(long)]
    dspark: bool,
    /// Use the MTP weights from a compatible EXL3 checkpoint for a FITQ target.
    #[arg(long, requires = "dspark")]
    dspark_model_dir: Option<PathBuf>,
    /// Check DSpark proposals with the request's ordinary target sampler.
    #[arg(long, requires = "dspark")]
    sampled_dspark: bool,
    /// Overlap consecutive 256-row prompt slices on verified peer ranks.
    #[arg(long)]
    pipeline_prefill: bool,
    /// Verify three-token copies within one request, falling back to DSpark5.
    #[arg(long, requires = "dspark")]
    copy_draft: bool,
    #[arg(long, value_enum, default_value = "host")]
    transport: Link,
    #[arg(long, default_value_t = 2048)]
    workspace_mib: u64,
    #[arg(long, default_value = "127.0.0.1")]
    host: IpAddr,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    #[arg(long, default_value = "AMPWEAVE_API_TOKEN")]
    api_token_env: String,
    #[arg(long)]
    allow_unauthenticated: bool,
}

pub(super) async fn serve(args: Args) -> Result<()> {
    let token = std::env::var(&args.api_token_env)
        .ok()
        .filter(|s| !s.is_empty());
    ensure!(
        args.host.is_loopback() || token.is_some() || args.allow_unauthenticated,
        "non-loopback serving requires an API token or --allow-unauthenticated"
    );
    let devices = if args.device.is_empty() {
        std::env::var("CUDA_VISIBLE_DEVICES")
            .context("supply --device or GPU UUIDs in CUDA_VISIBLE_DEVICES")?
            .split(',')
            .map(str::to_owned)
            .collect()
    } else {
        args.device
    };
    ensure!(
        !devices.is_empty() && devices.iter().all(|d| d.starts_with("GPU-")),
        "DeepSeek device selection requires GPU UUIDs"
    );
    #[derive(serde::Deserialize)]
    struct Special {
        bos_token_id: u32,
        eos_token_id: u32,
    }
    let config = fs::read(args.model_dir.join("config.json"))?;
    let special: Special = serde_json::from_slice(&config)?;
    let mut chat = if args.prompt_1214 {
        ChatTokenizer::load_deepseek41_1214(&args.model_dir)?
    } else {
        ChatTokenizer::load_deepseek41(&args.model_dir)?
    };
    ensure!(
        chat.id(deepseek41::BOS) == Some(special.bos_token_id)
            && chat.id(deepseek41::EOS) == Some(special.eos_token_id),
        "DeepSeek checkpoint token IDs do not match the tokenizer"
    );
    if args.vision {
        let source = args.vision_model_dir.as_deref().unwrap_or(&args.model_dir);
        let tower = ampweave_core::vision_cpu::deepseek::DeepSeek::load(&args.model_dir, source)?;
        chat = chat.with_deepseek_vision(ampweave_core::vision_cpu::Encoder::new(
            tower,
            args.vision_threads.into(),
        )?)?;
    }
    let checkpoint = Checkpoint::open_with_draft(
        &args.model_dir,
        args.dspark,
        args.dspark_model_dir.as_deref(),
    )?;
    let d = checkpoint.draft_depth();
    let a = args.allocation;
    let model_context = checkpoint.context();
    let auto_kv = args.auto_kv_slot_budget;
    if args.copy_draft {
        ensure!(
            a.max_running == 1 && d == 5,
            "copy drafting requires one DSpark5 slot"
        );
    }
    if let Some(budget) = auto_kv {
        // A multi-slot profile may use the physical floor as its aggregate
        // pool (for example 2M physical tokens shared by four 500K slots).
        // Otherwise retain the original ceil(budget / pool) slot contract.
        ensure!(
            budget > 0
                && a.kv_tokens >= budget
                && (a.max_running == budget.div_ceil(a.kv_tokens)
                    || (budget == a.kv_tokens && a.max_running > 1)),
            "DeepSeek automatic KV requires a token floor at least as large as its slot budget"
        );
    }
    let (context, idle, mixed) = (a.max_context, a.idle_chunk(), a.mixed_chunk);
    if args.pipeline_prefill {
        ensure!(
            matches!(args.transport, Link::RequirePeer)
                && devices.len() > 1
                && idle == 256
                && mixed <= 256,
            "DeepSeek pipelined prefill requires peer ranks and 256-row chunks"
        );
    }
    let make_scheduler = move |pool, active| -> Result<Scheduler> {
        let mut scheduler = Scheduler::new_paged_recurrent(pool, active, context, model_context)?;
        scheduler.set_chunks(if args.pipeline_prefill { 4096 } else { idle }, mixed)?;
        Ok(scheduler)
    };
    let scheduler = make_scheduler(a.kv_tokens, a.max_running)?;
    let settings = Settings {
        context: a.max_context,
        kv_tokens: a.kv_tokens,
        state_slots: if args.dspark {
            Serving::state_slots_with_draft(a.max_running)
        } else {
            Serving::state_slots(a.max_running)
        },
        batch_rows: if args.pipeline_prefill {
            // The peer pipeline slices a long prefill into one page at a time;
            // keep the workspace at one page instead of reserving decode lanes.
            a.idle_chunk()
        } else {
            a.idle_chunk()
                .max(a.mixed_chunk + a.max_running - 1)
                .max(a.max_running * (1 + d))
        },
        workspace_bytes: args
            .workspace_mib
            .checked_mul(1 << 20)
            .context("DeepSeek workspace overflow")?,
        vram_limit: super::vram_limit_bytes(a.vram_limit_mib)?,
    };
    let transport = match args.transport {
        Link::Host => Transport::Host,
        Link::RequirePeer => Transport::RequirePeer,
        Link::PreferPeer => Transport::PreferPeer,
    };
    let fingerprint = sha256(&serde_json::to_vec(&(
        sha256(&config),
        &chat.tokenizer_sha256,
        &chat.template_sha256,
        d,
        args.prompt_1214,
        args.vision,
    ))?);
    super::serve_http(
        SocketAddr::new(args.host, args.port),
        token,
        args.served_model_name,
        args.model_alias,
        a.max_context,
        fingerprint,
        Arc::new(chat),
        move |chat, rx, metrics| {
            let cancel = metrics.load_cancel();
            let mut pipeline = Pipeline::load_prepared_observed(
                &devices,
                checkpoint.with_load_cancel(cancel.clone()),
                &args.engram_dir,
                settings,
                transport,
                args.dspark.then_some(a.max_running),
                auto_kv.is_some(),
                // The scheduler uses 16-bit page counts. The requested pool is
                // a minimum, not an upper bound on spare device memory.
                Some(ampweave_core::scheduler::MAX_PAGED_KV_TOKENS),
                &mut |update| match update {
                    LoadProgress::Trunk { staged, expected } => {
                        metrics.report_startup(StartupStage::Weights, Some((staged, expected)));
                    }
                    LoadProgress::Runtime => metrics.report_startup(StartupStage::Runtime, None),
                },
            )?;
            cancel.check()?;
            if args.resident_projections {
                let bytes = pipeline.retain_projection_bases(settings)?;
                eprintln!("DeepSeek resident projection bytes: {bytes}");
                cancel.check()?;
            }
            metrics.set_transport_links(pipeline.transport_links());
            if args.pipeline_prefill {
                pipeline.enable_pipelined_prefill()?;
            }
            let (scheduler, active) = if let Some(budget) = auto_kv {
                let pool = pipeline.kv_tokens();
                let active = if budget == a.kv_tokens {
                    a.max_running
                } else {
                    budget.div_ceil(pool)
                };
                ensure!(
                    active == a.max_running,
                    "DeepSeek automatic slot geometry changed"
                );
                (make_scheduler(pool, active)?, active)
            } else {
                (scheduler, a.max_running)
            };
            let mut model = Serving::new(pipeline, active)?;
            model.enable_sampled_draft(args.sampled_dspark);
            if args.copy_draft {
                model.enable_copy_drafts()?;
            }
            metrics.report_startup(StartupStage::Warmup, None);
            model.warmup(special.bos_token_id)?;
            worker::run(
                model,
                &chat,
                &[special.eos_token_id],
                scheduler,
                rx,
                metrics,
            )
        },
    )
    .await
}
