use ampweave::worker::{self, StartupStage};
use ampweave_core::{
    chat::ChatTokenizer,
    hy4::{Checkpoint, Draft},
    scheduler::Scheduler,
    sha256,
};
use ampweave_cuda::native::hy4::{
    pipeline::{Pipeline, Settings, Transport},
    serving::Serving,
};
use anyhow::{Context, Result, ensure};
use std::{
    net::{IpAddr, SocketAddr},
    path::PathBuf,
    sync::Arc,
};

#[derive(Clone, Copy, clap::ValueEnum)]
enum Link {
    Host,
    RequirePeer,
}

#[derive(clap::Args)]
pub(super) struct Args {
    /// Original fixed tensors and tokenizer.
    #[arg(long)]
    fixed: PathBuf,
    /// Original EXL3 expert pack.
    #[arg(long)]
    experts: PathBuf,
    /// Manifest for the original storage-backed Engram tables.
    #[arg(long)]
    engram: PathBuf,
    /// Enable verified DFly2-B6 drafts by default; clients can set speculative_decoding=false.
    #[arg(long)]
    dfly2_b6: Option<PathBuf>,
    /// Ordered GPU UUIDs, defaulting to CUDA_VISIBLE_DEVICES.
    #[arg(long)]
    device: Vec<String>,
    #[arg(long, value_parser = super::parse_served_name)]
    served_model_name: String,
    #[arg(long, value_parser = super::parse_served_name)]
    model_alias: Vec<String>,
    #[command(flatten)]
    allocation: super::ServingAllocation,
    /// Pack several admitted prompts within the same prefill row budget.
    #[arg(long)]
    parallel_prefill: bool,
    #[arg(long, value_enum, default_value = "require-peer")]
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
    let auth = std::env::var(&args.api_token_env)
        .ok()
        .filter(|s| !s.is_empty());
    ensure!(
        args.host.is_loopback() || auth.is_some() || args.allow_unauthenticated,
        "non-loopback serving requires an API token or --allow-unauthenticated",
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
        "HY4 device selection requires GPU UUIDs"
    );
    let pack = Checkpoint::open(&args.fixed, &args.experts, &args.engram)?;
    let draft = args
        .dfly2_b6
        .as_deref()
        .map(|root| Draft::open(root, &pack.text))
        .transpose()?;
    let chat = ChatTokenizer::load_hy4(&args.fixed)?;
    let bos = chat
        .id("<\u{ff5c}hy_start:opensource\u{ff5c}>")
        .context("missing HY4 start token")?;
    let eos = pack.text.eos_token_id;
    ensure!(
        (bos as usize) < pack.text.vocab_size
            && chat.id("<\u{ff5c}hy_end:opensource\u{ff5c}>") == Some(eos),
        "HY4 special tokens differ from the tokenizer",
    );
    let a = args.allocation;
    let mut scheduler = Scheduler::new_paged_recurrent(
        a.kv_tokens,
        a.max_running,
        a.max_context,
        pack.text.max_position_embeddings,
    )?;
    scheduler.set_chunks(a.idle_chunk(), a.mixed_chunk)?;
    scheduler.set_parallel_prefill(args.parallel_prefill);
    let settings = Settings {
        context: a.max_context,
        kv_tokens: a.kv_tokens,
        state_slots: if args.parallel_prefill {
            Serving::state_slots_with_parallel_prefill(a.max_running)
        } else {
            Serving::state_slots(a.max_running)
        },
        batch_rows: a
            .idle_chunk()
            .max(a.mixed_chunk + a.max_running - 1)
            .max(a.max_running * draft.as_ref().map_or(1, |d| d.config.block_size)),
        workspace_bytes: args
            .workspace_mib
            .checked_mul(1 << 20)
            .context("HY4 workspace overflow")?,
        vram_limit: super::vram_limit_bytes(a.vram_limit_mib)?,
    };
    let transport = match args.transport {
        Link::Host => Transport::Host,
        Link::RequirePeer => Transport::RequirePeer,
    };
    let fingerprint = sha256(&serde_json::to_vec(&(
        &pack.revision,
        &pack.experts.variant,
        &chat.tokenizer_sha256,
        &chat.template_sha256,
        draft.as_ref().map(|d| &d.revision),
    ))?);
    super::serve_http(
        SocketAddr::new(args.host, args.port),
        auth,
        args.served_model_name,
        args.model_alias,
        a.max_context,
        fingerprint,
        Arc::new(chat),
        move |chat, rx, metrics| {
            metrics.report_startup(StartupStage::Weights, None);
            let mut pipeline = Pipeline::load_drafting(
                &devices,
                &pack,
                settings,
                transport,
                draft.as_ref().map(|d| (d, a.max_running)),
            )?;
            pipeline.set_preserve_prefill_lanes(args.parallel_prefill);
            let mut serving = Serving::new(pipeline, a.max_running)?;
            metrics.report_startup(StartupStage::Warmup, None);
            serving.warmup(bos)?;
            worker::run(serving, &chat, &[eos], scheduler, rx, metrics)
        },
    )
    .await
}
