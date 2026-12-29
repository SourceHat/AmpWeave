use ampweave::worker::{self, StartupStage};
use ampweave_core::{
    chat::ChatTokenizer, glm5::Checkpoint, model::SnapshotSeal, scheduler::Scheduler, sha256,
};
use ampweave_cuda::native::glm5::runner::{Runner, Settings, Transport};
use anyhow::{Context, Result, ensure};
use std::{
    net::{IpAddr, SocketAddr},
    path::PathBuf,
    sync::Arc,
};

#[derive(Clone, Copy, clap::ValueEnum)]
enum TransportArg {
    Host,
    P2p,
    Auto,
}

#[derive(clap::Args)]
pub(super) struct Args {
    #[arg(long)]
    model_dir: PathBuf,
    /// Optionally verify a pinned inventory of the original checkpoint files.
    #[arg(long)]
    snapshot_lock: Option<PathBuf>,
    /// Ordered GPU UUID, repeatable; defaults to the admitted CUDA_VISIBLE_DEVICES.
    #[arg(long)]
    device: Vec<String>,
    #[arg(long)]
    max_context: usize,
    #[arg(long)]
    max_running: usize,
    #[arg(long)]
    kv_tokens: usize,
    /// Treat --kv-tokens as a floor and maximize the pool across all selected GPUs.
    #[arg(long)]
    auto_kv: bool,
    #[arg(long, default_value_t = 512)]
    idle_chunk: usize,
    #[arg(long, default_value_t = 256)]
    mixed_chunk: usize,
    /// Verify the checkpoint's one-token MTP head during greedy or sampled decode.
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=1))]
    mtp_depth: u8,
    /// Load the checkpoint's original image encoder.
    #[arg(long)]
    vision: bool,
    /// Device for the image encoder. Packed visual projections are expanded once at load.
    #[arg(long, value_enum, default_value = "cpu", requires = "vision")]
    vision_device: super::VisionDevice,
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u8).range(1..=64))]
    vision_threads: u8,
    /// Optional residency ceiling per selected device, in MiB.
    #[arg(long)]
    vram_limit_mib: Option<u64>,
    /// Host staging, required peer writes, or verified per-edge selection with host fallback.
    #[arg(long, value_enum, default_value = "host")]
    transport: TransportArg,
    #[arg(long, default_value = "127.0.0.1")]
    host: IpAddr,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    #[arg(long, value_parser = super::parse_served_name)]
    served_model_name: String,
    #[arg(long, value_parser = super::parse_served_name)]
    model_alias: Vec<String>,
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
        devices
            .iter()
            .all(|uuid| uuid.starts_with("GPU-") && !uuid.contains(',')),
        "GLM5 expects GPU UUIDs"
    );
    let checked = Checkpoint::open(&args.model_dir)?;
    let mut chat = ChatTokenizer::load_glm5(&args.model_dir)?;
    let vision = if args.vision {
        let mut layout = ampweave_core::glm5::vision::Layout::inspect(&args.model_dir, &checked)?;
        layout.host_encoder = args.vision_device == super::VisionDevice::Cpu;
        chat = chat.with_glm5_vision(layout.processor.clone(), layout.image_ids)?;
        Some(Arc::new(layout))
    } else {
        None
    };
    let draft_snapshot = (args.mtp_depth == 1).then(|| args.model_dir.clone());
    let draft_sidecar = draft_snapshot
        .as_ref()
        .map(|dir| {
            ampweave_core::glm5::draft::Pack::open(dir, &checked).map(|draft| draft.sidecar_file())
        })
        .transpose()?
        .flatten();
    let end = super::serve_profile::read_end_tokens(&args.model_dir, checked.text.vocab_size)?;
    let fingerprint = match args.snapshot_lock {
        Some(path) => {
            let seal = SnapshotSeal::read(&path)?;
            ensure!(
                [
                    "config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "generation_config.json"
                ]
                .into_iter()
                .chain(checked.weights.files.iter().map(String::as_str))
                .chain(draft_sidecar)
                .chain(args.vision.then_some("processor_config.json"))
                .all(|file| seal.sha256.contains_key(file))
                    && (!args.model_dir.join("chat_template.jinja").exists()
                        || seal.sha256.contains_key("chat_template.jinja")),
                "GLM5 snapshot lock does not cover every enabled model component"
            );
            seal.verify(&args.model_dir)?;
            sha256(&serde_json::to_vec(&seal)?)
        }
        None => sha256(&serde_json::to_vec(&(
            &checked.text,
            &chat.tokenizer_sha256,
            &chat.template_sha256,
            &end,
            args.mtp_depth,
            vision.as_deref().map(|layout| &layout.processor),
        ))?),
    };
    if let Some(layout) = vision.as_ref().filter(|layout| layout.host_encoder) {
        let tower = ampweave_core::vision_cpu::Glm::load(
            &checked.weights,
            layout,
            super::vision_reconstructor(
                devices.first().context("empty GLM5 device set")?,
                &checked.weights,
            ),
        )?;
        chat.cpu_vision = Some(ampweave_core::vision_cpu::Encoder::new(
            tower,
            args.vision_threads.into(),
        )?);
    }
    let chat = Arc::new(chat);
    let model_limit = checked.text.max_position_embeddings;
    let schedule = move |pool| -> Result<Scheduler> {
        let mut scheduler =
            Scheduler::new_paged_recurrent(pool, args.max_running, args.max_context, model_limit)?;
        scheduler.set_chunks(args.idle_chunk, args.mixed_chunk)?;
        Ok(scheduler)
    };
    let mut scheduler = schedule(args.kv_tokens)?;
    let rows = args
        .idle_chunk
        .max(args.mixed_chunk + args.max_running)
        .max(args.max_running * (1 + args.mtp_depth as usize));
    let settings = Settings {
        context: args.max_context,
        pool: args.kv_tokens,
        slots: args.max_running,
        rows,
        vram_limit: super::vram_limit_bytes(args.vram_limit_mib)?,
        draft_snapshot,
        vision,
        transport: match args.transport {
            TransportArg::Host => Transport::Host,
            TransportArg::P2p => Transport::P2p,
            TransportArg::Auto => Transport::Auto,
        },
    };
    super::serve_http(
        SocketAddr::new(args.host, args.port),
        token,
        args.served_model_name,
        args.model_alias,
        args.max_context,
        fingerprint,
        chat,
        move |chat, rx, metrics| {
            metrics.report_startup(StartupStage::Weights, None);
            let mut model =
                Runner::load_with_pool_sizing(&devices, checked, settings, args.auto_kv)?;
            if model.kv_tokens() != args.kv_tokens {
                scheduler = schedule(model.kv_tokens())?;
            }
            metrics.set_transport_links(model.transport_links());
            metrics.report_startup(StartupStage::Warmup, None);
            model.warmup(end[0])?;
            eprintln!(
                "AmpWeave GLM5 placement {}",
                serde_json::to_string(&model.residency)?
            );
            worker::run(model, &chat, &end, scheduler, rx, metrics)
        },
    )
    .await
}
