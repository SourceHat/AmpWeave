use ampweave::worker::{self, StartupStage};
use ampweave_core::{
    chat::ChatTokenizer,
    glm5::placement::Budget,
    mimo::{Checkpoint, vision::Layout},
    scheduler::Scheduler,
    sha256,
};
use ampweave_cuda::native::mimo::{
    rank::Limits,
    runner::{Runner, Transport},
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
    Auto,
    P2p,
    Host,
}

#[derive(clap::Args)]
pub(super) struct Args {
    #[arg(long)]
    model_dir: PathBuf,
    /// Ordered GPU UUID, repeatable; defaults to the admitted CUDA_VISIBLE_DEVICES.
    #[arg(long)]
    device: Vec<String>,
    #[arg(long, value_parser = super::parse_served_name)]
    served_model_name: String,
    #[arg(long, value_parser = super::parse_served_name)]
    model_alias: Vec<String>,
    #[command(flatten)]
    allocation: super::ServingAllocation,
    /// Use the original first MOPD head for one greedy proposal.
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=1))]
    mtp_depth: u8,
    /// Verify and use peer copies per link; require all links with p2p.
    #[arg(long, value_enum, default_value = "auto")]
    transport: Link,
    /// Load the checkpoint's original image tower.
    #[arg(long)]
    vision: bool,
    /// Project images on the host by default; use CUDA to trade VRAM for latency.
    #[arg(long, value_enum, default_value = "cpu", requires = "vision")]
    vision_device: super::VisionDevice,
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u8).range(1..=64))]
    vision_threads: u8,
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
    let pack = Checkpoint::open(&args.model_dir)?;
    let mut chat = ChatTokenizer::load_mimo(&args.model_dir)?;
    let vision = if args.vision {
        let mut layout = Layout::inspect(&args.model_dir, &pack)?;
        layout.host_encoder = args.vision_device == super::VisionDevice::Cpu;
        chat = chat.with_qwen_vision(layout.processor.clone(), layout.image_ids)?;
        if layout.host_encoder {
            let tower = ampweave_core::vision_cpu::Mimo::load(&pack.weights, &layout)?;
            chat.cpu_vision = Some(ampweave_core::vision_cpu::Encoder::new(
                tower,
                args.vision_threads.into(),
            )?);
        }
        Some(Arc::new(layout))
    } else {
        None
    };
    let chat = Arc::new(chat);
    let end = super::serve_profile::read_end_tokens(&args.model_dir, pack.layout.vocab_size)?;
    let fingerprint = sha256(&serde_json::to_vec(&(
        &pack.layout,
        &chat.tokenizer_sha256,
        &chat.template_sha256,
        &end,
        args.mtp_depth,
        vision.as_deref(),
    ))?);
    let a = args.allocation;
    let mut scheduler = Scheduler::new_paged_recurrent(
        a.kv_tokens,
        a.max_running,
        a.max_context,
        pack.layout.context,
    )?;
    scheduler.set_chunks(a.idle_chunk(), a.mixed_chunk)?;
    let limits = Limits {
        rows: a.idle_chunk().max(a.mixed_chunk),
        state_slots: Serving::state_slots(a.max_running),
        pool_tokens: a.kv_tokens,
        packed_decode: true,
        draft: args.mtp_depth == 1,
    };
    let cap = super::vram_limit_bytes(a.vram_limit_mib)?.unwrap_or(u64::MAX);
    let budgets = vec![
        Budget {
            available: cap,
            fixed: 2 << 30
        };
        devices.len()
    ];
    let transport = match args.transport {
        Link::Auto => Transport::Auto,
        Link::P2p => Transport::P2p,
        Link::Host => Transport::Host,
    };
    super::serve_http(
        SocketAddr::new(args.host, args.port),
        token,
        args.served_model_name,
        args.model_alias,
        a.max_context,
        fingerprint,
        chat,
        move |chat, rx, metrics| {
            metrics.report_startup(StartupStage::Weights, None);
            let runner =
                Runner::load_with_transport(&devices, pack, limits, &budgets, vision, transport)?;
            metrics.set_transport_links(runner.transport_links());
            let model = Serving::new(runner, a.max_running, a.max_context);
            metrics.report_startup(StartupStage::Warmup, None);
            model.warmup(end[0])?;
            worker::run(model, &chat, &end, scheduler, rx, metrics)
        },
    )
    .await
}
