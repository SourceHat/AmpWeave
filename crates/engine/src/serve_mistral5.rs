use ampweave::worker::{self, StartupStage};
use ampweave_core::{chat::ChatTokenizer, gguf::Archive, scheduler::Scheduler, sha256};
use ampweave_cuda::native::{Gpu, mistral5::Runner};
use anyhow::{Result, ensure};
use std::{
    net::{IpAddr, SocketAddr},
    path::PathBuf,
    sync::Arc,
};

#[derive(clap::Args)]
pub(super) struct Args {
    #[arg(long)]
    model_file: PathBuf,
    #[arg(long)]
    tokenizer_dir: Option<PathBuf>,
    #[arg(long)]
    device: String,
    #[arg(long)]
    max_context: usize,
    #[arg(long)]
    kv_tokens: usize,
    #[arg(long)]
    max_running: usize,
    #[arg(long, value_enum, default_value = "f16")]
    cache_mode: CacheArg,
    #[arg(long, default_value_t = 512)]
    idle_chunk: usize,
    #[arg(long, default_value_t = 256)]
    mixed_chunk: usize,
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

#[derive(Clone, Copy, clap::ValueEnum)]
enum CacheArg {
    F32,
    F16,
    Fp8KvFp16Dsa,
}

pub(super) async fn serve(args: Args) -> Result<()> {
    let token = std::env::var(&args.api_token_env)
        .ok()
        .filter(|x| !x.is_empty());
    ensure!(
        args.host.is_loopback() || token.is_some() || args.allow_unauthenticated,
        "non-loopback serving requires an API token or --allow-unauthenticated"
    );
    ensure!(
        args.device.starts_with("GPU-") && !args.device.contains(','),
        "--device must be one GPU UUID"
    );
    let archive = Arc::new(Archive::open(&args.model_file)?);
    let config = archive.mistral5_config()?;
    let fingerprint = sha256(&serde_json::to_vec(&(archive.digest()?, &config))?);
    let chat = Arc::new(match args.tokenizer_dir {
        Some(dir) => ChatTokenizer::load_mistral5(&dir)?,
        None => ChatTokenizer::load_mistral5_gguf(&archive)?,
    });
    let mut scheduler = Scheduler::new_paged_recurrent(
        args.kv_tokens,
        args.max_running,
        args.max_context,
        config.context_length,
    )?;
    scheduler.set_chunks(args.idle_chunk, args.mixed_chunk)?;
    let uuid = args.device.clone();
    let context = args.max_context;
    let slots = args.max_running;
    let cache_mode = match args.cache_mode {
        CacheArg::F32 => ampweave_core::gguf::mistral5::CacheMode::F32,
        CacheArg::F16 => ampweave_core::gguf::mistral5::CacheMode::F16,
        CacheArg::Fp8KvFp16Dsa => ampweave_core::gguf::mistral5::CacheMode::Fp8KvFp16Dsa,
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
            let gpu = Gpu::open_ampweave(&uuid)?;
            let model = Runner::load(gpu, &archive, context, slots, cache_mode)?;
            metrics.report_startup(StartupStage::Warmup, None);
            worker::run(model, &chat, &[], scheduler, rx, metrics)
        },
    )
    .await
}
