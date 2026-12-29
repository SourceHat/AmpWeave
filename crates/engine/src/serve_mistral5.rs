use ampweave::worker::{self, StartupStage};
use ampweave_core::{chat::ChatTokenizer, gguf::Archive, scheduler::Scheduler, sha256};
use ampweave_cuda::native::{Gpu, mistral5::Runner};
use anyhow::{Context, Result, ensure};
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
    /// Enable the CPU Pixtral encoder embedded after the language GGUF.
    #[arg(long)]
    vision: bool,
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u8).range(1..=64))]
    vision_threads: u8,
    #[arg(long)]
    device: Option<String>,
    #[arg(long)]
    max_context: usize,
    /// Cap total prompt and generated tokens below the internal cache ceiling.
    #[arg(long)]
    request_context: Option<usize>,
    #[arg(long)]
    kv_tokens: usize,
    /// Size KV after model loading, reserving this additional device headroom in MiB.
    #[arg(long)]
    auto_kv_reserve_mib: Option<u64>,
    #[arg(long)]
    max_running: usize,
    #[arg(long, value_enum, default_value = "f16")]
    cache_mode: CacheArg,
    /// Verify one embedded MTP proposal per eligible greedy or sampled decode step.
    #[arg(long)]
    mtp: bool,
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
    #[arg(long, requires_all = ["nemosand_token_map", "nemosand_engram", "nemosand_adapter_dir", "nemosand_donor_tokenizer_dir"])]
    nemosand_meta: Option<PathBuf>,
    #[arg(long)]
    nemosand_token_map: Option<PathBuf>,
    #[arg(long)]
    nemosand_engram: Option<PathBuf>,
    #[arg(long)]
    nemosand_adapter_dir: Option<PathBuf>,
    #[arg(long)]
    nemosand_donor_tokenizer_dir: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "true-hash")]
    nemosand_mode: NemoSandArg,
    #[arg(long, default_value_t = 42)]
    nemosand_seed: u64,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum CacheArg {
    F32,
    F16,
    Fp8KvFp16Dsa,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum NemoSandArg {
    TrueHash,
    ShuffledHash,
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
        args.device
            .as_deref()
            .is_none_or(|d| d.starts_with("GPU-") && !d.contains(',')),
        "--device must be one GPU UUID"
    );
    let request_context = args.request_context.unwrap_or(args.max_context);
    ensure!(
        (1..=args.max_context).contains(&request_context),
        "--request-context must be positive and at most --max-context"
    );
    let archive = Arc::new(Archive::open(&args.model_file)?);
    let config = archive.mistral5_config()?;
    ensure!(
        args.max_context <= config.context_length,
        "--max-context exceeds the model context length"
    );
    let fingerprint = sha256(&serde_json::to_vec(&(archive.digest()?, &config))?);
    let mut chat = match args.tokenizer_dir {
        Some(dir) => ChatTokenizer::load_mistral5(&dir)?,
        None => ChatTokenizer::load_mistral5_gguf(&archive)?,
    };
    if args.vision {
        let tower =
            ampweave_core::vision_cpu::mistral5::Pixtral::load(&archive, config.hidden_size)?;
        chat = chat.with_mistral5_vision(ampweave_core::vision_cpu::Encoder::new(
            tower,
            args.vision_threads.into(),
        )?)?;
    }
    let chat = Arc::new(chat);
    let eos = archive
        .unsigned("tokenizer.ggml.eos_token_id")?
        .or_else(|| chat.id("</s>"))
        .context("missing Mistral EOS token")?;
    let mut scheduler = Scheduler::new_mistral5(
        args.kv_tokens,
        args.max_running,
        request_context,
        config.context_length,
    )?;
    scheduler.set_chunks(args.idle_chunk, args.mixed_chunk)?;
    let uuid = args
        .device
        .clone()
        .or_else(|| std::env::var("CUDA_VISIBLE_DEVICES").ok())
        .context("supply --device or CUDA_VISIBLE_DEVICES")?;
    let context = args.max_context;
    let slots = args.max_running;
    let cache_mode = match args.cache_mode {
        CacheArg::F32 => ampweave_core::gguf::mistral5::CacheMode::F32,
        CacheArg::F16 => ampweave_core::gguf::mistral5::CacheMode::F16,
        CacheArg::Fp8KvFp16Dsa => ampweave_core::gguf::mistral5::CacheMode::Fp8KvFp16Dsa,
    };
    let sand_meta = args.nemosand_meta.clone();
    let sand_map = args.nemosand_token_map.clone();
    let sand_file = args.nemosand_engram.clone();
    let sand_adapter = args.nemosand_adapter_dir.clone();
    let sand_donor_tokenizer_dir = args.nemosand_donor_tokenizer_dir.clone();
    let sand_mode = match args.nemosand_mode {
        NemoSandArg::TrueHash => ampweave_cuda::native::nemosand::Mode::TrueHash,
        NemoSandArg::ShuffledHash => ampweave_cuda::native::nemosand::Mode::ShuffledHash,
    };
    let sand_seed = args.nemosand_seed;
    super::serve_http(
        SocketAddr::new(args.host, args.port),
        token,
        args.served_model_name,
        args.model_alias,
        request_context,
        fingerprint,
        chat.clone(),
        move |chat, rx, metrics| {
            metrics.report_startup(StartupStage::Weights, None);
            let gpu = Gpu::open_ampweave(&uuid)?;
            let sand = match (
                sand_meta.as_ref(),
                sand_map.as_ref(),
                sand_file.as_ref(),
                sand_adapter.as_ref(),
            ) {
                (Some(meta), Some(map), Some(file), Some(adapter)) => {
                    Some(ampweave_cuda::native::nemosand::Runtime::load(
                        &gpu, meta, map, file, adapter, sand_mode, sand_seed,
                    )?)
                }
                _ => None,
            };
            let donor = sand_donor_tokenizer_dir
                .as_ref()
                .map(|dir| ChatTokenizer::load_deepseek41_1214(dir))
                .transpose()?
                .map(Arc::new);
            let mut model = Runner::load(
                gpu,
                &archive,
                context,
                slots,
                cache_mode,
                sand,
                Some(chat.clone()),
                donor,
            )?;
            if args.mtp {
                model.enable_mtp()?;
            }
            if let Some(reserve) = super::vram_limit_bytes(args.auto_kv_reserve_mib)? {
                let pool = model.shared_pool_tokens(reserve)?;
                ensure!(
                    pool >= args.kv_tokens,
                    "Mistral KV fits {pool} tokens, below the requested floor"
                );
                scheduler =
                    Scheduler::new_mistral5(pool, slots, request_context, config.context_length)?;
                scheduler.set_chunks(args.idle_chunk, args.mixed_chunk)?;
            }
            metrics.report_startup(StartupStage::Warmup, None);
            worker::run(model, &chat, &[eos], scheduler, rx, metrics)
        },
    )
    .await
}
