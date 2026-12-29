use ampweave::worker::{self, StartupStage};
use ampweave_core::{
    chat::ChatTokenizer, flash_next::DecoderLayout, qwen_hybrid::vision::Layout as VisionLayout,
    scheduler::Scheduler, sha256,
};
use ampweave_cuda::native::{
    flash_next::{
        pipeline::{
            AutoKv, DraftExpertPrecision, DraftLimits, Limits, Pipeline, QWEN4_MAX_DRAFT_DEPTH,
            QWEN4_MAX_LOOKUP_DEPTH, Transport,
        },
        serving::Serving,
    },
    inkling_q8::Encoding,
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
    PreferPeer,
    RequirePeer,
}

#[derive(clap::Args)]
pub(super) struct Args {
    #[arg(long)]
    model_dir: PathBuf,
    /// Ordered GPU UUIDs. Defaults to the admitted CUDA_VISIBLE_DEVICES.
    #[arg(long)]
    device: Vec<String>,
    #[arg(long, value_parser = super::parse_served_name)]
    served_model_name: String,
    #[arg(long, value_parser = super::parse_served_name)]
    model_alias: Vec<String>,
    #[command(flatten)]
    allocation: super::ServingAllocation,
    /// Automatically fill the available VRAM with Qwen4 KV; --kv-tokens becomes a minimum.
    #[arg(long, value_parser = super::parse_gpu_memory_utilization)]
    gpu_memory_utilization: Option<f64>,
    /// KV budget per slot when selecting between two and --max-running slots.
    #[arg(long, requires = "gpu_memory_utilization", value_parser = clap::value_parser!(u32).range(1..))]
    auto_slot_tokens: Option<u32>,
    /// Exact prefix quota. By default Qwen4 sizes prefixes and edit checkpoints to VRAM.
    /// Zero disables reuse.
    #[arg(long)]
    prefix_cache_entries: Option<usize>,
    /// Maximum draft depth for the original checkpoint's MTP block.
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=i64::from(QWEN4_MAX_DRAFT_DEPTH)))]
    mtp_depth: u8,
    /// Qwen4 neural draft depth for solo decode inside the first 8192 tokens.
    #[arg(long, requires = "prompt_lookup_depth", value_parser = clap::value_parser!(u8).range(1..=i64::from(QWEN4_MAX_DRAFT_DEPTH)))]
    short_mtp_depth: Option<u8>,
    /// Use matches in the request's prompt instead of MTP when available.
    #[arg(long)]
    prompt_lookup: bool,
    /// Enable prompt lookup with this verifier depth while keeping MTP depth unchanged.
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=i64::from(QWEN4_MAX_LOOKUP_DEPTH)))]
    prompt_lookup_depth: Option<u8>,
    /// With MTP enabled, also try exact matches in the request's generated text.
    #[arg(long)]
    generated_lookup: bool,
    /// Use INT8 to score Qwen4 MTP proposals. Target verification keeps the original head.
    #[arg(long)]
    int8_draft_head: bool,
    /// Use INT8 for Qwen4's routed draft experts, while retaining the original target.
    #[arg(long)]
    int8_draft_experts: bool,
    /// Use fixed-order projections and attention even when MTP is disabled.
    #[arg(long)]
    stable_matmul: bool,
    /// Disable automatic Qwen4 kernel selection; explicit flags still apply.
    #[arg(long)]
    no_auto_kernels: bool,
    /// Trial: split narrow FP16 projections in a fixed order using 16 MiB per GPU.
    #[arg(long)]
    partitioned_projections: bool,
    /// Stage eligible FP16 weight tiles ahead of computation in fixed accumulation order.
    #[arg(long, conflicts_with = "partitioned_projections")]
    prefetched_projections: bool,
    /// Trial: batch recurrent updates and parallelize prompt convolution on Qwen4 MoE.
    #[arg(long)]
    recurrent_fast_path: bool,
    /// Use narrow FP16 tiles for small batches. Also enabled by Qwen4 prefetch.
    #[arg(long, conflicts_with = "partitioned_projections")]
    thin_projections: bool,
    /// Trial: fuse the fixed-order up projection with residual stream mixing.
    #[arg(long)]
    fused_residual_mix: bool,
    /// Trial: pair routed expert gate and up launches for eligible small batches.
    #[arg(long)]
    paired_expert_projections: bool,
    /// Keep draft verification active while other requests prefill.
    #[arg(long)]
    mixed_draft: bool,
    /// Sampling temperature for thinking requests that omit temperature.
    #[arg(long)]
    default_thinking_temperature: Option<f64>,
    /// Nucleus probability for thinking requests that omit top_p.
    #[arg(long)]
    default_thinking_top_p: Option<f64>,
    /// Top-k cutoff for thinking requests that omit top_k.
    #[arg(long)]
    default_thinking_top_k: Option<u32>,
    /// Trial: use the original packed weights directly in fixed-order projections.
    #[arg(long)]
    packed_fixed_projections: bool,
    /// Retain reconstructed FP16 recurrent QKV weights on the two Flash Next SM80 ranks.
    #[arg(long, conflicts_with_all = ["gpu_memory_utilization", "packed_fixed_projections", "partitioned_projections"])]
    resident_recurrent_qkv: bool,
    /// Also retain the reconstructed recurrent output projection on both ranks.
    #[arg(long, requires = "resident_recurrent_qkv")]
    resident_recurrent_output: bool,
    #[arg(long)]
    vision: bool,
    /// Run the image tower on the CPU (default) or on the input CUDA device.
    #[arg(long, value_enum, default_value = "cpu", requires = "vision")]
    vision_device: super::VisionDevice,
    /// Maximum CPU workers for image projection.
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u8).range(1..=64))]
    vision_threads: u8,
    #[arg(long, value_enum, default_value = "prefer-peer")]
    transport: Link,
    #[arg(long, default_value_t = 2048)]
    reserve_mib: u64,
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
    let thinking_sampling = ampweave::http::ThinkingSamplingDefaults::new(
        args.default_thinking_temperature,
        args.default_thinking_top_p,
    )?
    .with_top_k(args.default_thinking_top_k);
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
        "Flash Next device selection requires GPU UUIDs"
    );
    let model = DecoderLayout::read(&args.model_dir)?;
    ensure!(
        !args.recurrent_fast_path || model.is_qwen4_moe(),
        "--recurrent-fast-path requires Qwen4 MoE"
    );
    ensure!(
        !args.int8_draft_head || (model.is_qwen4_moe() && args.mtp_depth > 0),
        "--int8-draft-head requires Qwen4 MoE with MTP enabled"
    );
    ensure!(
        !args.int8_draft_experts || (model.is_qwen4_moe() && args.mtp_depth > 0),
        "--int8-draft-experts requires Qwen4 MoE with MTP enabled"
    );
    let vision = args
        .vision
        .then(|| -> Result<_> {
            let archive = model.open_weights(&args.model_dir)?;
            VisionLayout::inspect_flash_next(&args.model_dir, &model.text, &archive)
        })
        .transpose()?;
    let mut chat = if model.is_qwen4_moe() {
        ChatTokenizer::load_qwen4(&args.model_dir)?
    } else {
        ChatTokenizer::load_qwen_hybrid(&args.model_dir)?
    };
    if let Some(layout) = &vision {
        chat = chat.with_qwen_vision(layout.processor.clone(), layout.special_ids)?;
        if args.vision_device == super::VisionDevice::Cpu {
            let weights = model.open_weights(&args.model_dir)?;
            let tower = ampweave_core::vision_cpu::Qwen::load(
                &weights,
                layout,
                super::vision_reconstructor(&devices[0], &weights),
            )?;
            chat.cpu_vision = Some(ampweave_core::vision_cpu::Encoder::new(
                tower,
                args.vision_threads.into(),
            )?);
        }
    }
    let end = super::serve_profile::read_end_tokens(&args.model_dir, model.text.vocab_size)?;
    let thin_projections =
        args.thin_projections || (args.prefetched_projections && model.is_qwen4_moe());
    // Verification must use the same arithmetic as single-token decode.
    let stable_matmul = args.stable_matmul
        || args.mtp_depth > 0
        || args.partitioned_projections
        || args.prefetched_projections
        || thin_projections
        || args.fused_residual_mix
        || args.packed_fixed_projections;
    ensure!(
        !args.resident_recurrent_qkv
            || (!model.is_qwen4_moe() && stable_matmul && devices.len() == 2),
        "--resident-recurrent-qkv requires Flash Next with two GPUs and fixed-order matmul"
    );
    // Do not change projection precision or override an explicitly selected alternative.
    let auto_exact = model.is_qwen4_moe()
        && stable_matmul
        && !args.vision
        && !args.no_auto_kernels
        && !args.prefetched_projections
        && !args.partitioned_projections
        && !args.packed_fixed_projections
        && !args.fused_residual_mix;
    let fingerprint = sha256(&serde_json::to_vec(&(
        &model.text,
        &chat.tokenizer_sha256,
        &chat.template_sha256,
        &end,
        args.mtp_depth,
        stable_matmul,
        args.partitioned_projections,
        args.prefetched_projections,
        thin_projections,
        args.fused_residual_mix,
        args.paired_expert_projections,
        args.mixed_draft,
        args.packed_fixed_projections,
        vision
            .as_ref()
            .map(|l| (&l.config, chat.cpu_vision.is_some())),
    ))?);
    let fingerprint = if args.recurrent_fast_path {
        sha256(&serde_json::to_vec(&(&fingerprint, "recurrent-fast-path"))?)
    } else {
        fingerprint
    };
    let fingerprint = if args.resident_recurrent_qkv {
        sha256(&serde_json::to_vec(&(
            &fingerprint,
            "resident-recurrent-qkv",
        ))?)
    } else {
        fingerprint
    };
    let fingerprint = if args.resident_recurrent_output {
        sha256(&serde_json::to_vec(&(
            &fingerprint,
            "resident-recurrent-output",
        ))?)
    } else {
        fingerprint
    };
    let fingerprint = if args.int8_draft_head {
        sha256(&serde_json::to_vec(&(&fingerprint, "int8-draft-head"))?)
    } else {
        fingerprint
    };
    let fingerprint = if args.int8_draft_experts {
        sha256(&serde_json::to_vec(&(&fingerprint, "int8-draft-experts"))?)
    } else {
        fingerprint
    };
    let fingerprint = if auto_exact {
        sha256(&serde_json::to_vec(&(
            &fingerprint,
            "qwen4-auto-exact-sm80-v7",
        ))?)
    } else {
        fingerprint
    };
    let a = args.allocation;
    let tune_prefill = a.idle_chunk.is_none() && auto_exact;
    let auto_kv = args.gpu_memory_utilization.map(|utilization| AutoKv {
        utilization,
        tokens_per_slot: args.auto_slot_tokens.map(|tokens| tokens as usize),
    });
    ensure!(
        auto_kv.is_none() || model.is_qwen4_moe(),
        "--gpu-memory-utilization requires Qwen4 MoE"
    );
    let slots =
        Serving::state_slots_with_prefixes(a.max_running, args.prefix_cache_entries.unwrap_or(0))?;
    let scheduler = if model.is_qwen4_moe() {
        Scheduler::new_qwen4
    } else {
        Scheduler::new_paged_recurrent
    };
    let model_limit = model.text.max_position_embeddings;
    // Validate the requested scheduler options before touching the GPU.
    scheduler(
        a.kv_tokens,
        a.max_running,
        if auto_kv.is_some() {
            a.max_context.min(a.kv_tokens)
        } else {
            a.max_context
        },
        model_limit,
    )?
    .set_chunks(a.idle_chunk(), a.mixed_chunk)?;
    let mtp_depth = usize::from(args.mtp_depth);
    ensure!(
        args.short_mtp_depth.is_none_or(|short| model.is_qwen4_moe()
            && mtp_depth > 0
            && args.prompt_lookup_depth.is_some_and(|d| d >= short)),
        "short MTP needs Qwen4, enabled MTP and sufficient lookup depth"
    );
    let lookup_depth = (mtp_depth > 0)
        .then(|| {
            args.prompt_lookup_depth
                .map(usize::from)
                .or((args.prompt_lookup || args.generated_lookup).then_some(mtp_depth))
        })
        .flatten();
    let draft_depth = mtp_depth.max(lookup_depth.unwrap_or(0));
    let limits = Limits {
        context: a.max_context,
        pool: a.kv_tokens,
        rows: Limits::serving_batch_rows(
            a.idle_chunk(),
            a.mixed_chunk,
            a.max_running,
            draft_depth,
            args.mixed_draft,
        ),
        slots,
        rewind: draft_depth,
        cache_encoding: Encoding::Rotated,
        partitioned_projections: args.partitioned_projections,
        vision: args.vision,
        draft: (draft_depth != 0).then_some(DraftLimits {
            active_slots: a.max_running,
            depth: draft_depth,
            int8_head: args.int8_draft_head,
            expert_precision: if args.int8_draft_experts {
                DraftExpertPrecision::Int8
            } else {
                DraftExpertPrecision::Original
            },
        }),
        reserve_bytes: args
            .reserve_mib
            .checked_mul(1 << 20)
            .context("Flash Next reserve overflow")?,
        workspace_bytes: 1 << 30,
        vram_limit_bytes: super::vram_limit_bytes(a.vram_limit_mib)?,
    };
    let transport = match args.transport {
        Link::Host => Transport::Host,
        Link::PreferPeer => Transport::PreferPeer,
        Link::RequirePeer => Transport::RequirePeer,
    };
    super::serve_http_with_thinking_sampling(
        SocketAddr::new(args.host, args.port),
        token,
        args.served_model_name,
        args.model_alias,
        a.max_context,
        fingerprint,
        Arc::new(chat),
        thinking_sampling,
        move |chat, rx, metrics| {
            metrics.report_startup(StartupStage::Weights, None);
            let (mut pipeline, retained) = Pipeline::load_for_serving_with_vision(
                &args.model_dir,
                &devices,
                limits,
                transport,
                a.max_running,
                args.prefix_cache_entries,
                tune_prefill,
                auto_kv,
                chat.cpu_vision.is_some(),
            )?;
            metrics.set_transport_links(pipeline.transport_links());
            let (pool, context, active) = pipeline.serving_capacity(retained)?;
            let mut scheduler = scheduler(pool, active, context, model_limit)?;
            scheduler.configure_recurrent_prefixes(retained)?;
            pipeline.set_stable_matmul(stable_matmul);
            if args.resident_recurrent_qkv {
                pipeline.enable_resident_recurrent_qkv()?;
            }
            if args.resident_recurrent_output {
                pipeline.enable_resident_recurrent_output()?;
            }
            let auto_kernels = auto_exact && pipeline.supports_qwen4_auto_kernels();
            let idle_chunk = if tune_prefill && auto_kernels {
                pipeline.recommended_idle_chunk()
            } else {
                a.idle_chunk()
            };
            scheduler.set_chunks(idle_chunk, a.mixed_chunk)?;
            if auto_kv.is_some() {
                eprintln!("AmpWeave automatic KV: {pool} tokens, {active} slots, {context} context, {idle_chunk} prefill rows");
            }
            let mut model = Serving::new_with_retention(pipeline, active, retained)?;
            if let Some(lookup_depth) = lookup_depth {
                model.enable_prompt_lookup(mtp_depth, lookup_depth, args.generated_lookup)?;
                if let Some(depth) = args.short_mtp_depth {
                    model.set_short_mtp_depth(usize::from(depth))?;
                }
            }
            model.select_prefetched_projections(args.prefetched_projections || auto_kernels)?;
            if args.recurrent_fast_path || auto_kernels {
                model.select_qwen4_recurrent(true)?;
            }
            model.select_thin_projections(thin_projections || auto_kernels)?;
            model.select_fused_residual_mix(args.fused_residual_mix)?;
            model
                .select_paired_expert_projections(args.paired_expert_projections || auto_kernels)?;
            model.select_mixed_draft(args.mixed_draft);
            model.select_packed_projections(args.packed_fixed_projections)?;
            metrics.report_startup(StartupStage::Warmup, None);
            model.warmup(end[0])?;
            worker::run(model, &chat, &end, scheduler, rx, metrics)
        },
    )
    .await
}
