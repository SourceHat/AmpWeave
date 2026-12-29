#[cfg(feature = "native")]
use ampweave::worker::StartupStage;
use ampweave_core::model::{Snapshot, SnapshotSeal};
use anyhow::{Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use serde_json::json;
use std::{
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::PathBuf,
};

mod serve_profile;
use serve_profile::ServeOptions;

#[cfg(feature = "native")]
mod serve_deepseek;
#[cfg(feature = "native")]
mod serve_flash_next;
#[cfg(feature = "native")]
mod serve_glm5;
#[cfg(feature = "native")]
mod serve_hy4;
#[cfg(feature = "native")]
mod serve_image;
#[cfg(feature = "native")]
mod serve_mimo;
#[cfg(feature = "native")]
mod serve_minimax_h3_image;
#[cfg(feature = "native")]
mod serve_mistral5;
#[cfg(feature = "native")]
mod serve_qwen_image;
#[cfg(feature = "native")]
mod serve_wan;
#[cfg(feature = "native")]
mod trace;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum VisionDevice {
    Cpu,
    Cuda,
}

#[cfg(feature = "native")]
fn vision_reconstructor<'a>(
    device: &'a str,
    weights: &'a ampweave_core::model::WeightArchive,
) -> impl FnMut(&str, usize, usize) -> Result<Vec<u16>> + 'a {
    use ampweave_cuda::native::{Gpu, exl3::PackedLinear};
    let mut staging = None;
    move |name, input, output| {
        if staging.is_none() {
            staging = Some(Gpu::open_ampweave(device)?);
        }
        let gpu = staging.as_ref().expect("initialized vision staging device");
        let packed = PackedLinear::load(gpu, weights, name, input, output)?;
        let mut dense = gpu.zeros(input * output)?;
        packed.reconstruct(gpu, &mut dense, 0..output)?;
        gpu.download(&dense)
    }
}

#[derive(Parser)]
#[command(version, about = "AmpWeave native inference engine")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[cfg(feature = "native")]
#[derive(clap::Args)]
struct ServingAllocation {
    #[arg(long)]
    max_context: usize,
    #[arg(long)]
    kv_tokens: usize,
    #[arg(long)]
    max_running: usize,
    /// Prefill rows when no decode is active. Qwen4 can choose a larger default.
    #[arg(long)]
    idle_chunk: Option<usize>,
    #[arg(long, default_value_t = 256)]
    mixed_chunk: usize,
    #[arg(long)]
    vram_limit_mib: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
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

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum MistralCacheMode {
    F32,
    F16,
    #[value(name = "fp8_kv_fp16_dsa")]
    Fp8KvFp16Dsa,
}

#[cfg(feature = "native")]
#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum NemoSandMode {
    #[value(name = "true-hash")]
    TrueHash,
    #[value(name = "shuffled-hash")]
    ShuffledHash,
}

impl MistralCacheMode {
    fn core(self) -> ampweave_core::gguf::mistral5::CacheMode {
        use ampweave_core::gguf::mistral5::CacheMode;
        match self {
            Self::F32 => CacheMode::F32,
            Self::F16 => CacheMode::F16,
            Self::Fp8KvFp16Dsa => CacheMode::Fp8KvFp16Dsa,
        }
    }
}

#[cfg(feature = "native")]
impl Projection {
    fn mode(self) -> ampweave_cuda::runner::ProjectionMode {
        use ampweave_cuda::runner::ProjectionMode;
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
        layout: ampweave_core::model::Layout,
    ) -> Result<ampweave_cuda::native::Gpu> {
        let gpu = ampweave_cuda::native::Gpu::open_released(device)?;
        self.configure_gpu(&gpu, layout)?;
        Ok(gpu)
    }

    fn configure_gpu(
        self,
        gpu: &ampweave_cuda::native::Gpu,
        layout: ampweave_core::model::Layout,
    ) -> Result<()> {
        if matches!(self, Self::EagerFp32) {
            ensure!(
                layout == ampweave_core::model::Layout::Awq,
                "eager-fp32 requires the AWQ layout"
            );
            gpu.full_precision_reduction(true)?;
        }
        Ok(())
    }
}

#[derive(Subcommand)]
enum Command {
    Doctor {
        /// Report compiled CUDA targets without probing devices.
        #[arg(long)]
        build_only: bool,
    },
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
    /// Inspect an EXL3 hybrid model's layout and cache geometry.
    InspectHybrid {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        snapshot_lock: Option<PathBuf>,
        /// Verify the optional SenseNova vision tensor geometry too.
        #[arg(long)]
        vision: bool,
    },
    /// Inspect a GGUF checkpoint's tensor layout without loading its weights.
    InspectGguf {
        #[arg(long)]
        file: PathBuf,
    },
    /// Inspect Mistral 5 GGUF geometry and tensor inventory without loading CUDA.
    InspectMistral5 {
        #[arg(long)]
        file: PathBuf,
    },
    /// Validate a NemoSand Engram sidecar and print its hash geometry.
    #[cfg(feature = "native")]
    InspectNemoSand {
        #[arg(long)]
        meta: PathBuf,
        #[arg(long)]
        token_map: PathBuf,
        #[arg(long)]
        engram: PathBuf,
        #[arg(long, default_value_t = 0)]
        slot: usize,
        #[arg(long, value_enum, default_value = "true-hash")]
        mode: NemoSandMode,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Plan Mistral 5 cache and prefill memory from GGUF geometry.
    PlanMistral5Memory {
        #[arg(long)]
        file: PathBuf,
        #[arg(long)]
        context: usize,
        #[arg(long, default_value_t = 2048)]
        prefill_chunk: usize,
        #[arg(long, value_enum, default_value_t = MistralCacheMode::F16)]
        cache_mode: MistralCacheMode,
        #[arg(long)]
        ssd_streaming: bool,
    },
    /// Inspect a Clef or RLCD GGUF and its SystemOne decision geometry.
    InspectClef {
        #[arg(long)]
        file: PathBuf,
    },
    /// Inspect a GLM5 Next EXL3 pack without opening a GPU context.
    InspectGlm5 {
        #[arg(long)]
        model_dir: PathBuf,
        /// Inspect the native MTP layer instead of the text trunk.
        #[arg(long)]
        draft: bool,
        /// Inspect the vision checkpoint instead of the text trunk.
        #[arg(long, conflicts_with = "draft")]
        vision: bool,
    },
    /// Inspect the original MiMo V2 EXL3 text and MTP checkpoint layout.
    InspectMimo {
        #[arg(long)]
        model_dir: PathBuf,
        /// Inspect the original MiMo vision tower, without opening CUDA.
        #[arg(long)]
        vision: bool,
    },
    /// Inspect the Qwen4 MoE or Flash Next n-gram table without mapping it into RAM.
    #[command(visible_alias = "inspect-qwen4")]
    InspectFlashNext {
        #[arg(long)]
        model_dir: PathBuf,
        /// Inspect the original Flash Next vision tower without opening CUDA.
        #[arg(long)]
        vision: bool,
    },
    /// Inspect the original Qwen Image 2.1 components without opening CUDA.
    InspectQwenImage {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long, requires = "latent_tokens")]
        steps: Option<usize>,
        #[arg(long, requires = "steps")]
        latent_tokens: Option<usize>,
    },
    /// Inspect an original Wan 2.2 A14B expert pair without allocating GPU memory.
    InspectWan {
        #[arg(long)]
        high_noise: PathBuf,
        #[arg(long)]
        low_noise: PathBuf,
        #[arg(long)]
        image_to_video: bool,
        #[arg(long, default_value_t = 40)]
        steps: usize,
        #[arg(long, requires = "split_sigma")]
        shift: Option<f32>,
        #[arg(long, requires = "shift")]
        split_sigma: Option<f64>,
    },
    /// Estimate native DeepSeek weights and physical cache placement without CUDA.
    InspectDeepseek {
        #[arg(long)]
        model_dir: PathBuf,
        /// Include the DSpark drafter in FITQ placement.
        #[arg(long)]
        dspark: bool,
        /// Account for an external EXL3 drafter in place of embedded MTP.
        #[arg(long, requires = "dspark")]
        dspark_model_dir: Option<PathBuf>,
        /// Estimate FITQ placement from the manifest before all shards arrive.
        #[arg(long, conflicts_with = "verify_fitq")]
        manifest_only: bool,
        /// Verify all FITQ shard bytes as well as metadata.
        #[arg(long)]
        verify_fitq: bool,
        #[arg(long)]
        kv_tokens: usize,
        #[arg(long)]
        max_context: usize,
        #[arg(long)]
        state_slots: usize,
        #[arg(long)]
        batch_rows: usize,
        #[arg(long, required = true)]
        rank_budget_mib: Vec<u64>,
        #[arg(long, default_value_t = 2048)]
        workspace_mib: u64,
    },
    /// Inspect original HY4 text, expert and Engram packages without opening CUDA.
    InspectHy4 {
        #[arg(long)]
        fixed_dir: PathBuf,
        #[arg(long)]
        expert_dir: PathBuf,
        #[arg(long)]
        engram_manifest: PathBuf,
        /// Original optional DFly2-B6 asset directory.
        #[arg(long)]
        draft_dir: Option<PathBuf>,
        /// Estimate placement at the requested shared Q8 capacity.
        #[arg(long, requires = "rank_budget_mib")]
        kv_tokens: Option<usize>,
        /// Usable VRAM on each rank, after the desired reserve. Repeat per rank.
        #[arg(long, requires = "kv_tokens")]
        rank_budget_mib: Vec<u64>,
        /// Rank workspace allowance, included in the placement estimate.
        #[arg(long, default_value_t = 2048)]
        workspace_mib: u64,
        /// Total per-request and saved prefix state slots, for the estimate.
        #[arg(long, default_value_t = 1)]
        state_slots: usize,
    },
    /// Serve a GLM5 Next EXL3 checkpoint with optional MTP and image input.
    #[cfg(feature = "native")]
    ServeGlm5(serve_glm5::Args),
    /// Serve a MiMo V2 EXL3 checkpoint with the native text pipeline.
    #[cfg(feature = "native")]
    ServeMimo(serve_mimo::Args),
    /// Serve the original Flash Next EXL3 checkpoint with native QSA and optional MTP.
    #[cfg(feature = "native")]
    #[command(visible_alias = "serve-qwen4")]
    ServeFlashNext(serve_flash_next::Args),
    /// Serve DeepSeek V4.1 EXL3 or FITQ v2 text with Engram and optional DSpark.
    #[cfg(feature = "native")]
    ServeDeepseek(serve_deepseek::Args),
    /// Serve a Mistral 5 GGUF with AmpWeave's native hybrid runner.
    #[cfg(feature = "native")]
    ServeMistral5(serve_mistral5::Args),
    #[cfg(feature = "native")]
    /// Serve an original HY4 Flash target with AmpWeave.
    ServeHy4(serve_hy4::Args),
    /// Serve MiniMax H3 still image generation with the native renderer.
    #[cfg(feature = "native")]
    ServeMinimaxH3Image(serve_minimax_h3_image::Args),
    /// Serve the original Qwen Image 2.1 BF16 generator and editor.
    #[cfg(feature = "native")]
    ServeQwenImage(serve_qwen_image::Args),
    /// Serve original Wan A14B text-to-video and image-to-video experts.
    #[cfg(feature = "native")]
    ServeWan(serve_wan::Args),
    /// Serve native SystemOne decisions from a Clef or RLCD GGUF.
    #[cfg(feature = "native")]
    ServeClef {
        #[arg(long)]
        model_file: PathBuf,
        #[arg(long)]
        model_sha256: String,
        #[arg(long)]
        device: Option<String>,
        #[arg(long, default_value = "127.0.0.1")]
        host: IpAddr,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long, value_parser = parse_served_name)]
        served_model_name: String,
        #[arg(long)]
        max_context: usize,
        #[arg(long, default_value_t = 2048)]
        idle_chunk: usize,
        #[arg(long)]
        vram_limit_mib: Option<u64>,
        /// Use blockwise INT8 tensor core projections for Q8_0 trunk weights.
        #[arg(long)]
        int8_projections: bool,
        #[arg(long, default_value = "AMPWEAVE_API_TOKEN")]
        api_token_env: String,
        #[arg(long)]
        allow_unauthenticated: bool,
    },
    /// Estimate GPU memory for a native Inkling GGUF.
    #[cfg(feature = "native")]
    PlanGgufMemory {
        #[arg(long)]
        model_file: PathBuf,
        #[command(flatten)]
        allocation: ServingAllocation,
    },
    /// Serve an Inkling GGUF with its matching tokenizer directory.
    #[cfg(feature = "native")]
    ServeGguf {
        #[arg(long)]
        model_file: PathBuf,
        #[arg(long)]
        tokenizer_dir: PathBuf,
        #[arg(long)]
        model_sha256: Option<String>,
        #[command(flatten)]
        allocation: ServingAllocation,
        /// Grow the shared pool beyond --kv-tokens within this device memory fraction.
        #[arg(long, value_parser = parse_gpu_memory_utilization)]
        gpu_memory_utilization: Option<f64>,
        /// Matching Inkling checkpoint supplying a host-only image encoder.
        #[arg(long)]
        vision_model_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u8).range(1..=64))]
        vision_threads: u8,
        #[arg(long)]
        device: Option<String>,
        #[arg(long)]
        host: Option<IpAddr>,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long, value_parser = parse_served_name)]
        served_model_name: Option<String>,
        #[arg(long, value_parser = parse_served_name)]
        model_alias: Vec<String>,
        /// Quantize short-batch activations to Q8 for packed GGUF expert and head projection.
        #[arg(long)]
        int8_decode: bool,
        /// Capture pure two-request decode batches in a reusable GPU graph.
        #[arg(long)]
        pair_decode_replay: bool,
        /// Verify up to this many matching prompt tokens during Inkling decode.
        #[arg(long, value_parser = clap::value_parser!(u8).range(1..=8))]
        prompt_lookup_depth: Option<u8>,
        #[arg(long)]
        gpu_greedy: bool,
        #[arg(long)]
        allow_unauthenticated: bool,
        #[arg(long, default_value = "AMPWEAVE_API_TOKEN")]
        api_token_env: String,
    },
    /// Estimate device memory for an Inkling checkpoint without loading weights.
    #[cfg(feature = "native")]
    PlanMemory {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        snapshot_lock: PathBuf,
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
        #[arg(long)]
        vram_limit_mib: Option<u64>,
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
        /// Device for the Inkling or hybrid image tower.
        #[arg(long, value_enum, default_value = "cpu")]
        vision_device: VisionDevice,
        #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u8).range(1..=64))]
        vision_threads: u8,
        /// Verify up to this many matching prompt tokens during Inkling decode.
        #[arg(long, value_parser = clap::value_parser!(u8).range(1..=8))]
        prompt_lookup_depth: Option<u8>,
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        snapshot_lock: PathBuf,
        /// GPU UUID; defaults to the single UUID in CUDA_VISIBLE_DEVICES.
        #[arg(long)]
        device: Option<String>,
        #[arg(long)]
        max_context: usize,
        #[arg(long)]
        max_running: usize,
        #[arg(long)]
        kv_tokens: usize,
        /// Auto-size Inkling KV at startup within this fraction of GPU memory. --kv-tokens is the minimum.
        #[arg(long, value_parser = parse_gpu_memory_utilization)]
        gpu_memory_utilization: Option<f64>,
        /// Optional VRAM ceiling for an AmpWeave model.
        #[arg(long)]
        vram_limit_mib: Option<u64>,
        /// Enable native Qwen hybrid or experimental SenseNova Loop text inference.
        #[arg(long)]
        experimental_hybrid_text: bool,
        /// Try the fused Mul1 projection for one-row Qwen hybrid batches.
        #[arg(long, requires = "experimental_hybrid_text")]
        hybrid_mul1_decode: bool,
        /// Try the packed Mul1 projection for Qwen hybrid batches of two to eight rows.
        #[arg(long, requires = "experimental_hybrid_text")]
        hybrid_mul1_batched: bool,
        /// Keep a Qwen hybrid EXL3 Mul1 output head packed to save VRAM.
        #[arg(long, requires = "experimental_hybrid_text")]
        hybrid_packed_head: bool,
        /// Use segmented FlashInfer prefill for long Qwen hybrid attention, keeping the Q8 cache.
        #[arg(long, requires = "experimental_hybrid_text")]
        hybrid_q8_prefill: bool,
        /// Use packed Q6 KV for a supported SenseNova Loop checkpoint.
        #[arg(
            long,
            requires = "experimental_hybrid_text",
            conflicts_with = "hybrid_q8_prefill"
        )]
        hybrid_q6_cache: bool,
        /// Load the sealed native image tower for a SenseNova Loop checkpoint.
        #[arg(long, requires = "experimental_hybrid_text")]
        hybrid_vision: bool,
        /// Draft this many tokens with the native Qwen MTP layer on greedy decode.
        #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(..=3))]
        mtp_depth: u8,
        /// Rewind rejected proposals from GPU state checkpoints instead of replaying the target.
        #[arg(long, requires_all = ["experimental_hybrid_text", "mtp_depth"])]
        mtp_rewind: bool,
        /// Trial: let greedy Qwen decode draft alongside sampled rows and prefill.
        #[arg(long, requires_all = ["experimental_hybrid_text", "mtp_depth"])]
        hybrid_mixed_draft: bool,
        #[arg(long, hide = true)]
        stream_weights: bool,
        /// Maximum prefill rows while decoding. Inkling also accepts 32 or 64.
        #[arg(long, default_value_t = 256)]
        mixed_chunk: usize,
        /// Optional Inkling batch time target while decoding alongside prefill, in milliseconds.
        #[arg(long, value_parser = clap::value_parser!(u64).range(1..=u64::MAX / 1000))]
        mixed_prefill_target_ms: Option<u64>,
        #[command(flatten)]
        options: ServeOptions,
        #[arg(long, conflicts_with_all = ["host", "port"])]
        bind: Option<SocketAddr>,
        #[arg(long)]
        host: Option<IpAddr>,
        #[arg(long)]
        port: Option<u16>,
        /// Override the checkpoint's public API model ID.
        #[arg(long, value_parser = parse_served_name)]
        served_model_name: Option<String>,
        /// Additional accepted API model IDs; may be repeated.
        #[arg(long, value_parser = parse_served_name)]
        model_alias: Vec<String>,
        /// Allow tokenless serving on an explicitly trusted network.
        #[arg(long)]
        allow_unauthenticated: bool,
        /// Environment variable that holds the serving API token.
        #[arg(long, default_value = "AMPWEAVE_API_TOKEN")]
        api_token_env: String,
    },
}

fn parse_served_name(value: &str) -> std::result::Result<String, String> {
    if value.is_empty() || value.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err("expected a nonempty model ID without spaces or control characters".into());
    }
    Ok(value.to_owned())
}

fn parse_gpu_memory_utilization(value: &str) -> Result<f64, &'static str> {
    match value.parse() {
        Ok(fraction) if fraction > 0.0 && fraction <= 1.0 => Ok(fraction),
        _ => Err("expected a GPU memory fraction greater than zero and at most one"),
    }
}

fn resolve_serve_device(device: Option<String>) -> Result<String> {
    let device = device
        .or_else(|| std::env::var("CUDA_VISIBLE_DEVICES").ok())
        .ok_or_else(|| {
            anyhow::anyhow!("supply --device or one GPU UUID in CUDA_VISIBLE_DEVICES")
        })?;
    ensure!(
        device.starts_with("GPU-") && !device.contains(','),
        "serving requires one GPU UUID"
    );
    Ok(device)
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
#[allow(unused_variables)]
async fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Doctor { build_only } => {
            let devices = (!build_only).then(ampweave_cuda::inventory).transpose()?;
            let inkling = ampweave_cuda::INKLING_ARCHS
                .split(';')
                .filter(|arch| !arch.is_empty())
                .map(|arch| format!("sm_{arch}"))
                .collect::<Vec<_>>();
            let qwen: &[_] = if cfg!(feature = "native") {
                &["sm_80", "sm_120"]
            } else {
                &[]
            };
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "native_build":cfg!(feature = "native"),
                    "kernel_architectures":qwen,"ampweave_architectures":inkling,
                    "cuda_toolkit":"13.1","cudarc":"0.19.10","devices":devices,
                }))?
            );
        }
        Command::InspectHybrid {
            model_dir,
            snapshot_lock,
            vision,
        } => {
            let seal = snapshot_lock
                .map(|path| SnapshotSeal::read(&path))
                .transpose()?;
            let pack = ampweave_core::qwen_hybrid::TextPack::open(&model_dir, seal.as_ref())?;
            let mut projections = std::collections::BTreeMap::<usize, usize>::new();
            for spec in pack.projections.values() {
                *projections.entry(spec.tile_words).or_default() += 1;
            }
            let vision = if vision {
                if let Some(seal) = &seal {
                    ensure!(
                        seal.sha256.contains_key("preprocessor_config.json"),
                        "unsealed vision processor"
                    );
                }
                let layout =
                    ampweave_core::qwen_hybrid::vision::Layout::inspect(&pack, &model_dir)?;
                Some(json!({
                    "config": layout.config,
                    "weight_bytes": layout.weight_bytes,
                    "projection_count": layout.projections.len(),
                    "special_ids": layout.special_ids,
                    "patch_width": layout.config.patch_width(),
                    "padded_intermediate": layout.config.padded_intermediate(),
                    "merged_width": layout.config.merged_width(),
                }))
            } else {
                None
            };
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "layout": pack.architecture.layout(),
                    "weight_payload_verified": seal.is_some(),
                    "layer_count": pack.config.num_hidden_layers,
                    "executed_layer_count": pack.execution.visits().len(),
                    "attention_visits": pack.execution.attention_visits(),
                    "recurrent_visits": pack.execution.recurrent_visits(),
                    "max_context": pack.config.max_position_embeddings,
                    "text_weight_bytes": pack.text_weight_bytes,
                    "packed_embedding": pack.packed_embedding,
                    "mhc": pack.execution.mhc(),
                    "vision": vision,
                    "projection_counts_by_tile_words": projections,
                    "q8_bytes_per_token": pack.execution.q8_bytes_per_token(&pack.config),
                    "recurrent_bytes_per_slot": pack.execution.recurrent_bytes_per_slot(&pack.config),
                }))?
            );
        }
        Command::Calibrate { device } => {
            let gpu_info = ampweave_cuda::check_released(&device)?;
            #[cfg(feature = "native")]
            {
                let gpu = ampweave_cuda::native::Gpu::open_released(&device)?;
                let timing = ampweave_cuda::probes::calibrate(&gpu)?;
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
        Command::InspectGguf { file } => {
            let archive = ampweave_core::gguf::Archive::open(&file)?;
            println!("{}", serde_json::to_string_pretty(&archive.report()?)?);
        }
        Command::InspectMistral5 { file } => {
            let archive = ampweave_core::gguf::Archive::open(&file)?;
            let config = archive.mistral5_config()?;
            let mtp_tensors = archive
                .tensors()
                .keys()
                .filter(|name| name.starts_with("mtp."))
                .cloned()
                .collect::<Vec<_>>();
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "config": config,
                    "tensor_inventory": archive.mistral5_tensor_inventory(&config)?,
                    "mtp_tensors": mtp_tensors,
                    "report": archive.report()?,
                }))?
            );
        }
        #[cfg(feature = "native")]
        Command::InspectNemoSand {
            meta,
            token_map,
            engram,
            slot,
            mode,
            seed,
        } => {
            let mode = match mode {
                NemoSandMode::TrueHash => ampweave_cuda::native::nemosand::Mode::TrueHash,
                NemoSandMode::ShuffledHash => ampweave_cuda::native::nemosand::Mode::ShuffledHash,
            };
            let sidecar = ampweave_cuda::native::nemosand::Sidecar::open(
                meta, token_map, engram, mode, seed,
            )?;
            let rows = sidecar.row_ids(&[0, 1, 2, 3, 4, 5, 6, 7], slot)?;
            println!(
                "{}",
                serde_json::json!({"path":sidecar.path(),"rows":sidecar.row_count(),"sample_row_ids":rows})
            );
        }
        Command::PlanMistral5Memory {
            file,
            context,
            prefill_chunk,
            cache_mode,
            ssd_streaming,
        } => {
            let archive = ampweave_core::gguf::Archive::open(&file)?;
            let config = archive.mistral5_config()?;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "config": config,
                    "memory": config.memory_plan(context, prefill_chunk, cache_mode.core(), ssd_streaming)?,
                }))?
            );
        }
        Command::InspectClef { file } => {
            use ampweave_core::gguf::{Archive, clef::Layout};
            let archive = Archive::open(&file)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&Layout::read(&archive)?)?
            );
        }
        Command::InspectGlm5 {
            model_dir,
            draft,
            vision,
        } => {
            use ampweave_core::glm5;
            let info = if draft {
                serde_json::to_string_pretty(&glm5::draft::inspect(&model_dir)?)?
            } else if vision {
                let checkpoint = glm5::Checkpoint::open(&model_dir)?;
                serde_json::to_string_pretty(&glm5::vision::Layout::inspect(
                    &model_dir,
                    &checkpoint,
                )?)?
            } else {
                serde_json::to_string_pretty(&glm5::inspect(&model_dir)?)?
            };
            println!("{info}");
        }
        Command::InspectMimo { model_dir, vision } => {
            use ampweave_core::mimo;
            let pack = mimo::Checkpoint::open(&model_dir)?;
            let report = if vision {
                serde_json::to_string_pretty(&mimo::vision::Layout::inspect(&model_dir, &pack)?)?
            } else {
                serde_json::to_string_pretty(&pack.layout)?
            };
            println!("{report}");
        }
        Command::InspectFlashNext { model_dir, vision } => {
            use ampweave_core::flash_next::{DecoderLayout, NgramTable};
            if vision {
                let layout = DecoderLayout::read(&model_dir)?;
                let weights = layout.open_weights(&model_dir)?;
                let tower = ampweave_core::qwen_hybrid::vision::Layout::inspect_flash_next(
                    &model_dir,
                    &layout.text,
                    &weights,
                )?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "config": tower.config,
                        "projections": tower.projections.len(),
                        "weight_bytes": tower.weight_bytes,
                    }))?
                );
            } else {
                let table = NgramTable::open(&model_dir)?;
                println!("{}", serde_json::to_string_pretty(&table.layout)?);
            }
        }
        Command::InspectQwenImage {
            model_dir,
            steps,
            latent_tokens,
        } => {
            use ampweave_core::{model::WeightArchive, qwen_image::Checkpoint};
            let p = Checkpoint::open(&model_dir)?;
            let bytes = |a: &WeightArchive| {
                serde_json::json!({
                    "tensors": a.tensors.len(),
                    "weight_bytes": a.tensors.values().map(|w| w.byte_len()).sum::<u64>(),
                })
            };
            let sigmas = steps
                .zip(latent_tokens)
                .map(|(n, tokens)| p.schedule.sigmas(tokens, n))
                .transpose()?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "transformer_config": p.geometry,
                    "transformer": bytes(&p.transformer),
                    "text_encoder": bytes(&p.text_encoder),
                    "vae": bytes(&p.vae),
                    "latent_channels": p.vae_config.z_dim,
                    "vae_spatial_scale": p.vae_config.scale_factor_spatial,
                    "train_timesteps": p.schedule.num_train_timesteps,
                    "sigmas": sigmas,
                }))?
            );
        }
        Command::InspectWan {
            high_noise,
            low_noise,
            image_to_video,
            steps,
            shift,
            split_sigma,
        } => {
            use ampweave_core::wan::{Expert, Schedule, Task};
            anyhow::ensure!(
                high_noise.canonicalize()? != low_noise.canonicalize()?,
                "select different high-noise and low-noise experts"
            );
            let task = if image_to_video {
                Task::ImageToVideo
            } else {
                Task::TextToVideo
            };
            let high = Expert::open(&high_noise, task)?;
            let low = Expert::open(&low_noise, task)?;
            let schedule = shift
                .zip(split_sigma)
                .map(|(shift, split)| Schedule::simple(steps, shift, split))
                .transpose()?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "high_noise": high.layout,
                    "low_noise": low.layout,
                    "one_resident_expert_weight_bytes": high.layout.weight_bytes.max(low.layout.weight_bytes),
                    "schedule": schedule,
                }))?
            );
        }
        Command::InspectDeepseek {
            model_dir,
            dspark,
            dspark_model_dir,
            manifest_only,
            verify_fitq,
            kv_tokens,
            max_context,
            state_slots,
            batch_rows,
            rank_budget_mib,
            workspace_mib,
        } => {
            use ampweave_core::{
                ampweave::PAGE,
                deepseek::{AttentionLayout, CachePool, DraftLayout, WindowShape},
                glm5::placement::Budget,
                model::WeightArchive,
            };
            let attention = AttentionLayout::open(&model_dir)?;
            let pool = CachePool::new(kv_tokens, PAGE)?;
            let window = WindowShape::new(attention.window, state_slots, batch_rows, max_context)?;
            let mib = |value: u64| {
                value
                    .checked_mul(1 << 20)
                    .ok_or_else(|| anyhow::anyhow!("DeepSeek rank budget overflow"))
            };
            let fixed = mib(workspace_mib)?;
            let budgets = rank_budget_mib
                .into_iter()
                .map(|v| {
                    Ok(Budget {
                        available: mib(v)?,
                        fixed,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let fitq = model_dir.join("fitq_manifest.json").try_exists()?;
            ensure!(
                fitq || !(manifest_only || verify_fitq || dspark),
                "these inspection options require FITQ"
            );
            let external_bytes = dspark_model_dir
                .as_deref()
                .map(|dir| -> Result<u64> {
                    let donor = DraftLayout::open_external(&model_dir, dir)?;
                    Ok(
                        DraftLayout::inspect_with_attention(&model_dir, &donor, &attention)?
                            .weight_bytes,
                    )
                })
                .transpose()?;
            let (plan, host_bytes) = if fitq {
                let config: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(model_dir.join("config.json"))?)?;
                let capture = if dspark {
                    Some(
                        config["text_config"]["dspark_target_layer_ids"][0]
                            .as_u64()
                            .and_then(|n| n.checked_sub(1))
                            .ok_or_else(|| anyhow::anyhow!("missing draft capture"))?
                            as usize,
                    )
                } else {
                    None
                };
                let meta;
                let archive;
                let m = if manifest_only {
                    meta = ampweave_core::fitq::Manifest::read(&model_dir)?;
                    &meta
                } else {
                    archive = ampweave_core::fitq::Manifest::open(&model_dir)?;
                    attention.validate_weights(&archive)?;
                    let manifest = archive.fitq().unwrap();
                    if verify_fitq {
                        manifest.verify_shards(&archive)?;
                    }
                    if dspark && external_bytes.is_none() {
                        ampweave_core::deepseek::DraftLayout::inspect(&model_dir, &archive)?;
                    }
                    manifest
                };
                let bytes = m
                    .meta
                    .shards
                    .iter()
                    .filter(|s| s.group.as_deref() == Some("tables"))
                    .map(|s| s.bytes)
                    .sum::<u64>();
                (
                    attention.place_fitq_with_draft(
                        m,
                        pool,
                        window,
                        PAGE,
                        &budgets,
                        capture,
                        external_bytes,
                    )?,
                    Some(bytes),
                )
            } else {
                (
                    attention.place(
                        &WeightArchive::open(&model_dir)?,
                        pool,
                        window,
                        PAGE,
                        &budgets,
                    )?,
                    None,
                )
            };
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "context": max_context, "kv_tokens": kv_tokens, "state_slots": state_slots,
                    "batch_rows": batch_rows, "workspace_mib_per_rank": workspace_mib, "ranks": plan,
                    "fitq_host_table_bytes":host_bytes,"manifest_only":manifest_only,"verified_fitq_shards":verify_fitq,
                    "external_draft_bytes":external_bytes,
                }))?
            );
        }
        Command::InspectHy4 {
            fixed_dir,
            expert_dir,
            engram_manifest,
            draft_dir,
            kv_tokens,
            rank_budget_mib,
            workspace_mib,
            state_slots,
        } => {
            use ampweave_core::{
                glm5::placement::Budget,
                hy4::{Attention, Checkpoint, Draft},
            };
            let pack = Checkpoint::open(&fixed_dir, &expert_dir, &engram_manifest)?;
            let draft = draft_dir
                .as_deref()
                .map(|dir| Draft::open(dir, &pack.text))
                .transpose()?;
            let plan = kv_tokens
                .map(|pool| -> Result<_> {
                    let fixed = workspace_mib
                        .checked_mul(1 << 20)
                        .ok_or_else(|| anyhow::anyhow!("HY4 workspace size overflow"))?;
                    let budgets = rank_budget_mib
                        .iter()
                        .map(|mib| -> Result<_> {
                            let available = mib
                                .checked_mul(1 << 20)
                                .ok_or_else(|| anyhow::anyhow!("HY4 rank budget overflow"))?;
                            Ok(Budget { available, fixed })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let rewind = draft.as_ref().map_or(0, |d| d.config.block_size - 1);
                    pack.place(pool, state_slots, rewind, draft.as_ref(), &budgets)
                })
                .transpose()?;
            let sparse = pack
                .text
                .layer_types
                .iter()
                .filter(|&&s| s == Attention::DeepseekSparseAttention)
                .count();
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "source_revision":pack.revision,"variant":pack.experts.variant,
                    "hidden_size":pack.text.hidden_size,"max_context":pack.text.max_position_embeddings,
                    "layers":pack.text.num_hidden_layers,"indexed_layers":sparse,"sliding_layers":pack.text.num_hidden_layers-sparse,
                    "sparse_cache_bytes_per_page":pack.text.sparse_bytes_per_page(),"expert_bits":pack.experts.expert_bits,
                    "expert_bytes":pack.experts.bytes,"fixed_bytes":pack.weights.tensors.values().map(|w|w.byte_len()).sum::<u64>(),
                    "engram_bytes":pack.engram.file_bytes,"engram_tables":pack.engram.layers.len(),
                    "draft":draft.as_ref().map(|d|serde_json::json!({"revision":d.revision,"block":d.config.block_size,
                        "target_kv_layers":d.config.target_kv_layers,"weight_bytes":d.bytes})),
                    "placement_estimate":plan,
                }))?
            );
        }
        #[cfg(feature = "native")]
        Command::ServeGlm5(args) => return serve_glm5::serve(args).await,
        #[cfg(feature = "native")]
        Command::ServeMimo(args) => return serve_mimo::serve(args).await,
        #[cfg(feature = "native")]
        Command::ServeFlashNext(args) => return serve_flash_next::serve(args).await,
        #[cfg(feature = "native")]
        Command::ServeDeepseek(args) => return serve_deepseek::serve(args).await,
        #[cfg(feature = "native")]
        Command::ServeMistral5(args) => return serve_mistral5::serve(args).await,
        #[cfg(feature = "native")]
        Command::ServeHy4(args) => return serve_hy4::serve(args).await,
        #[cfg(feature = "native")]
        Command::ServeMinimaxH3Image(args) => return serve_minimax_h3_image::serve(args).await,
        #[cfg(feature = "native")]
        Command::ServeQwenImage(args) => return serve_qwen_image::serve(args).await,
        #[cfg(feature = "native")]
        Command::ServeWan(args) => return serve_wan::serve(args).await,
        #[cfg(feature = "native")]
        Command::ServeClef {
            model_file,
            model_sha256,
            device,
            host,
            port,
            served_model_name,
            max_context,
            idle_chunk,
            vram_limit_mib,
            int8_projections,
            api_token_env,
            allow_unauthenticated,
        } => {
            let token = std::env::var(&api_token_env).ok().filter(|v| !v.is_empty());
            ensure!(
                host.is_loopback() || token.is_some() || allow_unauthenticated,
                "non-loopback serving requires an API token or --allow-unauthenticated"
            );
            return ampweave::systemone::serve(
                ampweave::systemone::Settings {
                    model_file,
                    expected_sha256: model_sha256,
                    device: resolve_serve_device(device)?,
                    bind: SocketAddr::new(host, port),
                    token,
                    served_name: served_model_name,
                    context: max_context,
                    rows: idle_chunk,
                    vram_limit: vram_limit_bytes(vram_limit_mib)?,
                    int8_projections,
                },
                shutdown_signal(),
            )
            .await;
        }
        #[cfg(feature = "native")]
        Command::PlanGgufMemory {
            model_file,
            allocation,
        } => {
            use ampweave_core::gguf::Archive;
            use ampweave_cuda::native::inkling::InklingRunner;
            let archive = Archive::open(&model_file)?;
            let cfg = archive.inkling_config()?;
            let (_, rows) = allocation.schedule(cfg.text_config.model_max_length)?;
            let plan = InklingRunner::gguf_memory_plan(
                &archive,
                &cfg,
                allocation.max_context,
                allocation.kv_tokens,
                allocation.max_running,
                rows,
            )?;
            let required = plan.budget.required();
            let limit = vram_limit_bytes(allocation.vram_limit_mib)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "budget": plan.budget, "required_bytes": required,
                    "fits_vram_limit": limit.map(|bytes| required <= bytes),
                }))?
            );
        }
        #[cfg(feature = "native")]
        Command::ServeGguf {
            model_file,
            tokenizer_dir,
            model_sha256,
            allocation,
            gpu_memory_utilization,
            vision_model_dir,
            vision_threads,
            device,
            host,
            port,
            served_model_name,
            model_alias,
            int8_decode,
            pair_decode_replay,
            prompt_lookup_depth,
            gpu_greedy,
            allow_unauthenticated,
            api_token_env,
        } => {
            let bind = SocketAddr::new(host.unwrap_or(Ipv4Addr::LOCALHOST.into()), port);
            let token = std::env::var(&api_token_env)
                .or_else(|err| match err {
                    std::env::VarError::NotPresent if api_token_env == "AMPWEAVE_API_TOKEN" => {
                        std::env::var("MESHIFY_API_TOKEN")
                    }
                    err => Err(err),
                })
                .ok()
                .filter(|value| !value.is_empty());
            ensure!(
                bind.ip().is_loopback() || token.is_some() || allow_unauthenticated,
                "non-loopback serving requires an API token or --allow-unauthenticated"
            );
            return serve_gguf(
                model_file,
                tokenizer_dir,
                model_sha256,
                allocation,
                gpu_memory_utilization,
                vision_model_dir,
                vision_threads,
                resolve_serve_device(device)?,
                bind,
                token,
                served_model_name,
                model_alias,
                gpu_greedy,
                int8_decode,
                pair_decode_replay,
                prompt_lookup_depth,
            )
            .await;
        }
        Command::InspectModel {
            model_dir,
            snapshot_lock,
        } => {
            let seal = snapshot_lock.map(|p| SnapshotSeal::read(&p)).transpose()?;
            if ampweave_core::ampweave::Checkpoint::is_inkling_dir(&model_dir) {
                let snapshot = ampweave_core::ampweave::Checkpoint::open(
                    &model_dir,
                    seal.as_ref()
                        .ok_or_else(|| anyhow::anyhow!("AmpWeave needs --snapshot-lock"))?,
                )?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "layout": snapshot.manifest.format,
                        "stored_bytes": snapshot.manifest.weight_bytes,
                        "source_revision": snapshot.manifest.source_revision,
                        "model_context": snapshot.config.text_config.model_max_length,
                        "global_kv_bytes_per_token": snapshot.config.text_config.global_kv_bytes_per_token(),
                        "physical_layers": snapshot.config.text_config.num_hidden_layers,
                        "visits": snapshot.config.text_config.visits().count(),
                    }))?
                );
                return Ok(());
            }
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
        #[cfg(feature = "native")]
        Command::PlanMemory {
            model_dir,
            snapshot_lock,
            max_context,
            max_running,
            kv_tokens,
            idle_chunk,
            mixed_chunk,
            vram_limit_mib,
        } => {
            use ampweave_core::{ampweave::Checkpoint, scheduler::InklingPrefixPolicy};
            use ampweave_cuda::native::inkling::InklingRunner;
            let limit = vram_limit_bytes(vram_limit_mib)?;
            let seal = SnapshotSeal::read(&snapshot_lock)?;
            let checkpoint = Checkpoint::prepare_streaming(&model_dir, &seal)?;
            let (_, max_rows) = inkling_schedule(
                kv_tokens,
                max_running,
                max_context,
                checkpoint.config.text_config.model_max_length,
                idle_chunk,
                mixed_chunk,
            )?;
            let plan = InklingRunner::memory_plan(
                &checkpoint,
                max_context,
                kv_tokens,
                max_running,
                max_rows,
                InklingPrefixPolicy::Exact,
            )?;
            let required = plan.budget.required();
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "source_revision": checkpoint.manifest.source_revision,
                    "max_context": max_context,
                    "max_running": max_running,
                    "kv_tokens": kv_tokens,
                    "max_batch_rows": max_rows,
                    "budget": plan.budget,
                    "required_bytes": required,
                    "vram_limit_bytes": limit,
                    "fits_vram_limit": limit.map(|bytes| required <= bytes),
                    "shortfall_bytes": limit.map(|bytes| required.saturating_sub(bytes)),
                    "weight_payload_verified": false,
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
            ampweave_cuda::check_released(&device)?;
            let seal = SnapshotSeal::read(&snapshot_lock)?;
            check_pin(&seal)?;
            let snapshot = Snapshot::open(&model_dir, Some(&seal))?;
            #[cfg(feature = "native")]
            {
                use ampweave_core::model::Layout;
                use ampweave_cuda::{native::Gpu, probes};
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
                use ampweave_core::{chat::ChatTokenizer, model::Layout, scheduler::Scheduler};
                use ampweave_cuda::runner::Eager;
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
                ampweave_cuda::check_released(&device)?;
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
            vision_device,
            vision_threads,
            prompt_lookup_depth,
            model_dir,
            snapshot_lock,
            device,
            max_context,
            max_running,
            kv_tokens,
            gpu_memory_utilization,
            vram_limit_mib,
            experimental_hybrid_text,
            hybrid_mul1_decode,
            hybrid_mul1_batched,
            hybrid_packed_head,
            hybrid_q8_prefill,
            hybrid_q6_cache,
            hybrid_vision,
            mtp_depth,
            mtp_rewind,
            hybrid_mixed_draft,
            stream_weights,
            mixed_chunk,
            mixed_prefill_target_ms,
            options,
            bind,
            host,
            port,
            served_model_name,
            model_alias,
            allow_unauthenticated,
            api_token_env,
        } => {
            let bind = bind.unwrap_or_else(|| {
                SocketAddr::new(
                    host.unwrap_or(Ipv4Addr::LOCALHOST.into()),
                    port.unwrap_or(8080),
                )
            });
            let device = resolve_serve_device(device)?;
            #[cfg(not(feature = "native"))]
            let _ = (vision_device, vision_threads);
            ensure!(
                prompt_lookup_depth.is_none()
                    || ampweave_core::ampweave::Checkpoint::is_inkling_dir(&model_dir),
                "--prompt-lookup-depth for serve requires an Inkling checkpoint"
            );
            let token = std::env::var(&api_token_env)
                .or_else(|err| match err {
                    std::env::VarError::NotPresent if api_token_env == "AMPWEAVE_API_TOKEN" => {
                        std::env::var("MESHIFY_API_TOKEN")
                    }
                    err => Err(err),
                })
                .ok()
                .filter(|t| !t.is_empty());
            ensure!(
                bind.ip().is_loopback() || token.is_some() || allow_unauthenticated,
                "non-loopback serving requires an API token or --allow-unauthenticated"
            );
            ensure!(
                mtp_depth == 0 || experimental_hybrid_text,
                "MTP needs --experimental-hybrid-text"
            );
            ensure!(
                !(mtp_rewind || hybrid_mixed_draft) || mtp_depth > 0,
                "MTP rewind and mixed drafting require an active draft"
            );
            if experimental_hybrid_text {
                ensure!(
                    options.projection.is_none()
                        && options.awq_resident_mib.is_none()
                        && options.exl3_resident_mib.is_none()
                        && !options.exl3_wide_prefill
                        && !options.gpu_greedy
                        && mixed_prefill_target_ms.is_none()
                        && gpu_memory_utilization.is_none(),
                    "unsupported option for Qwen hybrid text"
                );
                #[cfg(feature = "native")]
                return serve_hybrid_text(
                    model_dir,
                    SnapshotSeal::read(&snapshot_lock)?,
                    device,
                    max_context,
                    max_running,
                    kv_tokens,
                    options.idle_chunk.unwrap_or(512),
                    mixed_chunk,
                    vram_limit_mib,
                    hybrid_mul1_decode,
                    hybrid_mul1_batched,
                    hybrid_packed_head,
                    hybrid_q8_prefill,
                    hybrid_q6_cache,
                    hybrid_vision,
                    vision_device,
                    vision_threads,
                    mtp_depth as usize,
                    mtp_rewind,
                    hybrid_mixed_draft,
                    stream_weights,
                    bind,
                    token,
                    served_model_name,
                    model_alias,
                )
                .await;
                #[cfg(not(feature = "native"))]
                anyhow::bail!("Qwen hybrid text requires --features native");
            }
            if ampweave_core::ampweave::Checkpoint::is_inkling_dir(&model_dir) {
                ensure!(
                    options.projection.is_none()
                        && options.awq_resident_mib.is_none()
                        && options.exl3_resident_mib.is_none()
                        && !options.exl3_wide_prefill,
                    "Qwen projection and residency settings do not apply to AmpWeave"
                );
                #[cfg(feature = "native")]
                return serve_ampweave(
                    model_dir,
                    SnapshotSeal::read(&snapshot_lock)?,
                    device,
                    max_context,
                    max_running,
                    kv_tokens,
                    options.idle_chunk.unwrap_or(512),
                    mixed_chunk,
                    mixed_prefill_target_ms,
                    options.gpu_greedy,
                    vram_limit_mib,
                    prompt_lookup_depth,
                    vision_device,
                    vision_threads,
                    gpu_memory_utilization,
                    stream_weights,
                    bind,
                    token,
                    served_model_name,
                    model_alias,
                )
                .await;
                #[cfg(not(feature = "native"))]
                anyhow::bail!("AmpWeave requires --features native");
            }
            ensure!(
                vram_limit_mib.is_none(),
                "--vram-limit-mib is an AmpWeave option"
            );
            ensure!(
                gpu_memory_utilization.is_none(),
                "--gpu-memory-utilization requires an Inkling checkpoint"
            );
            ensure!(
                !stream_weights,
                "--stream-weights requires an AmpWeave checkpoint"
            );
            ensure!(
                mixed_prefill_target_ms.is_none(),
                "--mixed-prefill-target-ms requires an AmpWeave checkpoint"
            );
            ensure!(
                !options.exl3_wide_prefill
                    || (matches!(options.projection, Some(Projection::Exl3MultiRow))
                        && mixed_chunk == 256
                        && max_running >= 3),
                "--exl3-wide-prefill requires exl3-multi-row, a 256-row mixed chunk and at least three slots"
            );
            let seal = SnapshotSeal::read(&snapshot_lock)?;
            check_pin(&seal)?;
            let full =
                serve_profile::full_geometry(max_context, max_running, kv_tokens, mixed_chunk);
            check_awq_residency(
                options.awq_resident_mib.unwrap_or_default(),
                &seal,
                &options.projection.unwrap_or(Projection::Eager),
                options.gpu_greedy,
                full && options.idle_chunk.is_none_or(|rows| rows == 512),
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
            let device_info = ampweave_cuda::check_released(&device)?;
            #[cfg(feature = "native")]
            serve(
                model_dir,
                seal,
                device,
                max_context,
                max_running,
                kv_tokens,
                mixed_chunk,
                options,
                full && serve_profile::supports_board(&device_info),
                bind,
                token,
                limit_mib,
                served_model_name,
                model_alias,
            )
            .await?;
            #[cfg(not(feature = "native"))]
            {
                let _ = (
                    model_dir,
                    limit_mib,
                    device_info,
                    served_model_name,
                    model_alias,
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
    mixed_chunk: usize,
    options: ServeOptions,
    eligible_cmp_profile: bool,
    bind: SocketAddr,
    token: Option<String>,
    limit_mib: u64,
    served_name: Option<String>,
    aliases: Vec<String>,
) -> Result<()> {
    use ampweave::worker;
    use ampweave_core::{chat::ChatTokenizer, model::Layout, scheduler::Scheduler, sha256};
    use ampweave_cuda::{native::Gpu, runner::Eager};
    use std::sync::Arc;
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
    scheduler.set_chunks(options.idle_chunk.unwrap_or(512), mixed_chunk)?;
    let pack = sha256(&serde_json::to_vec(&seal)?);
    let repo = seal.repo;
    serve_http(
        bind,
        token,
        served_name.unwrap_or_else(|| repo.clone()),
        aliases,
        context,
        pack,
        chat,
        move |chat, rx, metrics| {
            let gpu = Gpu::open_released(&device)?;
            let selected =
                options.resolve(&repo, eligible_cmp_profile && gpu.supports_cmp_residency()?);
            if selected.idle_chunk != options.idle_chunk.unwrap_or(512) {
                scheduler.set_chunks(selected.idle_chunk, mixed_chunk)?;
            }
            selected.projection.configure_gpu(&gpu, verified.layout)?;
            metrics.report_startup(StartupStage::Weights, None);
            let mut model = Eager::load(
                gpu,
                verified,
                page,
                pool,
                slots,
                selected.idle_chunk.max(mixed_chunk),
                limit_mib * 1024 * 1024,
                selected.awq_resident_mib,
                selected.exl3_resident_mib,
                selected.projection.mode(),
                selected.gpu_greedy,
                options.exl3_wide_prefill,
            )?;
            metrics.report_startup(StartupStage::Warmup, None);
            model.warmup()?;
            worker::run(model, &chat, &eos, scheduler, rx, metrics)
        },
    )
    .await
}

#[cfg(feature = "native")]
fn vram_limit_bytes(limit_mib: Option<u64>) -> Result<Option<u64>> {
    limit_mib
        .map(|m| {
            m.checked_mul(1 << 20)
                .ok_or_else(|| anyhow::anyhow!("VRAM limit overflow"))
        })
        .transpose()
}

#[cfg(feature = "native")]
fn size_inkling_kv(
    baseline: &ampweave_core::ampweave::Budget,
    minimum: usize,
    maximum: usize,
    (free, total): (usize, usize),
    fraction: f64,
    limit: Option<u64>,
) -> Result<(usize, u64)> {
    use ampweave_core::ampweave::PAGE;
    // Reserve a fraction of the whole device even when other allocations already occupy VRAM.
    let reserve = total.saturating_sub((total as f64 * fraction) as usize);
    let available = (free.saturating_sub(reserve) as u64).min(limit.unwrap_or(u64::MAX));
    baseline.fit(available, None)?;
    let page_bytes = baseline.global_kv / (minimum / PAGE) as u64;
    let extra_pages = (available - baseline.required())
        .checked_div(page_bytes)
        .unwrap_or(u64::MAX)
        .min(((maximum - minimum) / PAGE) as u64);
    Ok((minimum + extra_pages as usize * PAGE, available))
}

#[cfg(all(test, feature = "native"))]
#[test]
fn inkling_auto_kv_leaves_device_headroom_and_respects_the_pool_floor() -> Result<()> {
    use ampweave_core::ampweave::Budget;
    const MIB: u64 = 1 << 20;
    let baseline = Budget {
        weights: 64 * MIB,
        global_kv: 4 * MIB,
        local_kv: 2 * MIB,
        convolution: MIB,
        workspace: 3 * MIB,
    };
    let device = (95 * MIB as usize, 100 * MIB as usize);
    let size = |maximum, cap| size_inkling_kv(&baseline, 1024, maximum, device, 0.9, cap);
    assert_eq!(size(8192, None)?, (3840, 85 * MIB));
    assert_eq!(size(8192, Some(80 * MIB + 16))?, (2560, 80 * MIB + 16));
    assert_eq!(size(2048, None)?, (2048, 85 * MIB));
    assert!(size(8192, Some(73 * MIB)).is_err());
    Ok(())
}

#[cfg(feature = "native")]
#[allow(clippy::too_many_arguments)]
async fn serve_hybrid_text(
    model_dir: PathBuf,
    seal: SnapshotSeal,
    device: String,
    context: usize,
    slots: usize,
    pool: usize,
    idle_chunk: usize,
    mixed_chunk: usize,
    limit_mib: Option<u64>,
    mul1_decode: bool,
    mul1_batched: bool,
    packed_head: bool,
    flash_prefill: bool,
    q6_cache: bool,
    with_vision: bool,
    vision_device: VisionDevice,
    vision_threads: u8,
    draft_depth: usize,
    mtp_rewind: bool,
    mixed_draft: bool,
    stream_weights: bool,
    bind: SocketAddr,
    token: Option<String>,
    served_name: Option<String>,
    aliases: Vec<String>,
) -> Result<()> {
    use ampweave_core::{chat::ChatTokenizer, qwen_hybrid::TextPack, scheduler::Scheduler, sha256};
    use ampweave_cuda::native::{
        Gpu,
        qwen_hybrid::{CacheMode, Runner, Settings},
    };
    use std::sync::Arc;
    let checked = if stream_weights {
        TextPack::prepare_streaming(&model_dir, &seal)?
    } else {
        TextPack::open(&model_dir, Some(&seal))?
    };
    let mut scheduler =
        Scheduler::new_qwen_hybrid(pool, slots, context, checked.config.max_position_embeddings)?;
    scheduler.set_chunks(idle_chunk, mixed_chunk)?;
    let rows = idle_chunk
        .max(mixed_chunk + slots)
        .max(slots * (draft_depth + 1));
    let limit = vram_limit_bytes(limit_mib)?;
    let mut chat = ChatTokenizer::load_qwen_hybrid(&model_dir)?;
    let vision = if with_vision {
        ensure!(
            seal.sha256.contains_key("preprocessor_config.json"),
            "unsealed vision processor"
        );
        let mut layout = ampweave_core::qwen_hybrid::vision::Layout::inspect(&checked, &model_dir)?;
        chat = chat.with_qwen_vision(layout.processor.clone(), layout.special_ids)?;
        if vision_device == VisionDevice::Cpu {
            layout.host_encoder = true;
            let tower = ampweave_core::vision_cpu::Qwen::load(
                &checked.weights,
                &layout,
                vision_reconstructor(&device, &checked.weights),
            )?;
            chat.cpu_vision = Some(ampweave_core::vision_cpu::Encoder::new(
                tower,
                vision_threads.into(),
            )?);
        }
        Some(layout)
    } else {
        None
    };
    let chat = Arc::new(chat);
    let mut eos = vec![checked.config.eos_token_id];
    for word in ["<|im_end|>", "<|endoftext|>"] {
        if let Some(id) = chat.id(word) {
            eos.push(id);
        }
    }
    let pack = sha256(&serde_json::to_vec(&seal)?);
    serve_http(
        bind,
        token,
        served_name.unwrap_or(seal.repo),
        aliases,
        context,
        pack,
        chat,
        move |chat, rx, metrics| {
            let gpu = Gpu::open_ampweave(&device)?;
            metrics.report_startup(StartupStage::Weights, None);
            let mut model = Runner::load_with_cache(
                gpu,
                checked,
                Settings {
                    context,
                    pool,
                    slots,
                    rows,
                    vram_limit: limit,
                    mul1_decode,
                    mul1_batched,
                    draft_depth,
                    checkpoint_rewind: mtp_rewind,
                    packed_head,
                    flash_prefill,
                    vision,
                },
                if q6_cache {
                    CacheMode::Q6
                } else {
                    CacheMode::Q8
                },
            )?;
            model.enable_mixed_draft(mixed_draft)?;
            metrics.report_startup(StartupStage::Warmup, None);
            model.warmup()?;
            ampweave::worker::run(model, &chat, &eos, scheduler, rx, metrics)
        },
    )
    .await
}

#[cfg(feature = "native")]
fn inkling_schedule(
    pool: usize,
    slots: usize,
    context: usize,
    model_limit: usize,
    idle_chunk: usize,
    mixed_chunk: usize,
) -> Result<(ampweave_core::scheduler::Scheduler, usize)> {
    let mut scheduler =
        ampweave_core::scheduler::Scheduler::new_inkling(pool, slots, context, model_limit)?;
    scheduler.set_chunks(idle_chunk, mixed_chunk)?;
    Ok((scheduler, idle_chunk.max(mixed_chunk + slots)))
}

#[cfg(feature = "native")]
impl ServingAllocation {
    fn idle_chunk(&self) -> usize {
        self.idle_chunk.unwrap_or(512)
    }

    fn schedule(&self, model_limit: usize) -> Result<(ampweave_core::scheduler::Scheduler, usize)> {
        inkling_schedule(
            self.kv_tokens,
            self.max_running,
            self.max_context,
            model_limit,
            self.idle_chunk(),
            self.mixed_chunk,
        )
    }
}

#[cfg(feature = "native")]
#[allow(clippy::too_many_arguments)]
async fn serve_gguf(
    file: PathBuf,
    tokenizer_dir: PathBuf,
    expected: Option<String>,
    allocation: ServingAllocation,
    gpu_memory_utilization: Option<f64>,
    vision_source: Option<PathBuf>,
    vision_threads: u8,
    device: String,
    bind: SocketAddr,
    token: Option<String>,
    served_name: Option<String>,
    aliases: Vec<String>,
    gpu_greedy: bool,
    int8_decode: bool,
    pair_decode_replay: bool,
    prompt_lookup_depth: Option<u8>,
) -> Result<()> {
    use ampweave::worker;
    use ampweave_core::{chat::ChatTokenizer, gguf::Archive};
    use ampweave_cuda::native::{Gpu, inkling::InklingRunner};
    use std::sync::Arc;
    let archive = Archive::open(&file)?;
    let mut config = archive.inkling_config()?;
    ensure!(
        !pair_decode_replay || allocation.max_running >= 2,
        "pair decode replay requires two request slots"
    );
    let mut chat = ChatTokenizer::load_inkling_gguf(&tokenizer_dir, &archive)?;
    if let Some(dir) = vision_source {
        let (vision, tower) =
            ampweave_core::vision_cpu::Inkling::load_gguf_companion(&dir, &config, &chat)?;
        let encoder = ampweave_core::vision_cpu::Encoder::new(tower, vision_threads.into())?;
        chat = chat.with_inkling_vision(vision.clone(), encoder)?;
        config.vision_config = Some(vision);
    }
    let chat = Arc::new(chat);
    let model_limit = config.text_config.model_max_length;
    let (mut scheduler, rows) = allocation.schedule(model_limit)?;
    let limit = vram_limit_bytes(allocation.vram_limit_mib)?;
    let pack = archive.digest()?;
    ensure!(
        expected
            .as_ref()
            .is_none_or(|sha| sha.eq_ignore_ascii_case(&pack)),
        "GGUF digest mismatch"
    );
    let eos = [config.eos_token_id];
    let model = served_name.unwrap_or_else(|| {
        file.file_stem()
            .and_then(|name| name.to_str())
            .unwrap_or("inkling2-loop-gguf")
            .to_owned()
    });
    let ServingAllocation {
        max_context,
        kv_tokens,
        max_running,
        ..
    } = allocation;
    serve_http(
        bind,
        token,
        model,
        aliases,
        max_context,
        pack,
        chat,
        move |chat, rx, metrics| {
            let gpu = Gpu::open_ampweave(&device)?;
            metrics.report_startup(StartupStage::Weights, None);
            let (kv_tokens, max_running, limit) = if let Some(fraction) = gpu_memory_utilization {
                let tiers = ampweave_core::scheduler::kv_slot_thresholds()?;
                let memory = gpu.memory()?;
                let (sized, max_running, budget) = ampweave_core::scheduler::size_slot_pool(
                    max_running,
                    kv_tokens,
                    tiers.as_deref(),
                    |max_running| {
                        let plan = InklingRunner::gguf_memory_plan(
                            &archive,
                            &config,
                            max_context,
                            kv_tokens,
                            max_running,
                            rows,
                        )?;
                        size_inkling_kv(
                            &plan.budget,
                            kv_tokens,
                            (model_limit * max_running)
                                .min(ampweave_core::scheduler::MAX_PAGED_KV_TOKENS),
                            memory,
                            fraction,
                            limit,
                        )
                    },
                )?;
                scheduler = inkling_schedule(
                    sized,
                    max_running,
                    max_context,
                    model_limit,
                    allocation.idle_chunk(),
                    allocation.mixed_chunk,
                )?
                .0;
                (sized, max_running, Some(budget))
            } else {
                (kv_tokens, max_running, limit)
            };
            let mut runner = InklingRunner::load_gguf(
                gpu,
                archive,
                config,
                max_context,
                kv_tokens,
                max_running,
                rows,
                limit,
                int8_decode,
            )?;
            if gpu_greedy {
                runner.enable_gpu_greedy()?;
            }
            runner.set_pair_decode_replay(pair_decode_replay && max_running >= 2)?;
            if let Some(depth) = prompt_lookup_depth {
                runner.enable_prompt_lookup(depth.into())?;
            }
            metrics.report_startup(StartupStage::Warmup, None);
            runner.warmup(eos[0])?;
            eprintln!(
                "AmpWeave memory budget {}",
                serde_json::to_string(runner.budget())?
            );
            worker::run(runner, &chat, &eos, scheduler, rx, metrics)
        },
    )
    .await
}

#[cfg(feature = "native")]
#[allow(clippy::too_many_arguments)]
async fn serve_ampweave(
    model_dir: PathBuf,
    seal: SnapshotSeal,
    device: String,
    context: usize,
    slots: usize,
    pool: usize,
    idle_chunk: usize,
    mixed_chunk: usize,
    mixed_prefill_target_ms: Option<u64>,
    gpu_greedy: bool,
    limit_mib: Option<u64>,
    prompt_lookup_depth: Option<u8>,
    vision_device: VisionDevice,
    vision_threads: u8,
    gpu_memory_utilization: Option<f64>,
    stream_weights: bool,
    bind: SocketAddr,
    token: Option<String>,
    served_name: Option<String>,
    aliases: Vec<String>,
) -> Result<()> {
    use ampweave::worker;
    use ampweave_core::{
        ampweave::Checkpoint,
        chat::ChatTokenizer,
        scheduler::{InklingPrefixPolicy, MAX_PAGED_KV_TOKENS},
        sha256,
    };
    use ampweave_cuda::native::{Gpu, inkling::InklingRunner};
    use std::sync::Arc;
    let mut checked = if stream_weights
        || model_dir
            .join(ampweave_core::ampweave::stock::FILE)
            .is_file()
    {
        Checkpoint::prepare_streaming(&model_dir, &seal)?
    } else {
        Checkpoint::open(&model_dir, &seal)?
    };
    let model_limit = checked.config.text_config.model_max_length;
    let (mut scheduler, max_rows) =
        inkling_schedule(pool, slots, context, model_limit, idle_chunk, mixed_chunk)?;
    let limit = vram_limit_bytes(limit_mib)?;
    let mut chat = ChatTokenizer::load_inkling(&model_dir)?;
    if chat.vision().is_some() && vision_device == VisionDevice::Cpu {
        chat.cpu_vision = Some(checked.load_host_vision(vision_threads.into())?);
    }
    let chat = Arc::new(chat);
    let eos = vec![checked.config.eos_token_id];
    let pack = sha256(&serde_json::to_vec(&seal)?);
    let model = served_name.unwrap_or_else(|| {
        if checked.is_stock_exl3() {
            "Inkling-2-Mini-EXL3-8.6bpw".into()
        } else {
            "inkling-2-mini-derisked-ampweave-v1".into()
        }
    });
    serve_http(
        bind,
        token,
        model,
        aliases,
        context,
        pack,
        chat,
        move |chat, rx, metrics| {
            let gpu = Gpu::open_ampweave(&device)?;
            let (pool, slots, limit) = if let Some(fraction) = gpu_memory_utilization {
                let tiers = ampweave_core::scheduler::kv_slot_thresholds()?;
                let memory = gpu.memory()?;
                let (sized, slots, budget) = ampweave_core::scheduler::size_slot_pool(
                    slots,
                    pool,
                    tiers.as_deref(),
                    |slots| {
                        let plan = InklingRunner::memory_plan(
                            &checked,
                            context,
                            pool,
                            slots,
                            max_rows,
                            InklingPrefixPolicy::Exact,
                        )?;
                        size_inkling_kv(
                            &plan.budget,
                            pool,
                            (model_limit * slots).min(MAX_PAGED_KV_TOKENS),
                            memory,
                            fraction,
                            limit,
                        )
                    },
                )?;
                scheduler =
                    inkling_schedule(sized, slots, context, model_limit, idle_chunk, mixed_chunk)?
                        .0;
                eprintln!("AmpWeave automatic KV: {sized} tokens within {budget} bytes");
                (sized, slots, Some(budget))
            } else {
                (pool, slots, limit)
            };
            scheduler.set_mixed_prefill_target_ms(mixed_prefill_target_ms)?;
            metrics.report_startup(StartupStage::Weights, None);
            let mut model =
                InklingRunner::load(gpu, checked, context, pool, slots, max_rows, limit)?;
            if gpu_greedy {
                model.enable_gpu_greedy()?;
            }
            if let Some(depth) = prompt_lookup_depth {
                model.enable_prompt_lookup(depth.into())?;
            }
            metrics.report_startup(StartupStage::Warmup, None);
            model.warmup(eos[0])?;
            eprintln!(
                "AmpWeave memory budget {}",
                serde_json::to_string(model.budget())?
            );
            worker::run(model, &chat, &eos, scheduler, rx, metrics)
        },
    )
    .await
}

#[cfg(feature = "native")]
#[allow(clippy::too_many_arguments)]
async fn serve_http(
    bind: SocketAddr,
    token: Option<String>,
    model: String,
    aliases: Vec<String>,
    context: usize,
    pack: String,
    chat: std::sync::Arc<ampweave_core::chat::ChatTokenizer>,
    work: impl FnOnce(
        std::sync::Arc<ampweave_core::chat::ChatTokenizer>,
        tokio::sync::mpsc::Receiver<ampweave::worker::Command>,
        std::sync::Arc<ampweave::worker::Metrics>,
    ) -> Result<()>
    + Send
    + 'static,
) -> Result<()> {
    serve_http_with_thinking_sampling(
        bind,
        token,
        model,
        aliases,
        context,
        pack,
        chat,
        Default::default(),
        work,
    )
    .await
}

#[cfg(feature = "native")]
#[allow(clippy::too_many_arguments)]
async fn serve_http_with_thinking_sampling(
    bind: SocketAddr,
    token: Option<String>,
    model: String,
    aliases: Vec<String>,
    context: usize,
    pack: String,
    chat: std::sync::Arc<ampweave_core::chat::ChatTokenizer>,
    thinking_sampling: ampweave::http::ThinkingSamplingDefaults,
    work: impl FnOnce(
        std::sync::Arc<ampweave_core::chat::ChatTokenizer>,
        tokio::sync::mpsc::Receiver<ampweave::worker::Command>,
        std::sync::Arc<ampweave::worker::Metrics>,
    ) -> Result<()>
    + Send
    + 'static,
) -> Result<()> {
    use ampweave::{
        http::Http,
        worker::{self, Metrics},
    };
    use anyhow::Context;
    use std::sync::Arc;
    use tokio::sync::mpsc;
    let listener = tokio::net::TcpListener::bind(bind)
        .await
        .context("bind AmpWeave HTTP server")?;
    let metrics = Arc::new(Metrics::default());
    let (tx, rx) = mpsc::channel(32);
    let http = Http::new(
        chat.clone(),
        tx.clone(),
        model,
        context,
        &pack,
        token.as_deref(),
        metrics.clone(),
    )
    .with_model_aliases(aliases)
    .with_thinking_sampling(thinking_sampling);
    let m = metrics.clone();
    let (exit, mut exited) = tokio::sync::oneshot::channel();
    let owner = std::thread::Builder::new()
        .name("ampweave-cuda-owner".into())
        .spawn(move || {
            let cancel = m.load_cancel();
            let result = match work(chat, rx, m) {
                Err(error) if cancel.caused(&error) => Ok(()),
                result => result,
            };
            let _ = exit.send(());
            result
        })?;
    let server = axum::serve(listener, http.router()).with_graceful_shutdown(async move {
        tokio::select! {
            _ = shutdown_signal() => {
                metrics.request_shutdown();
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
