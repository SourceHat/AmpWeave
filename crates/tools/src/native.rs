use crate::{git, root};
use anyhow::{Context, Result, ensure};
use clap::Args;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Args)]
#[command(about = "Stage reviewed CUDA source and notices from pinned Git objects")]
pub struct Prepare {
    #[arg(long, default_value = ".work/upstream")]
    upstream: PathBuf,
    #[arg(long, default_value = ".work/native-input")]
    out: PathBuf,
    /// Stage the inference-only FlashAttention path used for image parity.
    #[arg(long)]
    reference_flash: bool,
    /// Stage the CUDA INT8 attention used by MiniMax H3 Image.
    #[arg(long)]
    comfy_int8: bool,
}

const PINS: [(&str, &str, &str); 3] = [
    (
        "vllm",
        "vllm-project/vllm",
        "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca",
    ),
    (
        "flashinfer",
        "flashinfer-ai/flashinfer",
        "61f84d72101563f78f51598dc4d9d82c24197055",
    ),
    (
        "exllamav3",
        "turboderp-org/exllamav3",
        "8c593e4e5c88da76a4aaf8f1b1838bb7c1fce4e0",
    ),
];

struct Source {
    dir: PathBuf,
    revision: &'static str,
}

impl Source {
    fn open(parent: &Path, name: &str, repo: &str, revision: &'static str) -> Result<Self> {
        let dir = parent.join(name);
        fs::create_dir_all(&dir)?;
        if !dir.join(".git").exists() {
            git(&dir, &["init", "-q"])?;
        }
        if !Command::new("git")
            .arg("-C")
            .arg(&dir)
            .args(["cat-file", "-e", &format!("{revision}^{{commit}}")])
            .output()?
            .status
            .success()
        {
            git(
                &dir,
                &[
                    "fetch",
                    "--depth=1",
                    &format!("https://github.com/{repo}.git"),
                    revision,
                ],
            )?;
        }
        Ok(Self { dir, revision })
    }

    fn read(&self, path: &str) -> Result<Vec<u8>> {
        git(&self.dir, &["show", &format!("{}:{path}", self.revision)])
    }

    fn text(&self, path: &str) -> Result<String> {
        Ok(String::from_utf8(self.read(path)?)?)
    }
}

fn prepare_reference_flash(
    upstream: &Path,
    write: &mut impl FnMut(&str, &[u8]) -> Result<()>,
    revisions: &mut String,
) -> Result<()> {
    // These are the FlashAttention and CUTLASS Git links in the
    // reference Torch build, not the FlashAttention wheel's CUTLASS pin.
    let flash = Source::open(
        upstream,
        "flash-attention",
        "Dao-AILab/flash-attention",
        "14c377950125c70b7a9dabf9c561fca53715ac7d",
    )?;
    let cutlass = Source::open(
        upstream,
        "cutlass",
        "NVIDIA/cutlass",
        "e05f953a5b3d38adc240df2ff928e0421c2abba3",
    )?;
    write("licenses/flash-attention.LICENSE", &flash.read("LICENSE")?)?;
    write("licenses/cutlass.LICENSE", &cutlass.read("LICENSE.txt")?)?;
    revisions.push_str(&format!(
        "flash-attention {}\ncutlass {}\n",
        flash.revision, cutlass.revision
    ));
    const SRC: &str = "csrc/flash_attn/src";
    for name in [
        "alibi.h",
        "block_info.h",
        "dropout.h",
        "flash.h",
        "flash_fwd_kernel.h",
        "hardware_info.h",
        "kernel_traits.h",
        "mask.h",
        "namespace_config.h",
        "philox.cuh",
        "rotary.h",
        "softmax.h",
        "static_switch.h",
        "utils.h",
    ] {
        write(
            &format!("reference-flash/{name}"),
            &flash.read(&format!("{SRC}/{name}"))?,
        )?;
    }
    let launch = flash.text(&format!("{SRC}/flash_fwd_launch_template.h"))?;
    let include = "#include <c10/cuda/CUDAException.h>  // For C10_CUDA_CHECK and C10_CUDA_KERNEL_LAUNCH_CHECK";
    ensure!(
        launch.matches(include).count() == 1,
        "unexpected FlashAttention CUDA check header"
    );
    write(
        "reference-flash/flash_fwd_launch_template.h",
        launch
            .replace(include, "#include \"ampweave_cuda_checks.h\"")
            .as_bytes(),
    )?;
    write("reference-flash/ampweave_cuda_checks.h", br#"#pragma once
#include <cuda_runtime.h>
#define C10_CUDA_CHECK(call) do { const cudaError_t r = (call); if (r != cudaSuccess) throw r; } while (0)
#define C10_CUDA_KERNEL_LAUNCH_CHECK() C10_CUDA_CHECK(cudaPeekAtLastError())
"#)?;
    let headers = git(
        &cutlass.dir,
        &[
            "ls-tree",
            "-r",
            "--name-only",
            "-z",
            cutlass.revision,
            "include",
        ],
    )?;
    for name in std::str::from_utf8(&headers)?
        .split('\0')
        .filter(|n| !n.is_empty())
    {
        write(&format!("cutlass/{name}"), &cutlass.read(name)?)?;
    }
    prepare_reference_efficient(upstream, write, revisions)?;
    Ok(())
}

fn prepare_reference_efficient(
    upstream: &Path,
    write: &mut impl FnMut(&str, &[u8]) -> Result<()>,
    revisions: &mut String,
) -> Result<()> {
    let torch = Source::open(
        upstream,
        "pytorch",
        "pytorch/pytorch",
        "08187d9e0fba026dc8217405802ab5381dc88d90",
    )?;
    write("licenses/pytorch.LICENSE", &torch.read("LICENSE")?)?;
    revisions.push_str(&format!("pytorch-efficient-attention {}\n", torch.revision));
    const DIR: &str = "aten/src/ATen/native/transformers/cuda/mem_eff_attention";
    let headers = git(
        &torch.dir,
        &["ls-tree", "-r", "--name-only", "-z", torch.revision, DIR],
    )?;
    for name in std::str::from_utf8(&headers)?
        .split('\0')
        .filter(|n| n.ends_with(".h"))
    {
        let include = name
            .strip_prefix("aten/src/")
            .context("unexpected efficient attention header")?;
        write(
            &format!("reference-efficient/{include}"),
            &torch.read(name)?,
        )?;
    }
    write(
        "reference-efficient/c10/util/Exception.h",
        br#"#pragma once
#include <cuda_runtime.h>
#define TORCH_CHECK(expr, ...) do { if (!(expr)) throw cudaErrorInvalidValue; } while (0)
"#,
    )?;
    // Inference never enables dropout, but the kernel template names its parameter type.
    write("reference-efficient/ATen/cuda/PhiloxUtils.cuh", br#"#pragma once
#include <stdint.h>
#include <tuple>
namespace at {
struct PhiloxCudaState {
    uint64_t seed_, offset_;
    bool captured_ = false;
    __host__ __device__ PhiloxCudaState(uint64_t seed, uint64_t offset) : seed_(seed), offset_(offset) {}
};
namespace cuda::philox {
__device__ inline std::tuple<uint64_t,uint64_t> unpack(PhiloxCudaState s) {
    return {s.seed_, s.offset_};
}
}}
"#)?;
    Ok(())
}

fn prepare_comfy_int8(
    upstream: &Path,
    write: &mut impl FnMut(&str, &[u8]) -> Result<()>,
    revisions: &mut String,
) -> Result<()> {
    let src = Source::open(
        upstream,
        "comfy-kitchen",
        "Comfy-Org/comfy-kitchen",
        "cbc44a5b7cc3b8f910ef76ae5251c94971eb05d1",
    )?;
    for name in ["LICENSE", "NOTICE"] {
        write(&format!("licenses/comfy-kitchen.{name}"), &src.read(name)?)?;
    }
    const DIR: &str = "comfy_kitchen/backends/cuda";
    for name in ["dtype_dispatch.cuh", "float_utils.cuh"] {
        write(
            &format!("comfy-int8/{name}"),
            &src.read(&format!("{DIR}/{name}"))?,
        )?;
    }
    for name in [
        "attn_utils.cuh",
        "cp_async.cuh",
        "math.cuh",
        "mma.cuh",
        "numeric_conversion.cuh",
        "permuted_smem.cuh",
        "qk_int_sv_i8_cuda.cuh",
        "quant_qk_int8.cu",
        "quant_v_int8.cu",
    ] {
        write(
            &format!("comfy-int8/{name}"),
            &src.read(&format!("{DIR}/sage_attention/{name}"))?,
        )?;
    }
    // The engine can launch on different devices from concurrent Rust workers.
    let launcher = src.text(&format!("{DIR}/sage_attention/sage_attn_launcher.cu"))?;
    let cache = "static int cached[64]";
    ensure!(
        launcher.matches(cache).count() == 1,
        "unexpected SageAttention SM cache"
    );
    write(
        "comfy-int8/sage_attn_launcher.cu",
        launcher
            .replace(cache, "static thread_local int cached[64]")
            .as_bytes(),
    )?;
    revisions.push_str(&format!("comfy-kitchen-int8 {}\n", src.revision));
    Ok(())
}

fn span<'a>(text: &'a str, start: &str, end: &str, inclusive: bool) -> Result<&'a str> {
    let begin = text
        .find(start)
        .with_context(|| format!("missing {start}"))?;
    let tail = &text[begin..];
    let stop = tail.find(end).with_context(|| format!("missing {end}"))?;
    Ok(&tail[..stop + if inclusive { end.len() } else { 0 }])
}

const EXL3_DOT_ROW_LOOP: &str = "    #pragma unroll\n    for (int rr = 0; rr < ROWS_PW; ++rr)";

fn exl3_dot_transform(source: &str) -> Result<&str> {
    let tile = span(
        source,
        "void reconstruct_had_tile\n(",
        "// Batched variant: blockIdx.z selects the matrix from per-matrix",
        false,
    )?;
    let transform = span(
        tile,
        "    constexpr int packed_size",
        "        *((half4*) (g_unpacked + (size_t) (kb * 128 + R) * row_len + nb * 128 + lane_id * 4)) = v;",
        false,
    )?;
    ensure!(
        transform.matches(EXL3_DOT_ROW_LOOP).count() == 1,
        "unexpected EXL3 row transform"
    );
    Ok(transform)
}

fn exl3_dot_tile(source: &str) -> Result<String> {
    let transform = exl3_dot_transform(source)?;
    let mut dot = String::from(
        r#"// Derived from ExLlamaV3 reconstruct.cu (MIT). AmpWeave dot product epilogue.
template <int K, int cb, bool HALF = false>
__device__ __forceinline__ void reconstruct_had_dot_tile(
    const half* __restrict__ input,
    const uint16_t* __restrict__ g_packed,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    int packed_blocks_n,
    float* __restrict__ partial)
{
    constexpr int packed_n_offset = 0;
"#,
    );
    dot.push_str(&transform.replacen(
        EXL3_DOT_ROW_LOOP,
        &format!("    float dot[4] = {{}};\n{EXL3_DOT_ROW_LOOP}"),
        1,
    ));
    dot.push_str(
        r#"        const float a = __half2float(input[kb * 128 + R]);
        dot[0] = __fmaf_rn(a, __low2float(v.x), dot[0]);
        dot[1] = __fmaf_rn(a, __high2float(v.x), dot[1]);
        dot[2] = __fmaf_rn(a, __low2float(v.y), dot[2]);
        dot[3] = __fmaf_rn(a, __high2float(v.y), dot[3]);
    }
    // The tile is dead after the row transform. Reuse its 32-bit slots
    // for float sums without converting them to FP16 or aliasing types.
    __syncthreads();
    #pragma unroll
    for (int col = 0; col < 4; ++col)
    {
        const uint32_t bits = __float_as_uint(dot[col]);
        stile[warp_id * 128 + lane_id * 4 + col] =
            __halves2half2(__ushort_as_half(uint16_t(bits)), __ushort_as_half(uint16_t(bits >> 16)));
    }
    __syncthreads();
    if (t < 128)
    {
        float sum = 0.f;
        #pragma unroll
        for (int warp = 0; warp < RH_THREADS / 32; ++warp)
        {
            const half2 bits = stile[warp * 128 + t];
            sum += __uint_as_float(uint32_t(__half_as_ushort(__low2half(bits))) |
                                   (uint32_t(__half_as_ushort(__high2half(bits))) << 16));
        }
        partial[(size_t) kb * row_len + nb * 128 + t] = sum;
    }
}
"#,
    );
    Ok(dot)
}

fn exl3_dot_rows(source: &str) -> Result<String> {
    let transform = exl3_dot_transform(source)?;
    let mut dot = String::from(
        r#"// Derived from ExLlamaV3 reconstruct.cu (MIT). AmpWeave batched dot product epilogue.
template <int Rows, int K, int cb, bool HALF = false>
__device__ __forceinline__ void reconstruct_had_dot_rows(
    const half* __restrict__ input,
    const uint16_t* __restrict__ g_packed,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    int packed_blocks_n,
    int k,
    float* __restrict__ partial)
{
    constexpr int packed_n_offset = 0;
"#,
    );
    dot.push_str(&transform.replacen(
        EXL3_DOT_ROW_LOOP,
        &format!("    float dot[Rows][4] = {{}};\n{EXL3_DOT_ROW_LOOP}"),
        1,
    ));
    dot.push_str(
        r#"        const float w[4] = {__low2float(v.x), __high2float(v.x), __low2float(v.y), __high2float(v.y)};
        #pragma unroll
        for (int lane_row = 0; lane_row < Rows; ++lane_row) {
            const float a = __half2float(input[(size_t) lane_row * k + kb * 128 + R]);
            #pragma unroll
            for (int col = 0; col < 4; ++col)
                dot[lane_row][col] = __fmaf_rn(a, w[col], dot[lane_row][col]);
        }
    }
    // The expanded weight tile is dead. Reuse its 32-bit slots for all warp sums.
    constexpr int WarpSums = RH_THREADS / 32 * 128;
    static_assert(Rows * WarpSums <= 128 * 64, "dot scratch exceeds shared tile");
    __syncthreads();
    #pragma unroll
    for (int lane_row = 0; lane_row < Rows; ++lane_row) {
        #pragma unroll
        for (int col = 0; col < 4; ++col) {
            const uint32_t bits = __float_as_uint(dot[lane_row][col]);
            stile[lane_row * WarpSums + warp_id * 128 + lane_id * 4 + col] =
                __halves2half2(__ushort_as_half(uint16_t(bits)), __ushort_as_half(uint16_t(bits >> 16)));
        }
    }
    __syncthreads();
    if (t < 128) {
        #pragma unroll
        for (int lane_row = 0; lane_row < Rows; ++lane_row) {
            float sum = 0.f;
            #pragma unroll
            for (int warp = 0; warp < RH_THREADS / 32; ++warp) {
                const half2 bits = stile[lane_row * WarpSums + warp * 128 + t];
                sum += __uint_as_float(uint32_t(__half_as_ushort(__low2half(bits))) |
                       (uint32_t(__half_as_ushort(__high2half(bits))) << 16));
            }
            partial[((size_t) lane_row * gridDim.y + kb) * row_len + nb * 128 + t] = sum;
        }
    }
}
"#,
    );
    Ok(dot)
}

pub fn prepare(args: &Prepare) -> Result<()> {
    let upstream = if args.upstream == Path::new(".work/upstream") {
        root().join(&args.upstream)
    } else {
        args.upstream.clone()
    };
    let out = std::path::absolute(if args.out == Path::new(".work/native-input") {
        root().join(&args.out)
    } else {
        args.out.clone()
    })?;
    let parent = out
        .parent()
        .context("native output needs a parent directory")?;
    fs::create_dir_all(parent)?;
    let temp = tempfile::Builder::new()
        .prefix(".ampweave-native-")
        .tempdir_in(parent)?;
    let mut written = Vec::new();
    let mut write = |path: &str, bytes: &[u8]| -> Result<()> {
        let file = temp.path().join(path);
        fs::create_dir_all(file.parent().context("native source needs a parent")?)?;
        fs::write(file, bytes)?;
        written.push(path.to_owned());
        Ok(())
    };

    let mut sources = Vec::new();
    let mut revisions = String::new();
    for (name, repo, revision) in PINS {
        let src = Source::open(&upstream, name, repo, revision)?;
        write(&format!("licenses/{name}.LICENSE"), &src.read("LICENSE")?)?;
        let entries = git(&src.dir, &["ls-tree", "--name-only", revision])?;
        if entries
            .split(|&byte| byte == b'\n')
            .any(|name| name == b"NOTICE")
        {
            write(&format!("licenses/{name}.NOTICE"), &src.read("NOTICE")?)?;
        }
        sources.push(src);
        revisions.push_str(&format!("{name} {revision}\n"));
    }
    let [vllm, flashinfer, exl3] = sources.as_slice() else {
        unreachable!("native pin list has three sources");
    };

    const MARLIN: &str = "csrc/quantization/marlin/";
    for file in [
        "marlin.cuh",
        "marlin_dtypes.cuh",
        "kernel.h",
        "dequant.h",
        "marlin_mma.h",
        "marlin_template.h",
    ] {
        write(
            &format!("marlin/{file}"),
            &vllm.read(&format!("{MARLIN}{file}"))?,
        )?;
    }
    let header = "#include <torch/headeronly/util/Exception.h>";
    let scalar = vllm.text("csrc/core/scalar_type.hpp")?;
    ensure!(
        scalar.matches(header).count() == 1,
        "unexpected Marlin exception header"
    );
    let scalar = scalar.replace(header, concat!(
        "#include <stdexcept>\n#define STD_TORCH_CHECK(condition, ...) \\\n",
        "  do { if (!(condition)) throw std::runtime_error(\"invalid Marlin scalar type\"); } while (false)",
    ));
    write("marlin/core/scalar_type.hpp", scalar.as_bytes())?;
    let repack = vllm.text(&format!("{MARLIN}awq_marlin_repack.cu"))?;
    write(
        "marlin/repack.cuh",
        format!(
            "// From vLLM awq_marlin_repack.cu (Apache-2.0); host Torch wrapper removed.\n\
         #include \"marlin.cuh\"\n{}}}  // namespace marlin\n",
            span(
                &repack,
                "namespace marlin {",
                "}  // namespace marlin",
                false
            )?
        )
        .as_bytes(),
    )?;

    for file in [
        "attention/cascade.cuh",
        "attention/default_prefill_params.cuh",
        "attention/mask.cuh",
        "attention/prefill.cuh",
        "attention/state.cuh",
        "attention/variant_helper.cuh",
        "attention/variants.cuh",
        "cp_async.cuh",
        "exception.h",
        "fastdiv.cuh",
        "frag_layout_swizzle.cuh",
        "layout.cuh",
        "math.cuh",
        "mma.cuh",
        "page.cuh",
        "permuted_smem.cuh",
        "pos_enc.cuh",
        "utils.cuh",
        "vec_dtypes.cuh",
    ] {
        let path = format!("include/flashinfer/{file}");
        write(&path, &flashinfer.read(&path)?)?;
    }

    const EXL3: &str = "exllamav3/exllamav3_ext/";
    for file in [
        "arch.cuh",
        "compat.cuh",
        "ptx.cuh",
        "ptx_portable.cuh",
        "quant/exl3_dq.cuh",
        "quant/exl3_gemm_inner.cuh",
        "quant/exl3_gemv_kernel.cuh",
        "quant/exl3_kernel_map.cuh",
        "quant/codebook.cuh",
        "quant/hadamard_inner.cuh",
    ] {
        write(
            &format!("exl3/{file}"),
            &exl3.read(&format!("{EXL3}{file}"))?,
        )?;
    }
    let util = exl3.text(&format!("{EXL3}util.cuh"))?;
    let reconstruct = exl3.text(&format!("{EXL3}quant/reconstruct.cu"))?;
    write(
        "exl3/quant/reconstruct.cuh",
        format!(
            "// From ExLlamaV3 reconstruct.cu/util.cuh (MIT); host Torch wrappers removed.\n\
         #include <cuda_fp16.h>\n#include \"../ptx.cuh\"\n{}\n{}\n\
         #include \"exl3_dq.cuh\"\n#include \"hadamard_inner.cuh\"\n{}{}",
            span(&util, "typedef struct __align__(8) half4", "half4;", true)?,
            span(
                &util,
                "union half2_uint32",
                "// Raise (with a Python stack trace",
                false
            )?,
            span(
                &reconstruct,
                "template <int K, int cb",
                "// Batched variant",
                false
            )?,
            span(
                &reconstruct,
                "// Fused reconstruct",
                "// Batched variant: blockIdx.z selects the matrix from per-matrix",
                false
            )?,
        )
        .as_bytes(),
    )?;
    write(
        "exl3/quant/reconstruct_dot.cuh",
        exl3_dot_tile(&reconstruct)?.as_bytes(),
    )?;
    write(
        "exl3/quant/reconstruct_dot_rows.cuh",
        exl3_dot_rows(&reconstruct)?.as_bytes(),
    )?;
    if args.reference_flash {
        prepare_reference_flash(&upstream, &mut write, &mut revisions)?;
    }
    if args.comfy_int8 {
        prepare_comfy_int8(&upstream, &mut write, &mut revisions)?;
    }
    write("revisions.txt", revisions.as_bytes())?;

    if out.exists() {
        for path in &written {
            ensure!(
                fs::read(out.join(path)).ok().as_ref() == Some(&fs::read(temp.path().join(path))?),
                "staged native input differs: {} (use a fresh --out directory)",
                out.join(path).display()
            );
        }
    } else {
        fs::rename(temp.path(), &out).with_context(|| format!("stage {}", out.display()))?;
    }
    println!(
        "verified {} pinned files in {}",
        written.len(),
        out.display()
    );
    Ok(())
}
