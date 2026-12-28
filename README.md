# AmpWeave

AmpWeave is a standalone Rust and CUDA inference engine for NVIDIA GPUs. It
serves local checkpoints without Python or PyTorch and exposes OpenAI-style
Chat Completions and Responses APIs.

It includes paged KV scheduling, prefix reuse, streaming, tool calls, JSON
object/schema output, cancellation, Prometheus metrics, multi-GPU pipelines,
and model-specific speculative decoding. Model weights, credentials, and
Meshify deployment profiles are separate artifacts and are never bundled here.

## Supported paths

| Model family | Checkpoint | Command | Capability status |
| --- | --- | --- | --- |
| Qwen4 / Cyber-Frost | EXL3 K6/K8 | `serve-qwen4` | Text, tools, JSON, and image chat with `--vision` where the checkpoint has a vision tower |
| Flash Next | EXL3 | `serve-flash-next` | Text, tools, JSON, and supported image chat |
| DeepSeek V4.1 Flash 1214 | EXL3 2.5/3.4 bpw or FITQ 2.60 bpw | `serve-deepseek` | Text, tools, JSON, FP8 KV, peer pipelines, and DSpark; vision is not included |
| GLM5 Next | EXL3 | `serve-glm5` | Text, tools, JSON, and image chat with `--vision` |
| MiMo V2 | EXL3 | `serve-mimo` | Text, tools, JSON, and supported image chat |
| Mistral 5 Nano | GGUF | `serve-mistral5` | Native text, tools, JSON, recurrent KV, and optional MTP |
| Inkling GGUF | GGUF | `serve-gguf` | Text; vision depends on the checkpoint |
| Qwen Image / MiniMax H3 | Native image checkpoints | `serve-qwen-image`, `serve-minimax-h3-image` | Image generation and editing |
| Wan | Native video checkpoints | `serve-wan` | Text-to-video and image-to-video generation |

Video and audio content are not accepted as chat inputs. Unsupported image or
video parts return an explicit HTTP 400 instead of being silently flattened.
Check `GET /v1/models` for per-model `text`, `tools`, `json_object`,
`json_schema`, `image`, `video`, and `audio` capability flags.

## Build

The supported build is Linux x86-64 with an NVIDIA driver compatible with CUDA
13.1, the CUDA 13.1 toolkit, CMake 3.24 or newer, a supported C++ compiler,
and Rust from the pinned `rust-toolchain.toml` (Rust 1.97.1).

```sh
git clone https://github.com/SourceHat/AmpWeave.git
cd AmpWeave

cargo run --release --locked -p ampweave-tools -- prepare-native
cargo build --release --locked -p ampweave --features native

export LD_LIBRARY_PATH="/usr/local/cuda-13.1/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
target/release/ampweave doctor --build-only
```

The native build emits SM80 and SM120 CUDA targets. CPU-only protocol and
format tests can run without CUDA; native serving requires the CUDA runtime.

## Quick start

Set the checkpoint directory and select a real GPU UUID. This example serves a
text checkpoint on localhost with a bounded 32K context.

```sh
MODEL_DIR="/path/to/checkpoint"
GPU_UUID="GPU-your-device-uuid"

target/release/ampweave serve-qwen4 \
  --device "$GPU_UUID" \
  --model-dir "$MODEL_DIR" \
  --served-model-name local-model \
  --max-context 32768 --kv-tokens 32768 --max-running 1 \
  --host 127.0.0.1 --port 8000
```

Wait for readiness and send a Responses request:

```sh
curl -fsS http://127.0.0.1:8000/readyz
curl -fsS http://127.0.0.1:8000/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"local-model","input":"Explain prompt caching in one sentence.","reasoning":{"effort":"none"},"store":false,"max_output_tokens":128}'
```

For a remote bind, set `AMPWEAVE_API_TOKEN`, use an intentional interface,
and send `Authorization: Bearer ...`. The server supports `stream: true` for
server-sent events. See [`docs/serving.md`](docs/serving.md) for tools,
structured output, image parts, memory sizing, and multi-GPU placement.

## Structured and multimodal APIs

Chat Completions and Responses support streaming, function tools,
`response_format: {"type":"json_object"}`, and strict `json_schema` requests.
The engine buffers and validates structured output before the terminal stream
event. Image-capable commands accept ordered inline PNG/JPEG content parts and
include image identity in prefix-cache keys. Image generation and video
generation use their dedicated endpoints documented in the serving guide.

## Capacity examples

- DeepSeek V4.1 Flash 1214 EXL3 2.5 uses three peer-connected 64 GiB cards,
  FP8 KV, a 524,288-token internal ceiling, and a 1,572,864-token aggregate
  pool for three full slots. Use the matching Engram table directory from the
  model release.
- Mistral 5 Nano fits on one 64 GiB SM80 card. Its native runner provides
  selectable FP16 or FP8 K/V modes and a growable recurrent page pool; the
  measured pool is authoritative for concurrency.
- Qwen4 and Cyber-Frost EXL3 use the same native Qwen-compatible API path, but
  each checkpoint needs its own tokenizer, revision, and quality qualification.

These are serving recipes, not claims about model quality. Pin weights,
tokenizers, CUDA, engine commit, and GPU placement for reproducible results.

## Prefill and decode measurements

The table separates prompt processing from generation. **Prefill** is input
token throughput for the stated prompt workload. **Decode** is generated-token
throughput after the prompt is resident; concurrent values are aggregate across
the listed requests. TTFT includes admission, scheduling, and prefill, so it is
not interchangeable with either tok/s number.

| Family / arm | Prefill workload | Prefill tok/s | Decode workload | Decode tok/s |
| --- | --- | ---: | --- | ---: |
| Qwen4 SM80 tuned preset | Cold 4,101 / 16,389-token prompts | 5,248 / 4,962 | Warm decode after a 32K prefix restore, 1 / 4 requests | 167.98 / 434.25 aggregate |
| DeepSeek V4.1 Flash 1214 EXL3 2.5 | Uncached, 3 x 12,019-token prompts | 1,108 median | 3 x 192-token concurrent outputs | 106.5 aggregate |
| Mistral 5 Nano FP16 | 16K / 65K / 490K prompts | 1,116 / 1,116 / 1,006 | Streaming generated-token rate | 57.08 |
| Mistral 5 Nano FP8 K/V + FP16 DSA | 16K / 65K / 490K prompts | 1,035 / 1,024 / 923 | Streaming generated-token rate | 57.57 |

These are configuration-specific measurements, not a cross-model ranking. The
full receipts and workload definitions are in [`docs/deepseek-v41-performance.md`](docs/deepseek-v41-performance.md), [`docs/mistral5-native.md`](docs/mistral5-native.md), and [`docs/text-sampling.md`](docs/text-sampling.md).

## How the speed was hill-climbed

Optimization used paired A/B brackets with the checkpoint, GPU placement,
driver, CUDA build, prompt, seed, cache geometry, and request schedule held
constant. We changed one dispatch or scheduler choice at a time, warmed both
arms, compared medians across repeated brackets, and checked logits, sampled
tokens, draft decisions, HTTP behavior, and peak memory before promoting a
candidate. A faster run that changed outputs, failed a long-context gate, or
fell inside timing noise was rejected.

The largest practical gains came from model-specific choices rather than a
global fast-math switch. On Qwen4 SM80, selecting a 2,048-row idle prefill
chunk instead of the former 512-row default moved a 4K cold prompt from 4,046
to 5,640 tok/s (+39.2%) while preserving the following decode step. The final
full-model projection and attention passes reached 5,248 tok/s at 4,101 tokens
and 4,962 tok/s at 16,389 tokens. Warm graph replay raised one-request decode
from 161.66 to 167.98 tok/s and four-request aggregate decode from 419.86 to
434.25 tok/s with matching logits and draft decisions.

DeepSeek's hill climb selected a three-card peer pipeline with 256-row mixed
chunks and no resident projection bases: 1,108 tok/s uncached prefill and
106.5 aggregate decode tok/s across three requests. Larger resident and
non-pipelined arms were retained as negative controls. Mistral's native runner
was measured separately in FP16 and FP8 K/V modes; the FP8 arm improved the
streaming decode rate slightly but reduced long-prompt prefill, which is why
both numbers remain visible instead of being collapsed into one winner.

CUTLASS was screened the same way. The Qwen4 and Mistral changes were within
noise, and the DeepSeek arm was slower; a Qwen Image reference attention path
was faster by about 1.3% but changed the deterministic PNG. None of those
arms met the parity gate, so the production dispatch stayed unchanged.

## Verification and release

Run the CPU suite and build checks from a clean checkout:

```sh
cargo check --workspace --all-targets --locked --offline
cargo test --workspace --locked --offline
cargo build --release --locked -p ampweave --features native
```

The public release contains source, tests, notices, SBOM metadata, a container
recipe, and reproducible build instructions. It does not contain model
weights, Meshify profiles, private GPU identifiers, credentials, or local
qualification receipts. The release manifest and archive checksums are
generated from the tagged source tree.

## License

AmpWeave source is Apache License 2.0 (`LICENSE`). Apache-2.0 is intentional:
it is an OSI-approved, permissive license that supports both self-hosted and
commercial deployments while retaining an express patent grant. AGPL would add
network-copyleft source-offer obligations for hosted modifications and should
only be chosen if that policy is a deliberate product requirement. FSL-MIT is
source-available during its delayed-conversion period, so it should not be
presented as the license for an open-source engine release. Rust crates, CUDA
helper projects, model weights, tokenizers, external launchers, and container
base images retain their own licenses. See [`THIRD_PARTY.md`](THIRD_PARTY.md)
and the upstream checkpoint documentation before redistribution.
