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

AmpWeave source is Apache License 2.0 (`LICENSE`). Rust crates, CUDA helper
projects, model weights, tokenizers, external launchers, and container base
images retain their own licenses. See [`THIRD_PARTY.md`](THIRD_PARTY.md) and
the upstream checkpoint documentation before redistribution.
