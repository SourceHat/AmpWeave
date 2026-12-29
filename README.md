# AmpWeave

AmpWeave serves local checkpoints on NVIDIA GPUs using Rust and CUDA.
The inference process needs neither Python nor PyTorch. It exposes OpenAI-style
Chat Completions and Responses endpoints with streaming, tools, structured
output, cancellation and Prometheus metrics. The scheduler shares paged KV
across requests, reuses prefixes and verifies model-specific draft tokens.

[Build](#build) | [Quick start](#quick-start) | [Serving guide](docs/serving.md) |
[Measured support](docs/model-support-matrix.md) | [Performance](#prefill-and-decode-measurements)

## Supported paths

The following configurations passed hardware checks on SM80. The
[support matrix](docs/model-support-matrix.md) lists the exact scope,
including prompt lengths, slot counts and draft acceptance. All chat rows
below support text, tools and JSON. The image column refers to chat input.

| Model or checkpoint | Native command | Speculation | Images |
| --- | --- | --- | --- |
| Qwen4 35B K8 and Cyber-Frost EXL3 K6/K8 | `serve-qwen4` | MTP and lookup | `--vision` |
| [GLM 5.3 Flash and Apex](docs/glm5-next.md) | `serve-glm5` | MTP | `--vision` |
| DeepSeek V4.1 Flash 1214 [EXL3 2.5](docs/deepseek-v41-performance.md), EXL3 3.4 and [FITQ 2.60](docs/fitq.md) | `serve-deepseek` | DSpark5 | No |
| [Mistral 5 Nano Balanced](docs/mistral5-native.md) | `serve-mistral5` | MTP | No |
| Inkling 2 Mini EXL3 | `serve` | Prompt lookup | With tower |
| Inkling 2 Mini GGUF Q3/Q4 | `serve-gguf` | Prompt lookup | No |
| HY4 Flash EXL3 4.875 and 8.0 | `serve-hy4` | DFly2 | No |

Clef and RLCD expose a decision API. Qwen Image and MiniMax H3 Image
generate and edit images. Wan 2.2 generates video from text or a first frame.
Video and audio are not chat inputs. Query `GET /v1/models` for capabilities.

MiMo V2.6 and Qwen3.8 Flash Next lack end-to-end results for this release.
Cyber-Frost NVFP4 runs under external vLLM. Weights and external runtimes
are not included.

## Build

The supported build is Linux x86-64 with an NVIDIA driver compatible with CUDA
13.1, the CUDA 13.1 toolkit, CMake 3.24 or newer, a supported C++ compiler,
and Rust from the pinned `rust-toolchain.toml` (Rust 1.97.1).

```sh
git clone https://github.com/SourceHat/AmpWeave.git
cd AmpWeave

cargo run --release --locked -p ampweave-tools -- prepare-native --reference-flash --comfy-int8
cargo build --release --locked -p ampweave --features native

export LD_LIBRARY_PATH="/usr/local/cuda-13.1/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
target/release/ampweave doctor --build-only
```

The full build stages pinned sources under `.work` and emits SM80 and SM120
CUDA targets. If you previously prepared a subset, set `AMPWEAVE_NATIVE_DEPS`
to a new absolute directory and add `--out "$AMPWEAVE_NATIVE_DEPS"` to the
preparation command. The reported hardware tests were on SM80. CPU-only protocol and
format tests can run without CUDA; native serving requires the CUDA runtime.

## Quick start

Use a complete Qwen4 EXL3 checkpoint with its tokenizer, MTP weights
and vision tower. The tested 35B K8 pack was
[SourceHat-Labs/Qwen4-35B-A3B-EXL3-8.68bpw](https://huggingface.co/SourceHat-Labs/Qwen4-35B-A3B-EXL3-8.68bpw/tree/ca44807e9fedd6b958ef56049a2aaaf50dcd3312).
The K8 pack uses 8-bit routed experts and averages 8.681 bits per text
weight including scales and retained text tensors. The complete snapshot
contains 81.61 GB of weights, including the original BF16 Engram table.
Use NVMe storage for the lookup shards. The download example uses the
Hugging Face `hf` CLI. Choose a GPU UUID from
`nvidia-smi -L`. This example starts a single 32K slot on loopback.

```sh
MODEL_DIR="/path/on/nvme/to/qwen4-k8"
hf download SourceHat-Labs/Qwen4-35B-A3B-EXL3-8.68bpw \
  --revision ca44807e9fedd6b958ef56049a2aaaf50dcd3312 --local-dir "$MODEL_DIR"

GPU_UUID="GPU-your-device-uuid"

target/release/ampweave serve-qwen4 \
  --device "$GPU_UUID" \
  --model-dir "$MODEL_DIR" \
  --served-model-name local-model \
  --mtp-depth 2 --int8-draft-head --int8-draft-experts --mixed-draft \
  --vision --vision-device cpu \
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

Run the included [local check](docs/serving.md#local-check) on an idle server:

```sh
python3 -B tools/ampweave/check_chat.py --port 8000 --model local-model --drafts
```

For a remote bind, set `AMPWEAVE_API_TOKEN`, use an intentional interface,
and send `Authorization: Bearer ...`. The server supports `stream: true` for
server-sent events. See [`docs/serving.md`](docs/serving.md) for tools,
structured output, image parts, memory sizing, and multi-GPU placement.

## Structured output and image input

Request `json_object` or `json_schema` using `response_format` in Chat
Completions or `text.format` in Responses. The server validates generated
JSON and returns HTTP 422 for invalid output, or a failure event once
streaming begins. See [the structured output contract](docs/serving.md#structured-output)
for examples and error handling.

Image input uses ordered, inline PNG or JPEG parts. **Vision runs on CPU by
default** when enabled, leaving more VRAM for KV. On one 48 GiB card,
Qwen4 K8 had 706,048 KV tokens with CPU vision versus 359,680 with CUDA
vision. Use `--vision-device cuda` for faster image processing if you can
spare that memory. See [image input](docs/serving.md#image-input) for
measurements, host requirements and a request example.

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
| DeepSeek V4.1 Flash 1214 FITQ 2.60 | Uncached, 33,632 / 495,950 tokens | 311.8 / 274.4 | One short greedy counting response with DSpark5 | 59.1 |
| Mistral 5 Nano FP16 | 16K / 65K / 490K prompts | 1,116 / 1,116 / 1,006 | Streaming generated-token rate | 57.08 |
| Mistral 5 Nano FP8 K/V + FP16 DSA | 16K / 65K / 490K prompts | 1,035 / 1,024 / 923 | Streaming generated-token rate | 57.57 |

The [FITQ row](docs/fitq.md#measured-checks) comes from 0.1.1 validation.
The other rows are historical tuning results. These workloads differ in
length, concurrency and cache state. See the
[DeepSeek EXL3](docs/deepseek-v41-performance.md),
[Mistral](docs/mistral5-native.md) and [Qwen](docs/text-sampling.md)
measurements for the conditions of each run.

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

After `cargo fetch --locked`, the CPU checks need no model or GPU:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo test --workspace --locked --offline
python3 -B -m unittest discover -s tools/ampweave -p 'test_*.py'
```

See [release notes](RELEASE.md), [acceptance checks](docs/open-source-release-plan.md)
and the [container instructions](docs/serving.md#containers).

## License

AmpWeave is licensed under [Apache-2.0](LICENSE). Model weights, tokenizers,
CUDA dependencies and base images keep their own terms. See
[third-party notices](THIRD_PARTY.md) before redistribution.
