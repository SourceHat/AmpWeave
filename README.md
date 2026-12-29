<p align="center">
  <img src="docs/assets/ampweave.svg" width="100%" alt="AmpWeave — native inference in Rust and CUDA">
</p>

<p align="center">
  <a href="RELEASE.md"><img src="docs/assets/platform.svg" alt="v0.1.1 · CUDA 13.1 · Linux x86-64 · Apache 2.0" width="380"></a>
</p>

<p align="center">
  <a href="#quick-start"><strong>Quick start</strong></a> &emsp;
  <a href="#models">Models</a> &emsp;
  <a href="#performance">Performance</a> &emsp;
  <a href="docs/serving.md">Serving guide</a> &emsp;
  <a href="docs/model-support-matrix.md">Hardware results</a>
</p>

**AmpWeave runs local models on NVIDIA GPUs.** Point it at a supported
checkpoint and serve OpenAI-style Chat Completions and Responses from a
single native process. The inference server needs neither Python nor PyTorch.

It streams text and tool calls, validates structured JSON, and accepts
ordered images on supported checkpoints. Paged KV, prefix reuse, and
verified speculative decoding let multiple requests share the same GPUs.

> **[What's new in 0.1.1](RELEASE.md)** · CPU vision by default, verified
> FITQ drafting, and explicit errors for invalid structured output.

## Quick start

This example serves **Qwen4 35B K8** on one GPU with a 32K context,
speculative decoding, and CPU vision. The [tested configuration](docs/model-support-matrix.md)
used one 64 GiB SM80 card. The checkpoint is separate from the engine.

### Build

Use Linux x86-64, a CUDA 13.1 toolkit and compatible NVIDIA driver,
CMake 3.24+, a CUDA-compatible C++ compiler, Git, and Rustup. The repository
pins Rust 1.97.1.

```sh
git clone --branch v0.1.1 --depth 1 https://github.com/SourceHat/AmpWeave.git
cd AmpWeave

cargo run --release --locked -p ampweave-tools -- \
  prepare-native --reference-flash --comfy-int8
cargo build --release --locked -p ampweave --features native

export LD_LIBRARY_PATH="/usr/local/cuda-13.1/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
target/release/ampweave doctor --build-only
```

Look for `"native_build": true`. This checks the build without allocating
a GPU. For a nonstandard toolkit path or a container, see
[build settings](docs/serving.md#build-settings) and [containers](docs/serving.md#containers).

### Download the checkpoint

The [8.68 bpw pack](https://huggingface.co/SourceHat-Labs/Qwen4-35B-A3B-EXL3-8.68bpw/tree/ca44807e9fedd6b958ef56049a2aaaf50dcd3312)
contains 81.61 GB of weights, including vision, MTP, and the BF16 Engram
lookup table. Use NVMe for the lookup shards. Choose an available GPU UUID
from `nvidia-smi -L` and install the `hf` CLI for the download.

```sh
MODEL_DIR="/path/on/nvme/to/qwen4-k8"
hf download SourceHat-Labs/Qwen4-35B-A3B-EXL3-8.68bpw \
  --revision ca44807e9fedd6b958ef56049a2aaaf50dcd3312 --local-dir "$MODEL_DIR"
nvidia-smi -L
```

### Serve

```sh
GPU_UUID="GPU-your-device-uuid"

target/release/ampweave serve-qwen4 \
  --device "$GPU_UUID" --model-dir "$MODEL_DIR" \
  --served-model-name local-model \
  --mtp-depth 2 --int8-draft-head --int8-draft-experts --mixed-draft \
  --vision --vision-device cpu \
  --max-context 32768 --kv-tokens 32768 --max-running 1 \
  --host 127.0.0.1 --port 8000
```

### Send a request

In another terminal, wait for `/readyz` to return HTTP 200 and try:

```sh
curl -fsS http://127.0.0.1:8000/readyz
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "local-model",
    "messages": [{"role": "user", "content": "Reply with JSON {\"ok\":true}"}],
    "response_format": {"type": "json_object"},
    "max_tokens": 60
  }'
```

The JSON in `choices[0].message.content` should parse to `{"ok":true}`.
Run the [local check](docs/serving.md#local-check) on an idle server to
verify both JSON formats, streaming, and accepted draft tokens:

```sh
python3 -B tools/ampweave/check_chat.py --port 8000 --model local-model --drafts
```

For a remote bind, set `AMPWEAVE_API_TOKEN` in the server environment and
send `Authorization: Bearer ...` with each API call.

## Models

These chat configurations passed the applicable API checks on NVIDIA SM80
cards. Each supports text, streaming, tools, and JSON. The
[hardware results](docs/model-support-matrix.md) list the GPU layout,
context ceiling, and actual retrieval length for each configuration.

| Model | Command | Draft method | Image input |
| :--- | :--- | :--- | :--- |
| Qwen4 35B K8 and Cyber-Frost EXL3 K6/K8 | `serve-qwen4` | MTP + lookup | Yes |
| [GLM 5.3 Flash and Apex](docs/glm5-next.md) | `serve-glm5` | MTP | Yes |
| [Inkling 2 Mini EXL3](docs/ampweave-v1.md) | `serve` | Prompt lookup | With tower |
| Inkling 2 Mini GGUF Q3/Q4 | `serve-gguf` | Prompt lookup | No |
| [DeepSeek 1214 EXL3](docs/deepseek-v41-performance.md) and [FITQ](docs/fitq.md) | `serve-deepseek` | DSpark5 | No |
| [Mistral 5 Nano Balanced](docs/mistral5-native.md) | `serve-mistral5` | MTP | No |
| HY4 Flash EXL3 4.875 and 8.0 | `serve-hy4` | DFly2 | No |

**Other endpoints:** Clef and RLCD score decisions. Qwen Image and MiniMax
H3 Image generate and edit images. Wan 2.2 generates video from text or a
first frame. Chat does not accept audio or video.

**Coverage limits:** MiMo V2.6 and Qwen3.8 Flash Next lack end-to-end
results for this release. Cyber-Frost NVFP4 uses external vLLM.
[See every status](docs/model-support-matrix.md#other-endpoints).

## Performance

### Decode

Generated tokens per second after prefill. Aggregate rates sum all requests
in the batch; a dash means the workload was not measured.

| Model | Single tok/s | Aggregate tok/s |
| :--- | ---: | ---: |
| [Qwen4 35B](docs/text-sampling.md) | **167.98** | **434.25** (4) |
| [DeepSeek EXL3 2.5](docs/deepseek-v41-performance.md) | — | **106.5** (3) |
| [DeepSeek FITQ 2.60](docs/fitq.md#measured-checks) | **59.1** | — |
| [Nano FP16](docs/mistral5-native.md) | **57.08** | — |
| [Nano FP8 K/V](docs/mistral5-native.md) | **57.57** | — |

### Prefill

Input tokens processed per second. Read the prompt lengths and rates
from left to right in the same order.

| Model | Prompt tokens | Prefill tok/s |
| :--- | ---: | ---: |
| Qwen4 35B | 4,101 / 16,389 | **5,248 / 4,962** |
| DeepSeek EXL3 2.5 | 3 × 12,019 | **1,108** |
| DeepSeek FITQ 2.60 | 33,632 / 495,950 | **311.8 / 274.4** |
| Nano FP16 | 16K / 65K / 490K | **1,116 / 1,116 / 1,006** |
| Nano FP8 K/V | 16K / 65K / 490K | **1,035 / 1,024 / 923** |

The FITQ numbers come from the 0.1.1 checks. The others are historical
tuning runs on SM80. DeepSeek uses V4.1 Flash 1214; Nano uses Mistral 5
Nano Balanced with FP16 DSA. Qwen4 used cold prompts for prefill and a restored
32K prefix for decode. DeepSeek EXL3 used three concurrent 192-token
outputs. FITQ used one short greedy counting task. Nano used streaming
decode at 200 W. Compare like workloads, not rows across models.

<details>
<summary><strong>How we hill-climbed kernel and scheduler performance</strong></summary>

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

</details>

## KV capacity

The context limit applies to **one request**, including generated tokens.
Active requests share a pool on each replica. Compare bars within each
pair; the two models use different scales.

![Shared KV tokens: Qwen4 K8 on 48 GiB, 359,680 with CUDA vision and 706,048 with CPU vision. Nano Balanced on 64 GiB, 1,339,904 with FP16 KV and 2,229,760 with FP8 KV.](docs/assets/kv-capacity.svg)

- **Qwen4 K8:** CPU vision is the default when images are enabled. On a
  48 GiB card it raised the pool from 359,680 to 706,048 tokens. For
  [lower image latency](docs/serving.md#image-input), use `--vision-device cuda`.
- **Nano Balanced:** on one 64 GiB card, FP16 held 1,339,904 tokens.
  FP8 K/V with FP16 DSA held 2,229,760 and handled four prompts near 497,500
  tokens plus a shorter fifth request in the [capacity test](docs/mistral5-native.md#shared-pool-and-overload).
- **DeepSeek EXL3 2.5:** three peer-connected 64 GiB cards provided
  1,572,864 shared KV positions, enough for three 524,288-token slots.
  The [FITQ 2.60 configuration](docs/fitq.md) uses a different layout.

## API guide

| Task | Endpoint | Guide |
| :--- | :--- | :--- |
| Discover capabilities | `GET /v1/models` | [Model commands](docs/serving.md#model-commands) |
| Chat, stream, or call tools | `POST /v1/chat/completions` | [Image input](docs/serving.md#image-input) |
| Continue a conversation | `POST /v1/responses` | [Stateless requests](docs/serving.md#api) |
| Check readiness or capacity | `GET /readyz` and `GET /metrics` | [Memory and concurrency](docs/serving.md#memory-and-concurrency) |

Use `response_format` in Chat Completions or `text.format` in Responses.
The server validates generated JSON. Invalid output returns HTTP 422 or a
failure event if streaming has already begun. See
[structured output](docs/serving.md#structured-output) for the full contract.

[Enable the appropriate drafter](docs/serving.md#speculative-decoding) at
startup. To run a control request, send `"speculative_decoding": false`.
Use an idle server when comparing draft counters or measuring decode speed.
Short requests can wait behind long prompts when every slot is occupied.

## Verification and release

[![CPU checks](https://github.com/SourceHat/AmpWeave/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/SourceHat/AmpWeave/actions/workflows/check.yml)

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
