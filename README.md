<p align="center">
  <img src="docs/assets/ampweave.svg" width="100%" alt="AmpWeave — native inference in Rust and CUDA">
</p>

<p align="center">
  <a href="RELEASE.md"><img src="docs/assets/platform.svg" alt="v0.2.2 · CUDA 13.1 · Linux x86-64 · Apache 2.0" width="380"></a>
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

**New in 0.2.2:** Vision chat now budgets each screenshot separately.
Long conversations can include multiple 4K or 8K images, subject to context
and memory. All CPU vision towers can reuse projections, and recurrent
decoders protect independent conversations when checkpoints fill.
See [image resolution and limits](docs/serving.md#screenshot-resolution-and-limits).

**[Download Linux CUDA binaries](https://github.com/SourceHat/AmpWeave/releases/download/v0.2.2/ampweave-0.2.2-linux-x86_64-cuda13.1.tar.gz)**
 · [Source archive](https://github.com/SourceHat/AmpWeave/releases/download/v0.2.2/ampweave-0.2.2-source.tar.gz)
 · [Release notes](RELEASE.md)
 · [Model recipes](docs/model-recipes.md)
 · [Qualification](docs/qualification.md)

## Quick start

This example serves **Qwen4 35B K8** on one GPU with a 32K context,
speculative decoding, and CPU vision. The [tested configuration](docs/model-support-matrix.md)
used one 64 GiB SM80 card. The checkpoint is separate from the engine.

### Install

Use x86-64 Linux with glibc 2.39 or later, a compatible NVIDIA driver,
and CUDA 13.1 cuBLAS (`libcublas.so.13` and `libcublasLt.so.13`).
The hardware results are for SM80.
Allow at least 82 GB for this checkpoint, in addition to the binary and
any download cache. The CPU image encoder needs host memory and CPU time;
the GPU still runs the language model.

```sh
release=https://github.com/SourceHat/AmpWeave/releases/download/v0.2.2
archive=ampweave-0.2.2-linux-x86_64-cuda13.1.tar.gz
curl -fLO "$release/$archive"
curl -fLO "$release/SHA256SUMS"
awk -v file="$archive" '$2 == file' SHA256SUMS | sha256sum -c - &&
  tar -xzf "$archive"
cd ampweave
sha256sum --quiet -c SHA256SUMS
export PATH="$PWD/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-13.1/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ampweave --version
ampweave doctor --build-only
```

Expect `ampweave 0.2.2` and `"native_build": true`. The build check does
not allocate a GPU. Next, [download the checkpoint](#download-the-checkpoint).

### Build

<details>
<summary>Build the native server from the tagged source instead</summary>

Use Linux x86-64, a CUDA 13.1 toolkit and compatible NVIDIA driver,
CMake 3.24+, a CUDA-compatible C++ compiler, Git, and Rustup. The repository
pins Rust 1.97.1.

```sh
git clone --branch v0.2.2 --depth 1 https://github.com/SourceHat/AmpWeave.git
cd AmpWeave

cargo run --release --locked -p ampweave-tools -- \
  prepare-native --reference-flash --comfy-int8
cargo build --release --locked -p ampweave --features native

export LD_LIBRARY_PATH="/usr/local/cuda-13.1/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$PWD/target/release:$PATH"
ampweave doctor --build-only
```

Look for `"native_build": true`. This checks the build without allocating
a GPU. For a nonstandard toolkit path or a container, see
[build settings](docs/serving.md#build-settings) and [containers](docs/serving.md#containers).

</details>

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

CUDA_VISIBLE_DEVICES="$GPU_UUID" ampweave serve-qwen4 \
  --model-dir "$MODEL_DIR" \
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

Match the checkpoint to its loader. The [model recipes](docs/model-recipes.md)
list the required files and switches. The [hardware results](docs/model-support-matrix.md)
distinguish tested configurations from implementations awaiting qualification.

| Model | Command | Draft method | Image input |
| :--- | :--- | :--- | :--- |
| Qwen4 35B K8 and Cyber-Frost EXL3 K6/K8 | `serve-qwen4` | MTP + lookup | Yes |
| [GLM 5.3 Flash and Apex](docs/glm5-next.md) | `serve-glm5` | MTP | Yes |
| [Inkling 2 Mini EXL3](docs/ampweave-v1.md) | `serve` | Prompt lookup | With tower |
| [Inkling 2 Mini GGUF Q3/Q4](docs/model-recipes.md#inkling-2-mini) | `serve-gguf` | Prompt lookup | Matching companion |
| [DeepSeek 1214 EXL3](docs/deepseek-v41-performance.md) | `serve-deepseek` | DSpark5 | CPU |
| [DeepSeek 1214 FITQ 2.60](docs/fitq.md) | `serve-deepseek` | DSpark5 | Dense companion |
| [Mistral 5 Nano Balanced](docs/mistral5-native.md) | `serve-mistral5` | MTP | Appended projector |
| [HY4 Flash EXL3 4.875 and 8.0](docs/model-recipes.md#hy4-flash-exl3) | `serve-hy4` | DFly2-B6 | No |

**[Other endpoints](docs/decision-and-media.md):** Clef and RLCD score decisions. Qwen Image and MiniMax
H3 Image generate and edit images. Wan 2.2 generates video from text or a
first frame. Chat does not accept audio or video.

**Coverage limits:** MiMo V2.6 and Qwen3.8 Flash Next lack end-to-end
results for this release. Cyber-Frost NVFP4 uses external vLLM.
[See every status](docs/model-support-matrix.md#other-endpoints).

## Performance

For the 0.2.1 Qwen4 cache replay, see the
[patch qualification](docs/qualification.md#qwen4-cache-replay).

The main decode and prefill tables show 0.2.0 on SM80, using the same
settings and prompts as the [0.1.1 controls](docs/qualification.md#comparison-with-011).
Rates are median **tokens per second** across five runs after warmup.

### Decode

Output after the first token. Aggregate rates include all concurrent
clients, with the client count in parentheses.

| Workload | Single | Aggregate |
| --- | --- | --- |
| Qwen4 K8 / 48 GiB | 52.90 | 77.30 (2) |
| Qwen4 K8 / 64 GiB | 52.16 | 125.58 (4) |
| Nano / FP16 | 56.03 | 52.94 (3) |
| Nano / FP8 KV | 56.22 | 52.60 (4) |
| DeepSeek / FITQ | 72.58 | - |
| DeepSeek / EXL3 2.5 | 47.57 | 97.65 (3) |

The matched FITQ benchmark uses one slot. The separate
[multi-session recipe](docs/qualification.md#fitq-with-automatic-kv-sizing)
served **113.81 tok/s across 4 clients**
and 70.75 tok/s with one client on three 64 GiB GPUs.
It used DSpark5, CPU vision and 1,957,120 shared KV positions.

**HY4 Flash** roughly tripled its single-request decode rate
with DFly2-B6. These [paired tests](docs/qualification.md#dfly2-b6-on-hy4)
toggle drafting within 0.2.0 on 64 GiB cards. Both paths returned the
same answer in every pair.

| HY4 Flash | Target only | DFly2-B6 |
| --- | --- | --- |
| 4.875 bpw / 2 GPUs | 30.68 | 92.13 |
| 8.0 bpw / 3 GPUs | 27.50 | 84.61 |


### Prefill

Uncached input tokens processed per second, grouped by prompt length.

| Workload | 4K input | 16K input |
| --- | --- | --- |
| Qwen4 K8 / 48 GiB | 2,158.14 | 2,111.42 |
| Qwen4 K8 / 64 GiB | 1,688.92 | 1,636.70 |
| Nano / FP16 | 1,091.50 | 1,055.15 |
| Nano / FP8 KV | 1,011.95 | 968.95 |
| DeepSeek / FITQ | 361.05 | 339.60 |
| DeepSeek / EXL3 2.5 | 887.40 | 886.95 |

The separate four-slot FITQ run processed 352.85 tok/s at 4K and 343.96 tok/s at 16K.

Qwen4 was measured with CPU vision enabled. The historical Qwen4
text-only experiments below used different kernels and larger prefill
chunks. Use the matched version comparison to assess regressions.

See the [0.1.1 comparison and variability](docs/qualification.md#matched-performance)
for prompt lengths, time to first token, queue latency and acceptance
rates. These short counting
and key-retrieval benchmarks do not predict every workload. The slot
counts from automatic sizing below come from separate runs.

**While another request was loading a long prompt**, a 59-token
FITQ response went from 27.84 s to
2.15 s. Giving DSpark time between prompt chunks
raised stream decode from 2.12 to
34.96 tok/s. Concurrent prefill dropped from
271 to 179 tok/s during that interval.
This [five-run contention test](docs/qualification.md#fitq-under-continuous-prefill)
compares two builds from the 0.2.0 cycle, separately from the 0.1.1 comparisons.

![Single stream and aggregate decode in tokens per second, with client counts in parentheses. Each panel has its own zero-based scale.](docs/assets/decode.svg)

<details>
<summary><strong>Uncached prefill at 4K and 16K</strong></summary>

![Uncached prefill in input tokens per second. Each panel has its own zero-based scale.](docs/assets/prefill.svg)

</details>

To reproduce the short benchmark, use a dedicated idle server, a fresh
client process and the same checkpoint. Set the width to the number of
clients to run together, up to the server's active limit:

```sh
python3 -B tools/ampweave/benchmark_release.py --model local-model \
  --url http://127.0.0.1:8000 --width 1 --repeats 5
```

<details>
<summary><strong>Historical experiments: how we hill-climbed kernel and scheduler performance</strong></summary>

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

The request limit includes input **and** generated tokens. A replica
shares its KV pool across active requests. A slot can accept a shorter
request when another full context would have to queue. The numbers below
come from automatic sizing on dedicated cards. See the [largest verified
inputs](docs/model-support-matrix.md#qualified-chat-paths) and read the
live metrics before setting your own limits.

| Configuration | Shared KV tokens | Slots |
| --- | --- | --- |
| Qwen4 K8, CUDA vision (48 GiB) | 345,344 | 1 |
| Qwen4 K8, CPU vision (48 GiB) | 691,456 | 2 |
| Qwen4 K8, CPU vision (64 GiB) | 1,947,904 | 4 |
| Cyber-Frost EXL3 K6 | 1,287,424 | 3 |
| DeepSeek 1214 FITQ 2.60 | 1,957,120 | 4 |
| DeepSeek 1214 EXL3 2.5 | 4,488,192 | 8 |
| Nano Balanced, FP16 | 1,431,040 | 3 |
| Nano Balanced, FP8 KV | 2,398,976 | 5 |

![Shared KV positions for Qwen4 with CUDA and CPU vision, and for Nano with FP16 and FP8 KV. Each pair has its own zero-based scale.](docs/assets/kv-capacity.svg)

On a 48 GiB Qwen4 K8 card, the CPU encoder provided **2.00x the shared KV**
of the CUDA encoder. A first image took 3.31 seconds on CPU and
0.22 seconds on CUDA. Choose [CPU or CUDA vision](docs/serving.md#image-input)
according to the workload. [Nano](docs/mistral5-native.md) keeps the DSA
index in FP16 in both modes. [DeepSeek](docs/model-recipes.md#deepseek-v41-flash-1214)
uses a separate memory budget for each pipeline rank.

## API guide

| Task | Endpoint |
| :--- | :--- |
| [Discover models](docs/serving.md#model-commands) | `GET /v1/models` |
| [Chat with text or images](docs/serving.md#image-input) | `POST /v1/chat/completions` |
| [Continue a conversation](docs/serving.md#api) | `POST /v1/responses` |
| [Check readiness](docs/serving.md#api) | `GET /readyz` |
| [Read KV capacity](docs/serving.md#memory-and-concurrency) | `GET /metrics` |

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

See [release notes](RELEASE.md), [acceptance checks](docs/open-source-release-plan.md),
[containers](docs/serving.md#containers), [contributing](CONTRIBUTING.md)
and [security reporting](SECURITY.md).

## License

AmpWeave is licensed under [Apache-2.0](LICENSE). Model weights, tokenizers,
CUDA dependencies and base images keep their own terms. See
[third-party notices](THIRD_PARTY.md) before redistribution.
