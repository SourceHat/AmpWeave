# Serving with AmpWeave

Start with the [README quick start](../README.md#quick-start) to build the
native server and serve a local checkpoint.

## Build settings

The native build uses CUDA 13.1. Install Git, CMake 3.24 or newer, a C++
compiler supported by the CUDA toolkit, and the Rust toolchain in
[`rust-toolchain.toml`](https://github.com/SourceHat/AmpWeave/blob/main/rust-toolchain.toml). The `prepare-native`
command (`prepare-native --reference-flash --comfy-int8` for the full build)
fetches the pinned CUDA dependency sources and stages them in
`.work/native-input`.

If CUDA is installed at a different path, set `AMPWEAVE_CUDA_ROOT` before
building and add that toolkit's `lib64` directory to `LD_LIBRARY_PATH`
before running. Set `AMPWEAVE_NATIVE_DEPS` to point the build at a
different prepared dependency directory.

## API

AmpWeave serves these endpoints on its native text servers:

| Endpoint | Purpose |
| --- | --- |
| `GET /v1/models` | List served model names. |
| `POST /v1/chat/completions` | Chat with JSON or server-sent events. |
| `POST /v1/responses` | Stateless Responses with JSON or server-sent events. |
| `GET /readyz` | Returns HTTP 200 once the model is ready to serve. |
| `GET /metrics` | Prometheus metrics for requests, queue depth, tokens, and KV pages. |

Set `"stream": true` for server-sent events. Responses clients should set
`"store": false` and send prior input and output items on each turn. For
a function tool call, send a `function_call_output` item with the original
`call_id`.

Native image servers use `POST /v1/images/generations` and
`POST /v1/images/edits`. The video server accepts `POST /v1/videos`;
use `GET /v1/videos/{id}` to check a job and
`GET /v1/videos/{id}/content` to download its output.

Clef and SourceHat RLCD are SystemOne decision checkpoints rather than chat
models. Their native API is `POST /v1/systemone` with a JSON `state` and
non-empty `questions` object. They intentionally return 404 for
`/v1/chat/completions`; use `/v1/models`, `/readyz`, and `/metrics` for the
standard service checks.

The quick start binds to `127.0.0.1`. To accept requests from another
machine, set `AMPWEAVE_API_TOKEN` in the server environment, bind it to the
desired interface, and authenticate API calls with an
`Authorization: Bearer ...` header.

On the chat servers, check `/v1/models` for `text`, `tools`, `json_object`,
`json_schema`, `image`, `vision_device`, `video` and `audio` capabilities.
The [support matrix](model-support-matrix.md) lists the paths exercised on
real hardware. Code paths without matching weights are identified separately.

## Local check

After `/readyz` returns 200, run this on the server machine. Use the model ID
from `/v1/models` and a dedicated idle endpoint so unrelated traffic cannot
change the draft counters. The script uses only the Python standard library
and reads `AMPWEAVE_API_TOKEN` if set.

```sh
python3 -B tools/ampweave/check_chat.py --port 8000 --model local-model --drafts
```

The script checks object and schema output, both streamed and non-streamed.
`--drafts` also requires a correct counting response, accepted proposals,
matching output with speculation disabled and zero new control proposals.
This is a model behavior check as well as a protocol check: if it fails,
inspect the configured template, generation budget, and draft settings.

## Speculative decoding

Set the appropriate switches at startup. Requests use the configured draft
path by default on eligible steps. Send `"speculative_decoding": false` for a
target-only control. A match still needs verification by the target.

| Family | Startup options used in the checks |
| --- | --- |
| Qwen4 and Cyber-Frost EXL3 | `--mtp-depth 2 --short-mtp-depth 3 --int8-draft-head --int8-draft-experts --mixed-draft --prompt-lookup-depth 64 --generated-lookup` |
| GLM5 and Apex EXL3 | `--mtp-depth 1` |
| Mistral 5 Nano Balanced | `--mtp` (one embedded proposal) |
| DeepSeek V4.1 1214 EXL3 | `--dspark --sampled-dspark` (five proposals) |
| DeepSeek V4.1 1214 FITQ | Same two flags plus `--dspark-model-dir "$draft_dir"`; use the [matching donor](fitq.md) |
| HY4 Flash | `--dfly2-b6 "$draft_dir"` with matching DFly2 weights |
| Inkling 2 Mini EXL3 and GGUF | `--prompt-lookup-depth 4` (no neural draft required) |

Monitor `ampweave_draft_proposed_tokens_total` and
`ampweave_draft_accepted_tokens_total` before and after a request.
`ampweave_draft_depth_tokens` describes the configured maximum. A request
can propose fewer tokens at a page boundary, near its output limit or when
a lookup has no match. Accepted counts alone do not measure speedup.

## Model commands

Use the command for your checkpoint family. Model-specific flags and
formats are listed by `ampweave <command> --help`.

| Models | Command |
| --- | --- |
| Qwen4 MoE EXL3 | `serve-qwen4` |
| Cyber-Frost Qwen-compatible EXL3 K6/K8 | `serve-qwen4` (same Qwen4 layout; model-specific checkpoint) |
| Mistral 5 Nano GGUF | `serve-mistral5` |
| Supported AWQ, EXL3, and AmpWeave text packs | `serve` with a snapshot lock; see [AmpWeave v1](ampweave-v1.md) and the [Qwen hybrid guide](qwen-hybrid.md) |
| Inkling GGUF with its tokenizer | `serve-gguf` |
| Flash Next EXL3 | `serve-flash-next` |
| HY4 Flash, DeepSeek V4.1, GLM5 Next, and MiMo V2 | `serve-hy4`, `serve-deepseek`, `serve-glm5`, and `serve-mimo`; validate the model and GPU layout before deployment |
| Qwen Image and MiniMax H3 Image | `serve-qwen-image` and `serve-minimax-h3-image` |
| Wan video | `serve-wan` |

For additional commands, run `ampweave --help`.

### Cyber-Frost and NVFP4

Cyber-Frost is an abliterated Qwen-compatible model family. Its EXL3 K6/K8
packs use the native `serve-qwen4` path above and remain interchangeable with
Qwen4 at the API layer when the model-specific checkpoint and tokenizer are
selected.

The Cyber-Frost NVFP4 safetensors deployment uses external vLLM.
Its weights and runtime are separate from AmpWeave. Neither a native EXL3
pass nor a KV format option establishes NVFP4 weight support.

### Qwen and Flash Next options

The unqualified Flash Next layout for two SM80 GPUs can use `--resident-recurrent-qkv` with a
fixed KV pool and fixed-order matmul. It keeps about 1.76 GiB of reconstructed
FP16 weights across both GPUs to avoid repeating the reconstruction. The
server checks each GPU's configured memory budget before allocating the cache.

For thinking requests on `serve-qwen4` or `serve-flash-next`, set
`--default-thinking-temperature`, `--default-thinking-top-p`, or
`--default-thinking-top-k` to choose model-specific sampling defaults.
Both `/v1/chat/completions` and
`/v1/responses` use these values when the corresponding request field is
omitted. Explicit settings take precedence; temperature zero remains
greedy, and `top_k=0` or `top_k=-1` disables the cutoff. When both are
set, nucleus sampling uses the mass of the top-k candidates. Non-thinking
requests keep their usual defaults.

For Qwen4 agent workloads, use `--default-thinking-temperature 1.0
--default-thinking-top-p 0.95 --default-thinking-top-k 20`. Omitted effort
uses xhigh. Chat preserves `reasoning_content` and accepts `reasoning` as a
fallback for prior assistant text. Responses uses explicit reasoning text
items. Include the original call ID with each tool result.

After three consecutive single calls with the same function and parsed
arguments, each followed by its own matching result ID, Qwen4 adds a
short reminder to use the latest result. The result bodies need not match:
command wrappers often include a new process ID or timing. Pending jobs,
multi-call turns and new user messages do not trigger this reminder. The
reminder neither disables tools nor truncates generation.

## Memory and concurrency

`--max-context` caps each request. `--kv-tokens` sets the shared KV pool, and
`--max-running` sets the number of active request slots. Requests share
that pool; the number of slots does not guarantee that all can reach the
full context limit at the same time.

For Qwen4 MoE, `--gpu-memory-utilization` lets the server fill the available
budget after loading weights and workspace. In this mode, `--kv-tokens`
sets the minimum pool. Set `--mtp-depth` when the checkpoint includes a
compatible MTP block. `--int8-draft-head` and `--int8-draft-experts` are
options for the Qwen4 draft path; the target still verifies proposals with
its original weights.

Qwen4 n-gram lookup reads only requested rows from the checkpoint. On Linux,
replicas that open the same underlying shard files share the file cache.
The kernel may reclaim those pages. Each process has separate row buffers
and each GPU has its own KV cache.

For Qwen4 code editing, use `--prompt-lookup-depth 64 --generated-lookup`
with MTP enabled. A prompt match can supply up to 64 proposals; repeated
generated text can supply up to 32. Without a match, `--mtp-depth` sets
the neural proposal count. `--short-mtp-depth` overrides that count for a
single decoding request below position 8,192. A lookup length is a maximum,
not a guarantee that a block will be copied.

## Image input

Enable the checkpoint's image encoder with `--vision` on `serve-qwen4`,
`serve-glm5`, `serve-flash-next` or `serve-mimo`. The Inkling EXL3
`serve` path detects the tower in its configuration. For supported
experimental SenseNova Loop packs see [hybrid vision](qwen-hybrid.md).
These switches do not add a vision tower to a text-only checkpoint.

Once enabled, the encoder runs on **CPU by default**. The host keeps the
image weights, runs one projection job at a time with `--vision-threads 4`
(range 1 to 64), then hands the merged embeddings to the CUDA decoder.
Allow host RAM for expanded weights and scratch buffers. This saves VRAM
for KV; it does not move text inference to the CPU. To prioritize image
latency, restart with `--vision-device cuda` and recheck the available pool.
Confirm `capabilities.image` and `capabilities.vision_device` in `/v1/models`.

For example, on the same 48 GiB SM80 card with Qwen4 K8 and two slots:

| Vision device | Shared KV tokens | Two images, first order | Reversed order, streamed |
| --- | ---: | ---: | ---: |
| CPU | 706,048 | 3.62 s | 4.63 s |
| CUDA | 359,680 | 0.30 s | 0.38 s |

These are individual end-to-end requests with two synthetic color images,
not encoder microbenchmarks or latency guarantees. Contention matters:
another CPU run took 10.65 and 23.01 seconds. The 64 GiB CPU-vision run
had 1,961,216 shared KV tokens, four slots and a 1,048,576-token request
limit.

Use inline PNG or JPEG content. The order of the parts matters; the prefix
cache includes image identity. Chat accepts `image_url` and Responses accepts
`input_image`. For a small PNG on Linux, send:

```sh
image=$(base64 -w0 image.png)
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' --data-binary @- <<JSON
{"model":"local-model","max_tokens":256,"messages":[{"role":"user","content":[
  {"type":"text","text":"What is shown in this image?"},
  {"type":"image_url","image_url":{"url":"data:image/png;base64,$image"}}
]}]}
JSON
```

Malformed or oversized image parts are rejected. Text-only chat servers
reject image input; audio and video chat parts return HTTP 400. Use
`serve-wan` to generate video from text or a first frame.

## Structured output

For Chat Completions set `response_format` to `{"type":"text"}`,
`{"type":"json_object"}` or a JSON schema. For example:

```json
{
  "model": "local-model",
  "messages": [{"role": "user", "content": "Return exactly {\"ok\":true}"}],
  "max_tokens": 60,
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "result", "strict": true,
      "schema": {
        "type": "object", "required": ["ok"], "additionalProperties": false,
        "properties": {"ok": {"type": "boolean"}}
      }
    }
  }
}
```

Responses uses `text.format` with `type`, `name`, `strict` and `schema`
at the same level. A schema must fit in 64 KiB. Use self-contained
schemas; external references are unsupported. An invalid schema is a
request error (HTTP 400).

The server buffers structured content and validates the generated value.
It can remove a code fence or surrounding prose. It does not invent missing
fields or constrain decoding token by token. A bad result, including a
truncated object, produces HTTP 422 (`invalid_model_output`) before a
non-streaming reply. After a stream starts, check for a Chat error event
or `response.failed` on Responses. Do not treat HTTP 200 alone as success.
A tool call retains its normal function name, ID and arguments; send the
tool result with that ID before requesting the final structured answer.

## DeepSeek placement

See the [FITQ 2.60 bpw instructions](fitq.md) or the
[EXL3 2.5 recipe](deepseek-v41-performance.md) for complete commands.

For DeepSeek V4.1 Flash 1214, use `--prompt-1214` with the matching
checkpoint. Point `--engram-dir` at the verified Engram shards on local
NVMe. The two tables are read ahead using the preceding tokens; they do
not need to fit in GPU memory. `--transport require-peer` requires every
planned GPU link to support peer access, including the draft link.

With `--auto-kv-slot-budget 500000`, a `--kv-tokens` floor of 524288
and `--max-running 1`, the server measures the largest common KV pool
after loading the model and workspace. The slot count is the budget
divided by the actual pool, rounded up. `--max-context` still bounds
each request. `--resident-projections` uses leftover memory on individual
ranks to retain reconstructed weights after the common pool is sized.
On supported checkpoints it then keeps whole eight-way `wo_a` groups
where space remains. Other layers unpack into the original workspace on
demand, with the same reduction and BF16 rounding.

For pipelined EXL3 prefill on peer-connected ranks, add
`--pipeline-prefill` with `--transport require-peer --idle-chunk 256
--mixed-chunk 256`. The scheduler groups up to 16 pages per turn. Each
rank processes one page at a time in prompt order while other ranks
work on adjacent pages. A prefix snapshot still ends the turn. The
workspace and the math within each page keep their 256-row geometry.

DeepSeek's `--dspark` enables greedy proposals. Sampled proposals require
the additional `--sampled-dspark` switch. To compare against the ordinary
target on either model, send `"speculative_decoding": false` with the
same request, seed and sampler settings. Check emitted sequences and
cache usage as well as timing.

With one DSpark5 slot, `--copy-draft` can verify seven proposals from
an exact match in the current prompt or already generated text. Otherwise
it uses DSpark. The worker reports a maximum depth of seven, while the
neural drafter still proposes five. The anchor and proposals fit the
eight-row verification kernels and never cross a private page boundary.
Turning off speculation does not turn off pipelined prompt processing.

### Historical Cyber-Frost measurements

These figures were measured on single NVIDIA CMP 170HX cards using
AmpWeave `f592674` and Cyber-Frost-35B with K8 routed experts.

| GPU memory | Shared Q8 KV tokens | Concurrent slots | Effective context |
| --- | ---: | ---: | ---: |
| 48 GiB | 631,808 | 2 | 631,808 |
| 64 GiB | 1,924,096 | 4 | 1,048,576 |

The server used `--gpu-memory-utilization 0.995 --reserve-mib 0`, a minimum Q8 pool
of 32,768 tokens, a configured maximum context of 1,048,576 tokens, and
MTP depth two with INT8 draft head and experts. Both configurations passed
a streamed Responses tool round trip and a Chat Completions smoke test.

These allocations are specific to this checkpoint and setup.

## Containers

In the source checkout, [`tools/stage-container.sh`](https://github.com/SourceHat/AmpWeave/blob/main/tools/stage-container.sh)
stages the native binary, the [Containerfile](https://github.com/SourceHat/AmpWeave/blob/main/Containerfile)
and dependency notices.
Build the executable against a libc compatible with the container base.
Use the NVIDIA Container Toolkit to serve and mount your checkpoint
read-only. The image runs as UID 65534, so the mounted files must be
readable by that user.

From the repository root after a full native build, stage into a new
directory. The staging command checks the native feature, dependency
revisions and SPDX inventory.

```sh
sh tools/stage-container.sh ./container-context
docker build -f container-context/Containerfile -t ampweave:0.1.1 container-context
docker run --rm ampweave:0.1.1 doctor --build-only
```

For example, to serve one compatible Qwen4 checkpoint on the loopback
interface of a Docker host, export `MODEL_DIR` (absolute path), `GPU_UUID`
and `AMPWEAVE_API_TOKEN`, then run:

```sh
docker run --rm --gpus "device=$GPU_UUID" \
  -e NVIDIA_VISIBLE_DEVICES="$GPU_UUID" -e CUDA_VISIBLE_DEVICES="$GPU_UUID" \
  -e AMPWEAVE_API_TOKEN -p 127.0.0.1:8000:8000 -v "$MODEL_DIR:/weights:ro" \
  ampweave:0.1.1 serve-qwen4 --model-dir /weights --served-model-name local-model \
  --host 0.0.0.0 --port 8000 --max-context 32768 --kv-tokens 32768 \
  --max-running 1 --mtp-depth 2 --vision
```

The container image does not bundle FFmpeg. For Wan output use a runtime
with FFmpeg and libx264 available. A successful `doctor --build-only` checks
the build, not driver access, weight compatibility, or a live inference.
