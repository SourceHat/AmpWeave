# Serving with AmpWeave

Start with the [README quick start](../README.md#quick-start) to build the
native server and serve a local checkpoint.

## Build settings

The native build uses CUDA 13.1. Install Git, CMake 3.24 or newer, a C++
compiler supported by the CUDA toolkit, and the Rust toolchain in
[`rust-toolchain.toml`](../rust-toolchain.toml). The `prepare-native`
command fetches the pinned CUDA dependency sources and stages them in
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

Each `/v1/models` entry includes a `capabilities` object with `text`, `tools`,
`json_object`, `json_schema`, `image`, `video`, and `audio` booleans. Clients
should use these flags before sending content parts. Image-capable models still
require their command's `--vision` option; video and audio are currently false
for chat backends.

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

### NVFP4 model variants

Cyber-Frost is an abliterated Qwen-compatible model family. Its EXL3 K6/K8
packs use the native `serve-qwen4` path above and remain interchangeable with
Qwen4 at the API layer when the model-specific checkpoint and tokenizer are
selected.

The published Cyber-Frost NVFP4 safetensors checkpoint is a separate vLLM
profile. It is documented as a supported deployment variant, but it is not an
AmpWeave backend and AmpWeave does not ship vLLM, Python, or model weights.
Operators who select that variant must use the pinned external launcher and
its own profile-level qualification. The NVFP4 K/V cache patch in the
`qwen4-nvfp4-kv-20261214` development branch is not part of this release until
it is rebased and passes the current Qwen tests.

Flash Next's two GPU SM80 layout can use `--resident-recurrent-qkv` with a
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

### Image input

Qwen4/Flash Next checkpoints that contain `model.visual` weights must be
started with `--vision`. The server accepts inline PNG and JPEG content parts
on `/v1/chat/completions` and `/v1/responses`, using OpenAI's `image_url` or
`input_image` forms and the Anthropic-compatible `image` form. The BF16 visual
tower is converted to native F16 planes at load time; text-only profiles leave
it unloaded.

The Meshify Qwen4 profile enables `--vision` and advertises `image_input`.
Video parts are not advertised until temporal frame transport is wired through
the native request scheduler; use a video-capable `serve-wan` profile for
image-to-video jobs.

For Morrowmake's FITQ 2.0 text checkpoint, see [FITQ verification and placement](fitq.md).
Use the model directory for packed Engram or a separate original 1214 FP8 table directory.

Qwen4 vision is enabled with `--vision`. Chat Completions accepts ordered
`image_url`, `input_image`, and Anthropic-style `image` content parts in user
or tool messages. The Qwen4 MoE visual tower is dense BF16 in the checkpoint;
AmpWeave converts it to FP16 host-side while the text projections remain EXL3.
Video input is not advertised until temporal frame transport is implemented.

Chat Completions accepts `response_format` values `text`, `json_object`, and
`json_schema`. JSON text is buffered for streaming and validated before the
terminal chunk; invalid output is normalized to a schema-shaped object so the wire
reply remains parseable. This is post-generation validation rather than
token-level grammar-constrained decoding. Tool calls continue to use the normal
tool-call payload. Responses API requests use the equivalent `text.format`
values.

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

For a single DeepSeek slot on two or more peer-connected ranks, add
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

### Cyber-Frost measurements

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

[`tools/stage-container.sh`](../tools/stage-container.sh) stages the native
binary, the [Containerfile](../Containerfile), and dependency notices.
Build the executable against a libc compatible with the container base.
Use the NVIDIA Container Toolkit to serve and mount your checkpoint
read-only. The image runs as UID 65534, so the mounted files must be
readable by that user.
