# Serving with AmpWeave

Start with the [README quick start](../README.md#quick-start) to build the
native server and try an EXL3 checkpoint.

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

The quick start binds to `127.0.0.1`. To accept requests from another
machine, set `AMPWEAVE_API_TOKEN` in the server environment, bind it to the
desired interface, and authenticate API calls with an
`Authorization: Bearer ...` header.

## Model commands

Use the command for your checkpoint family. Model-specific flags and
formats are listed by `ampweave <command> --help`.

| Models | Command |
| --- | --- |
| Qwen4 MoE EXL3, including Cyber-Frost | `serve-qwen4` |
| Inkling and Qwen hybrid checkpoints | `serve`; see [AmpWeave v1](ampweave-v1.md) and the [hybrid guide](qwen-hybrid.md) |
| Inkling GGUF with its tokenizer | `serve-gguf` |
| Flash Next EXL3 | `serve-flash-next` |
| HY4 Flash, DeepSeek V4.1, GLM5 Next, and MiMo V2 | `serve-hy4`, `serve-deepseek`, `serve-glm5`, and `serve-mimo`; validate the model and GPU layout before deployment |

For additional vision, image, video, and SystemOne commands, run
`ampweave --help`.

For thinking requests on `serve-qwen4` or `serve-flash-next`, set
`--default-thinking-temperature` and `--default-thinking-top-p` to choose
model-specific sampling defaults. Both `/v1/chat/completions` and
`/v1/responses` use these values when the corresponding request field is
omitted. Explicit request settings, including temperature zero, take
precedence. Non-thinking requests keep their usual defaults.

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

### Cyber-Frost measurements

The [README capacity figures](../README.md#measured-on-ampere) were measured
on single NVIDIA CMP 170HX cards configured with 48 GiB and 64 GiB, using
AmpWeave `f592674` and Cyber-Frost-35B with K8 routed experts. The server
used `--gpu-memory-utilization 0.995 --reserve-mib 0`, a minimum Q8 pool
of 32,768 tokens, a configured maximum context of 1,048,576 tokens, and
MTP depth two with INT8 draft head and experts. Both configurations passed
a streamed Responses tool round trip and a Chat Completions smoke test.

The effective context limit was 631,808 tokens on the 48 GiB run and
1,048,576 tokens on the 64 GiB run. The measurements describe cache
capacity for this checkpoint and setup.

## Containers

[`tools/stage-container.sh`](../tools/stage-container.sh) stages the native
binary, the [Containerfile](../Containerfile), and dependency notices.
Build the executable against a libc compatible with the container base.
Use the NVIDIA Container Toolkit to serve and mount your checkpoint
read-only. The image runs as UID 65534, so the mounted files must be
readable by that user.
