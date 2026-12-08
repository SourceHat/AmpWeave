# AmpWeave

AmpWeave is a standalone Rust and CUDA inference engine. It serves Inkling
and Qwen models, includes a native SystemOne backend for Clef and RLCD,
and has an experimental GLM5 Next text backend.
See [AmpWeave v1](docs/ampweave-v1.md) for the `ampweave-v1` checkpoint format,
converter, native serving interface, and validation tools. See the
[Inkling measurements](docs/inkling-measurements.md) for tested configurations.

Private development checkout. The eager Qwen3 runner, scheduler, HTTP server,
and replay harness build locally. Start with the [session handoff](HANDOFF.md)
for receipt locations and the restart point. See [status](STATUS.md) for
verified behavior, [CMP results](CMP_SCREEN.md) for measured figures, and the
[approved plan](APPROVED_PLAN.md) for the remaining release gates.

```sh
cargo test --workspace --locked
cargo run --release --locked -p ampweave-tools -- prepare-native
cargo build --release --workspace --features ampweave/native --locked
export LD_LIBRARY_PATH="/usr/local/cuda-13.1/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
target/release/ampweave doctor
```

To stage a private standalone archive after the native workspace build:

```sh
cargo build --release --locked -p ampweave-core --example inkling_tokens
cargo metadata --locked --offline --features ampweave/native --format-version 1 \
  --filter-platform x86_64-unknown-linux-gnu > .work/release-cargo.json
python3 -B tools/stage-release.py --source . --target-dir target \
  --native-deps .work/native-input --cargo-metadata .work/release-cargo.json \
  --out .work/ampweave-linux-x86_64.tar.gz
```

The archive carries the synthetic fixture, its independent verifier,
benchmarks, and dependency notices. Staging checks that the engine includes
native CUDA and records its compiled targets. Use the same target directory
for the builds and Cargo metadata. The archive excludes the real checkpoint.

The server needs Linux x86-64, a compatible NVIDIA driver and CUDA 13.1 cuBLAS.
Rust handles serving, model loading, scheduling, and setup. CMake and nvcc
compile the CUDA kernels from pinned sources staged with Git. The native
build and serving binary have no Python or PyTorch dependency.
Set `"speculative_decoding": false` on a completion request to skip
draft proposals for that request when an MTP head is enabled.
If an older staging directory lacks the EXL3 projection headers, stage to a fresh
path with `prepare-native --out PATH` and point `AMPWEAVE_NATIVE_DEPS` at it
for the build.

The image packages a native Linux x86-64 build with a pinned Ubuntu 24.04
and CUDA 13.1 runtime. The staging command includes the executable and
third-party notices. The image runs as UID and GID 65534.

```sh
sh tools/stage-container.sh .work/container-context
docker build -f .work/container-context/Containerfile -t ampweave:local .work/container-context
docker run --rm ampweave:local --version
```

Use a host with the NVIDIA Container Toolkit to serve. Set `CUDA_UUID`
to the selected GPU and `MODEL_DIR` to a checkpoint readable by the
container user. Set `AMPWEAVE_API_TOKEN` in the calling environment.

```sh
docker run --rm --gpus "device=$CUDA_UUID" --env "NVIDIA_VISIBLE_DEVICES=$CUDA_UUID" \
  --env AMPWEAVE_API_TOKEN --read-only --tmpfs /tmp \
  --mount "type=bind,src=$MODEL_DIR,dst=/model,readonly" -p 127.0.0.1:8000:8000 \
  ampweave:local serve --device "$CUDA_UUID" --bind 0.0.0.0:8000 \
  --model-dir /model --snapshot-lock /model/snapshot.lock.json \
  --max-context 8192 --max-running 2 --kv-tokens 16384
```

Native Inkling also accepts `--gpu-memory-utilization FRACTION` to size
its shared Q8 cache at startup. With this option, `--kv-tokens` is the
minimum; the engine adds complete pages after budgeting weights and
workspace. The fraction reserves headroom on the selected GPU and still
honors an explicit `--vram-limit-mib`. Context and request slots stay fixed.

The Qwen hybrid MTP trial `--hybrid-mixed-draft` allows greedy decode
to keep drafting beside sampled requests and prompt prefill. Those
peers keep ordinary target scoring and cache updates. The trial uses
fixed FP16 accumulation and singleton Q8 reduction order during
verification. Short projections use the original 4- to 8-bit Mul1
weights directly when supported; larger projections keep the same
arithmetic after reconstruction. The trial is off by default.

The working model data is under `.work/models`, with checksum seals under
`.work/seals`. To verify a public checkpoint against its pinned Hub revision
and seal it, run:

```sh
target/release/ampweave-tools seal-snapshot awq14 --download \
  --dir .work/models/awq14 --out .work/seals/awq14.json
```

Omit `--download` for a complete local snapshot. Downloads fill missing files
and verify their checksums before placing them in the snapshot directory.
Use `inspect-model --model-dir ... --snapshot-lock ...` to verify the seal and
every tensor shape before loading a model.
Verification can use one extra CPU thread when two large files have
comparable sizes. The loader checks every digest before allocating GPU memory.

Run GPU commands only on the UUID of a card explicitly released for testing.
`calibrate --device UUID` measures copy bandwidth and BF16 GEMM.
`probe --device UUID --model-dir ... --snapshot-lock ...` compares a real
checkpoint projection and paged causal attention with reference math.
The compact serve invocation, once its probe passes:

```sh
target/release/ampweave serve --device "$released_gpu" \
  --model-dir .work/models/awq4 --snapshot-lock .work/seals/awq4.json \
  --max-context 8192 --max-running 2 --kv-tokens 16384
```

`inspect-glm5 --model-dir PATH` reads the GLM5 Next checkpoint headers.
Add `--draft` to inspect the original MTP weights, either in the main
index or in `mtp.safetensors`. These commands do not allocate GPU memory.
`serve-glm5` loads the native text trunk with a paged Q8 latent cache.
Pass the devices in rank order with repeated `--device UUID` flags, or
through `CUDA_VISIBLE_DEVICES`, and supply `--max-context`,
`--max-running`, and `--kv-tokens`. An optional `--vram-limit-mib`
caps residency per device. Residual transfers use host staging by default.
`--transport p2p` requires an exact peer transfer on every adjacent GPU pair
before selecting peer transfers. `--transport auto` checks each edge and
uses host staging where the peer path fails. Use `--vision` to load the
original image encoder, or `--mtp-depth 1` to enable the original draft head.

`inspect-mimo --model-dir PATH` checks the original MiMo V2 EXL3 text
and MOPD headers. The experimental `serve-mimo` command uses the same
allocation arguments and sends activations through host memory between
devices. It pairs shared Q8 pages with each request's local sliding
window when it saves or restores a prefix. `--mtp-depth 1` selects the
checkpoint's first MOPD head for greedy requests. `--vision` loads the
original image tower for chat requests. `inspect-mimo --vision` checks
its headers without loading the model.

`inspect-flash-next --model-dir PATH` reads the packed n-gram table's
layout and reports its storage size without loading the table into
memory. Add `--vision` to inspect the original image tower. The
experimental `serve-flash-next` command supports paged rotated Q8 with
the standard allocation arguments. `--mtp-depth 2` enables two greedy
proposals from the original draft block. The verifier restores the
recurrent state after a rejection; sampled requests still use target
logits. `--vision` enables the image tower. `--transport require-peer`
requires verified direct transfers between consecutive ranks before
serving. Enabling MTP selects fixed FP32 accumulation for FP16
projections and a Q8 attention reduction determined by each query's
own visible keys. This keeps verification independent of the batch
shape. `--stable-matmul` also selects this arithmetic with MTP off.
`--mixed-draft` lets eligible greedy requests use MTP beside sampled
decode or partial prefill. They share the target forward. Requests that
need sampling still receive full target logits, and prompt and decode
rows take priority over proposal rows in the batch workspace.
`--partitioned-projections` is an opt-in trial that splits narrow
projections in a fixed order and reserves 16 MiB of scratch per GPU.
`--prefetched-projections` is an alternative trial that stages the
same tiles asynchronously while preserving their accumulation order.
For Qwen4 MoE, it also stages wide FP16 projections, including the
original dense vocabulary head used by MTP. Eligible wide projections
use the asynchronous kernels in mixed batches of 33 through 63 rows
and in longer prompt panels through 4,096 rows.
On SM80, eligible complete prompt tiles reuse FP16 weights across
128 rows. In six matched 4,101-token Qwen4-35B-A3B prefill runs on
one CMP 170HX with 1,024-token chunks, throughput went from 2,574 to
2,616 tok/s and all checked logits matched exactly.
Eligible short recurrent panels share a launch for QKV and Z. The
depth-two sampled replay matched all outputs and draft rounds across
one, four and eight requests and gained 0.94-1.40% paired decode speed.
Short dense full-attention panels also share a launch for Q, K, and V.
When only the cache is updated, the launch computes K and V alone.
On the same checkpoint, this separately improved short sampled decode
by 0.71-0.95% paired, with exact outputs and draft rounds.
On SM80, automatic kernels and the prefetch option enable direct cache
page reads and parallel pool ranking for eligible Qwen4 sparse attention. See
[Qwen4 sparse attention on SM80](docs/text-sampling.md#qwen4-sparse-attention-on-sm80)
for the dispatch and measured scope.
`--thin-projections` uses smaller output tiles for short FP16 batches.
Qwen4 MoE selects these tiles with `--prefetched-projections`. On SM80,
that path uses four-column tiles for eligible router and mixer
projections through 48 rows. All tiles preserve the accumulation order.
`--fused-residual-mix` combines the fixed FP16 up projection and
stream mixing for supported four-stream layouts. It keeps the
projection's accumulation order and skips the intermediate FP32
write and read.
`--packed-fixed-projections` tries the fixed projection directly on
four to eight bit Mul1 EXL3 weights for decode and verification batches.
It avoids the dense tile round trip and keeps the original accumulation
order. Other projections retain their existing implementation.
`--paired-expert-projections` tries one launch for the gate and up
projections of eligible 4- and 6-bit Mul1 routed experts at one row.
Native Qwen4 also uses this option for eligible 4-bit panels of two to
four rows when the workspace fits. On compute capability 8.0, eligible
Qwen4 panels of one to three rows reconstruct expert tiles in registers
with the same FP16 operands and FP32 reduction order. The projections
keep their separate scales and use the ordinary grouped kernel for
other shapes.

`serve-qwen4` and `inspect-qwen4` are also available for
`Qwen4MoeForConditionalGeneration` text checkpoints. The server uses the
original routed EXL3 weights and output head. It fetches selected rows from the
indexed BF16 embedding table, so the full table need not reside in RAM or
VRAM. A local checkpoint view can link those shards from a separate volume.
The same scheduler, Q8 cache, and MTP flags apply. The Qwen4-specific
renderer accepts the supplied Jinja template, including its training markers
and thinking controls.

For an upstream MTP-only update, `tools/ampweave/refresh_qwen4_mtp.py`
builds a separate model view. It checks the upstream shard hashes,
confirms that the target tensors are unchanged, and replaces only the
draft tensors. Point `--model-dir` at the new view to use the update.

For the tested Qwen4 text layout on compute capability 8.0, fixed-order
serving automatically selects narrow projections, wide FP16 projections
for prefill and decode, faster recurrent kernels, paired experts,
batched vocabulary projections, and compact sparse attention.
It also widens sparse query batches using existing vocabulary or
attention output buffers. This includes launches with MTP enabled.
With no `--idle-chunk` specified, the preset prefers 2,048 idle prefill
rows, then 1,024, if the workspace fits. The KV pool, prefix quota, and
mixed prefill chunk stay unchanged. Explicit chunk settings take
precedence. Use `--no-auto-kernels` to use the former defaults while
keeping explicit options.

For host transport across GPUs, Qwen4 queues activation copies of at least
128 KiB through two reusable 2 MiB buffers per directed link. Smaller copies
and hosts without portable pinned memory use the ordinary blocking copy.
Medium transfers use balanced chunks to overlap uploads and downloads
within the same buffers.
With 2 MiB transfer chunks, cold prefill on two CMP 170HX cards went from
2,346 to 2,454 tok/s across six matched 4,101-token runs, with exact logits.
Qwen4 defaults to one retained prefix per request slot, with a target
of at least two. Before loading, it selects the largest quota up to
that target that fits the GPU budget. For long prompts, spare memory
can hold an earlier checkpoint 4,096 tokens before the last full page.
An edit after that checkpoint can reuse the unchanged beginning.
Checkpoints share existing KV pages; placement accounts for their
recurrent state. `--prefix-cache-entries 4` pins four exact entries
without the earlier checkpoints; zero disables prefix reuse.
When Qwen4 prompts share a prefix with an active prefill, the scheduler
can save a checkpoint at the last shared page before their paths diverge.
Each request then runs its own suffix and decode with private state.
Flash Next's default remains two.
`--recurrent-fast-path` groups short recurrent updates, prepares each
prompt gate once per token and head, and reuses the draft checkpoint
slot on rejection. Prompt convolution also runs in parallel. This
option is for Qwen4 MoE. Use it explicitly when the automatic preset
does not apply.
With automatic SM80 kernels or explicit prefetch, verification can
reuse the original dense output matrix across up to 32 rows in one panel. Greedy and sampled tail rows
can share that projection when they fit in one panel. On the same
64 GiB card, one greedy plus one sampled row took 1.86 ms instead of
2.90 ms in the projection and readback check. All greedy picks and
sampled score bits matched in the tested layouts. Native Qwen4 accepts
`--mtp-depth 3` and `--mtp-depth 4`; depth two was fastest in the
measured code, reasoning, and explanation replays.
With Qwen4 MTP enabled, `--int8-draft-head` derives an in-memory INT8
copy of the vocabulary projection for proposals. Target scoring and
sampling still use the original head. The extra copy is charged to the
GPU budget (about 486 MiB for Qwen4-35B-A3B); no converted checkpoint
is needed.
`--int8-draft-experts` uses integer tensor cores for Qwen4's routed
MTP experts. The loader packs the original bank in small blocks and
keeps only the INT8 version. The bank takes 765 MiB less on Qwen4-35B-A3B,
so enabling both INT8 draft options still uses about 279 MiB less
weight memory than the original draft setup. Draft routing and attention
keep their original precision, as does target verification.
See [Qwen4 precision on Ampere](docs/text-sampling.md#qwen4-precision-on-ampere)
for the precision split and measured memory and throughput tradeoffs.
Sampled Qwen4 requests can verify MTP proposals with the same per-request
sampler they use with drafting off. The loopback serving check matched
seeded output in a four-request batch with sampled decode, greedy decode,
and prefill. Repeated and extended prompts reused 18,944 cached tokens
and matched their cold controls.
When a sampled verification panel fits, the GPU can return exact score
bits only for tokens near the row maximum. The CPU checks that the
omitted mass cannot change the sampled token. An uncertain draw reads
the original scores and retries with the same random state.
Greedy and sampled requests can share the same projection. A peer
that needs every score receives its own full row.
The four-head attention selector also emits its rounded ranking scores
directly from the projection, keeping the same selected pools and tie order.
On a 64 GiB CMP 170HX with the original 5 bpw EXL3 checkpoint and rotated
Q8 cache, the wider selector raised a 512-token continuation after a
49,152-token restored prefix from 1,492 to 1,711 prompt tokens/s.
All compared logits matched exactly, and single-token forward stayed
at 36.27 ms. These are in-process measurements.

Chat, text completion and image requests ignore parameters they do
not use. Set `parallel_tool_calls: false` to receive at most one
tool call per chat response. Chat and text completions accept an optional
string `cache_salt`; the same salt allows compatible prefixes to reuse
cache pages. Different salts keep prefix reuse separate.

Chat and text completions can take `max_completion_tokens`, `max_tokens`,
or `max_output_tokens`. Without a positive budget, the server generates
until the model stops or it runs out of context or KV pages. It allocates
decode pages as needed so these requests can share the cache.
The Prometheus counter `ampweave_length_stops_total` distinguishes a
`client_budget`, the `context_window`, and the shared `kv_pool` as causes
of the OpenAI `length` finish reason.

Text, image, and SystemOne servers expose Prometheus metrics at `/metrics`
with the same authentication as `/v1/models`. `ampweave_ready`,
`ampweave_active`, and `ampweave_queued` are gauges.
`ampweave_requests_total` counts work submitted to the worker queue;
`ampweave_completed_total` and `ampweave_failed_total` count its outcomes,
including dropped work in the failure count. Token and KV metrics appear
only where the backend measures them. For text servers, multiply
`ampweave_kv_pages` by `ampweave_kv_page_size_tokens` for token capacity by
state. Derive rates from the changes in `ampweave_computed_prompt_tokens_total`
and `ampweave_generated_tokens_total`. Cached prompt tokens have their own
counter and do not contribute to the prefill rate.

During text model startup, `/health` includes the startup stage and
seconds since the last progress update. DeepSeek also reports the
number of trunk layers staged and expected. Authenticated `/metrics`
scrapes expose the same data in `ampweave_startup_stage`,
`ampweave_startup_seconds_since_progress` and, when available,
`ampweave_startup_layers_staged` and `ampweave_startup_layers_expected`.
Layer staging reports weight reads and queued transfers. `/readyz`
returns HTTP 200 only after runtime setup and warmup finish.
For DeepSeek, SIGTERM or Ctrl-C stops startup after the current weight
read completes. Reads with cancellation enabled use chunks of at most
16 MiB. The loader drains queued device transfers before releasing
its buffers and reports genuine I/O failures as errors.

The LTX Remix latent upscaler loads cuDNN 9 from the system library
search path when opened. It uses the original BF16 weights and runs
without Python or PyTorch. Other backends do not load cuDNN.

`inspect-qwen-image --model-dir PATH` checks the Qwen Image 2.1
transformer, text encoder and VAE headers without loading CUDA. Supply
`--latent-tokens` and `--steps` to report the corresponding denoising
schedule. The native pipeline supports text generation and reference
image edits with explicitly supplied initial noise. To serve it:

```sh
ampweave serve-qwen-image --model-dir PATH --device GPU-UUID \
  --served-model-name qwen-image-2.1 --port 8080
```

`/v1/images/generations` accepts text and optional inline references.
`/v1/images/edits` requires references and accepts JSON or multipart
uploads. Each request returns one base64 PNG. The same seed and inputs
repeat on the same build. A one-step request skips the prefix cache.
AmpWeave matches the original CUDA noise for
the tested GPU geometries; explicit noise is available for operator
comparisons. Build with `prepare-native --reference-flash` to enable
the optional `serve-qwen-image --reference-flash` path for the reference
attention arithmetic. It also uses the reference projection shape in the
first denoising step.
The API passed 2048-square generation and two-reference editing at
40 steps, plus a 1024-square four-reference edit. Numerical parity
with Diffusers and the remaining output sizes are still under evaluation.

`inspect-wan --high-noise PATH --low-noise PATH` validates the original
Wan 2.2 A14B FP16 transformer pair without reading tensor payloads.
Use `--image-to-video` for the 36-channel input projection and supply
`--steps`, `--shift`, and `--split-sigma` to inspect the expert handoff.
The native Wan backend includes the FP16 denoiser and two-expert Euler
sampler and original BF16 VAE. Its UMT5 path reads the embedded
SentencePiece model and gathers only referenced embedding rows.
`serve-wan` accepts explicit high- and low-noise checkpoint paths
for either video mode, `--text-encoder`, and `--vae`. It serves
`/v1/videos`, the corresponding job and content routes, and
`/metrics`. MP4 delivery uses an external FFmpeg with `libx264`
(`--ffmpeg` selects the executable). Saved-size video qualification
is still in progress.

`inspect-deepseek` estimates placement of the original DeepSeek V4.1
EXL3 weights and FP8 cache across the requested memory budgets without
opening CUDA. Native text execution reaches the original packed vocabulary
head and includes both Engram layers. Stages exchange only newly written
cache rows and current index selections. The scheduler adapter preserves
the short per-request Engram history and restores it with the rolling
attention windows. Native DSpark reads the original draft layers and
Markov head, and can reuse projected context from the selected target
layer inputs for multiple proposals. The target to draft handoff has
been checked on one GPU by loading the original target stages in order.
Verification and replay in the serving scheduler, cross-device peer
transport, and full quality comparisons remain under evaluation.

The native ConvRot projection reads the original MiniMax INT8 weights
directly. It uses one weight read for one or two activation rows and
bounded CUDA GEMM tiles for larger batches. Projections such as Q, K and V
can share one rotated INT8 activation tile when they use the same input
and rotation. Stage CUDA INT8 attention with `prepare-native --comfy-int8`
to load the H3 Image denoiser with its checkpoint-selected attention.
Stage the reference attention kernels as well with
`prepare-native --reference-flash` before building the native H3 server.

```sh
ampweave serve-minimax-h3-image --device GPU-UUID --served-model-name minimax-h3-image \
  --denoiser DENOISER --conditioner CONDITIONER --tokenizer TOKENIZER --visual-vae VAE
```

The H3 command serves text-to-image through `/v1/images/generations`
and returns one RGB PNG. Select `--default-size` and `--steps` for the
desired defaults; repeat `--size` to restrict available dimensions.
Six-step, 128-square generation matched the reference sampler and
reached 0.051% relative RMS error in the decoded image. The HTTP test
repeated a 256-square render byte for byte and returned a 4096-square
RGB PNG with the six-step default. The preview edit path accepts up to
two references via JSON or multipart uploads; one-reference requests
passed both transports. Edit parity, prompt enhancement and the Pika
video pipeline are still being verified.

`inspect-hy4` reads the original fixed HY4 tensors, routed EXL3 expert
manifests and off-device Engram tables. An optional `--draft-dir` adds
DFly2-B6 weights to the placement estimate; `--rank-budget-mib` sets the
usable limit of each rank. Inspection does not open CUDA. The experimental
`serve-hy4` command runs the original target with shared Q8 pages.
Engram tables stay on storage. Large batches of separate lookups use
up to four read workers; small or coalesced batches use one reader.
With `--dfly2-b6`, greedy requests can opt in using `"dfly2": true`.
The drafter reads the target's committed recall and keeps its tentative
keys private. AmpWeave shortens proposals as the batch fills to keep the
verification matrix shape stable. The full multi-GPU configurations still
need live verification.
`--transport require-peer` verifies the target's adjacent links before
loading weights. The drafter prefers direct copies and can relay through
another rank when every directed hop passes the same verification.

The API serves chat over JSON or SSE. The rendered completion route accepts
canonical prompt text for comparator runs. `/readyz` returns 200 after a real
model warmup and 503 while loading, stopping, or after worker failure.
Both completion routes accept `n` for multiple choices from one prompt.
Choices use the configured scheduler slots and can reuse the first choice's
prompt cache. The response counts the prompt once and sums all completion
tokens. Cached prompt tokens and timings describe the first choice. Serving
counters count individual choices as scheduled work.
With ByteLevel tokenizers, the decoder emits complete UTF-8 as it arrives,
including characters split across token boundaries.
See [exact text sampling](docs/text-sampling.md) for seed behavior and
the CPU sampler benchmark.
Requests above the context limit return 400. A non-loopback
interface requires an API token. The default is `AMPWEAVE_API_TOKEN`, with
`MESHIFY_API_TOKEN` accepted if the new variable is unset. Use
`--api-token-env` to select another variable.
Generation endpoints share 36 intake slots from upload through
tokenization. A full intake returns 429 before buffering the body.
Uploads that take more than 30 seconds return 408.
`/metrics` exposes `ampweave_` counters, including forward batches and their
elapsed microseconds by decode width and whether prefill was present.
These times include driver and
transfer overhead, and count each batch once.
`ampweave_computed_prompt_tokens_total` increases after each successful
prefill batch. It measures progress during a long prompt; admitting the
request does not add its unprocessed tokens to the count.
`ampweave_tokenization_cache_hits_total` counts exact repeats of long text
whose encoded IDs are still owned by a request or a retained prefix.
`ampweave_tokenization_prefix_tokens_total` counts tokens reused on edits
and extensions. Reuse requires identical text before an added token that
separates two independent tokenizer spans. Other edits use the full encode
and can still reuse matching KV pages.
`ampweave_encoded_images_total` counts images prepared by the vision
backend. A prefix restore skips images whose entire token span is cached.
Per-request timings report `first_prefill_wait_ms` from admission to
its first prefill forward, and `prefill_wait_ms` including waits before
later chunks. Both exclude time spent in the request's prefill forwards.
Inkling prefers the admitted prompt with the fewest remaining tokens.
A prompt that has missed a full round gets priority at the next chunk boundary.
If an older queued prompt cannot fit in the KV pool, Inkling can admit a later
request that fits. A waiting prompt can be passed at most four times.
The `ampweave_prefill_wait_us_total` counter sums these waits across
requests, so simultaneous waits count separately.
`ampweave_kv_pages` reports physical pages reserved by live requests,
held only by idle cache entries, or completely free. Shared pages count
once, and the three values come from the same scheduler turn.
Completed requests release their slot and live KV ownership after the
last GPU step. A slow client can still read the last buffered frames
in order. Accepted requests can wait for a slot without a fixed queue
deadline. A queued disconnect releases its prompt even when all active
streams are paused; a full queue still returns HTTP 429.
The default AWQ projection is the eager reference. The private
`--projection marlin` candidate is faster but has not cleared exact token
parity. `--projection eager-fp32` is a diagnostic eager route that requests
full precision for cuBLAS reductions. `--gpu-greedy` transfers only token IDs
for batches of greedy requests and falls back to full logits when a batch
needs sampling.
On the 14B AWQ eager profile, `--awq-resident-mib 3072` can trade extra
VRAM for decode speed by keeping some reconstructed MLP weights on the
card. The runner checks that the requested headroom fits the same VRAM
cap. The full 14B serving profile on the validated 64 GiB CMP defaults
to 4,096 MiB when no budget is supplied. See [profile selection](PROFILES.md).
`--projection exl3-attention` selects the experimental EXL3 attention GEMV
on SM80. It runs on the four-bit attention projections for one-row batches.
`--projection exl3-single-row` also uses the reconstructed FP16 MLP tiles
directly for a one-row projection. Both modes fall back to eager for
larger batches. The default is eager outside the guarded CMP profile.
`--projection exl3-multi-row` extends the MLP path to decode batches of
two through four requests on SM80. Batches that contain prefill keep the
existing projection path unless resident weights are enabled. The full
EXL3 CMP profile selects multi-row projection and 4,096 MiB residency
with ordinary attention; see [profile selection](PROFILES.md).
With that mode and `--mixed-chunk 256`, `serve --exl3-wide-prefill`
opts into a wider attention tile for a batch with two decode tokens and
one 256-token prefill chunk. Every history must be at or below 8,192
tokens; the 32K serving profile still uses normal attention outside
that shape. The option is off by default. The
`ampweave_exl3_wide_prefill_batches_total` metric records use.
On the 64 GiB CMP, the single-row path and `--idle-chunk 1024` kept their
respective decode and cold prefill gains in a private trace check. Keep
`--mixed-chunk 256` for that trial.
`trace` records actual token IDs from a JSONL file of `id`, `input_ids`, and
`steps`; `--fixed` keeps stepping after EOS for internal decode comparisons.
Use `--idle-chunk` on both the trace and server to test the same prefill shape.
For fixed-width decode, use `trace --fixed --decode-width 2` or `4`.
Each group of that many fixture lines needs the same output step count.
The trace fills every prompt before issuing the first decode batch and
records the actual number of rows at every step. Use HTTP replay for
natural arrivals and stopping.

For fixed batch replays, `ampweave-tools compare-fixed-replays BASELINE CANDIDATE`
checks that batch and score rows align, then reports changed logit fingerprints,
greedy choices, runner-up IDs and the closest or most narrowed score gaps.
Use receipts pinned to the same capture. This compares recorded top scores;
it does not bound changes to the rest of the vocabulary.
Use `ampweave-replay trace-cases --model-dir PATH --out PATH MANIFEST...`
to export verified prompt IDs from replay fixtures.

```sh
target/release/ampweave-replay generate --model-dir .work/models/awq14 \
  --suite mixed --split dev --seed 1842 --rate 0.125 --out .work/fixtures/awq-dev-0125.jsonl
target/release/ampweave-replay verify --model-dir .work/models/awq14 --manifest .work/fixtures/awq-dev-0125.jsonl
```

Before loading a card, use `verify --cold-prefix-limit 256` to catch
full-page prefix overlap in cold EXL3 fixtures. Repeat `--manifest` for
every wave that will share a server load. The check rejects a cold 2K,
8K or 16K prompt if it shares the specified number of leading token IDs
with any supplied prompt or primer. Intentional warm reuse still passes.
Check actual cache usage in the replay receipt as well.

`replay` accepts `--arm-lock` for comparator work, `--rendered` for the shared
completion route, and `--smoke` for protocol-only tests. It never counts SSE
chunks as tokens. The records contain actual usage counts, client arrival and
visible timestamps, failures, output hashes, and a lock. When the engine
reports queue time, the replay records it separately from client TTFT.
It uses an independent
arrival clock, and drains after the offer window. `report RUN_DIR` generates
metrics from the records. `compare` reviews matched A-B-B-A receipts at one
rate. `boundary DESIGN.json` accepts blocks of the form
`{"session":"cmp-01","points":[["A0","B0","B1","A1"],["A2","B2","B3","A3"]]}`
inside a top-level `blocks` array. Each point is ordered A-B-B-A at one rate,
each block shares the rate grid, and run paths are relative to the design file.
The report preserves the curves, passing and failing rates, and paired
effects. Primary evidence still needs feature, fit, secondary and soak receipts.
Both commands require `isolation.json` from a completed `ampweave-tools sweep`
case. The evidence binds the samples to `lock.json` and `requests.jsonl`.
Older locked receipts and standalone replays can still be read with `report`.
Each latency class includes the number of cache samples and hits, plus
total and maximum cached prompt tokens. A mixed run cannot pass if a
completed cold-class request lacks cache telemetry or reused 16 or more
tokens. This allows a few shared chat header tokens while excluding a
full cached AWQ page.
Use `--smoke --native-tool-check` to test an engine's own tool template. It
validates the call and arguments and records the engine's actual prompt
length; a different template cannot enter a locked timing comparison.

The first comparator launch files are `.work/staged/vllm/launch.json`,
`.work/staged/sglang/launch.json`, and `.work/staged/tabby/launch.json`.
Use `target/release/ampweave-tools comparator stage --help` to
make a new immutable launch for each independent load or tuning candidate.
`comparator package-receipt --python VENV/bin/python` records the installed
wheel metadata without running the interpreter. `comparator launch --launch
PATH --released-gpu UUID` verifies the artifact and package receipts, confirms
the GPU is idle, and samples memory and board power. The external comparator
servers run in their own Python environments. Inspect the server state and
provide its observed allocation and SM count to `comparator seal --evidence
PATH` before timing. The evidence JSON holds `gpu_uuid`, `sm_count`,
`context`, `slots`, `kv_tokens`, `kv_dtype`, `page_tokens`, and
`peak_limit_mib`. Keep the final memory and power receipt with the run.

On this host the SGLang Marlin JIT needs `comparator stage --cuda-glibc-shim`,
which applies a build flag only to the staged launch. For scored sweeps,
`ampweave-tools sweep` checks for one stable compute process on the selected
GPU and none on other cards. It samples board power and VRAM before and
after each replay and every five seconds during it. Evidence records the
sample count and sampled VRAM peak after the replay and final checks pass.
`--diagnostic-peers` and native tool checks write unscored smoke receipts.
Use `ampweave-tools verify-reference --endpoint URL --model NAME`
with a local comparator that exposes `/tokenize` to check prompt IDs, and
`ampweave-tools compare-traces BASELINE CANDIDATE` to find the first differing
greedy token in a pair of engine traces. Add `--match-waves` for batched
traces to verify ordered wave membership and report aggregate decode rate.
`ampweave-tools audit-forwards RUN_DIR` reads the two saved metrics
snapshots and separates decode-only forward time from batches that
also process prompts. Its fixed-mix estimate does not measure client p95.
