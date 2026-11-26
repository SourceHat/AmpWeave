# Meshify Engine

Private development checkout. The eager Qwen3 runner, scheduler, HTTP server,
and replay harness build locally. Start with the [session handoff](HANDOFF.md)
for receipt locations and the restart point. See [status](STATUS.md) for
verified behavior, [CMP results](CMP_SCREEN.md) for measured figures, and the
[approved plan](APPROVED_PLAN.md) for the remaining release gates.

```sh
cargo test --workspace --locked
cargo run --release --locked -p meshify-tools -- prepare-native
cargo build --release --workspace --features meshify-engine/native --locked
export LD_LIBRARY_PATH="/usr/local/cuda-13.1/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
target/release/meshify-engine doctor
```

The server needs Linux x86-64, a compatible NVIDIA driver and CUDA 13.1 cuBLAS.
Rust handles serving, model loading, scheduling, and setup. CMake and nvcc
compile the CUDA kernels from pinned sources staged with Git. The native
build and serving binary have no Python or PyTorch dependency.
If an older staging directory lacks the EXL3 projection headers, stage to a fresh
path with `prepare-native --out PATH` and point `MESHIFY_NATIVE_DEPS` at it
for the build.

The working model data is under `.work/models`, with checksum seals under
`.work/seals`. To verify a public checkpoint against its pinned Hub revision
and seal it, run:

```sh
target/release/meshify-tools seal-snapshot awq14 --download \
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
target/release/meshify-engine serve --device "$released_gpu" \
  --model-dir .work/models/awq4 --snapshot-lock .work/seals/awq4.json \
  --max-context 8192 --max-running 2 --kv-tokens 16384
```

The API serves chat over JSON or SSE. The rendered completion route accepts
canonical prompt text for comparator runs. `/readyz` turns green after a real
model warmup; requests above the context limit return 400. A non-loopback
interface requires an API token from the named environment variable.
`/metrics` counts forward batches and their elapsed microseconds by decode
width and whether prefill was present. These times include driver and
transfer overhead, and count each batch once.
Per-request timings report `first_prefill_wait_ms` from admission to
its first prefill forward, and `prefill_wait_ms` including waits before
later chunks. Both exclude time spent in the request's prefill forwards.
The `meshify_prefill_wait_us_total` counter sums these waits across
requests, so simultaneous waits count separately.
`meshify_kv_pages` reports physical pages reserved by live requests,
held only by idle cache entries, or completely free. Shared pages count
once, and the three values come from the same scheduler turn.
The default AWQ projection is the eager reference. The private
`--projection marlin` candidate is faster but has not cleared exact token
parity. `--projection eager-fp32` is a diagnostic eager route that requests
full precision for cuBLAS reductions. `--gpu-greedy` transfers only token IDs
for batches of greedy requests and falls back to full logits when a batch
needs sampling.
On the 14B AWQ eager profile, `--awq-resident-mib 3072` can trade extra
VRAM for decode speed by keeping some reconstructed MLP weights on the
card. The runner checks that the requested headroom fits the same VRAM
cap. The option defaults to zero.
`--projection exl3-attention` selects the experimental EXL3 attention GEMV
on SM80. It runs on the four-bit attention projections for one-row batches.
`--projection exl3-single-row` also uses the reconstructed FP16 MLP tiles
directly for a one-row projection. Both modes fall back to eager for
larger batches. The default is eager.
`--projection exl3-multi-row` extends the MLP path to decode batches of
two through four requests on SM80. Batches that contain prefill keep the
existing projection path.
The private `--exl3-resident-mib 3072` and `4096` settings keep some
reconstructed FP16 MLP weights on the device and release their packed
copies. The budget counts the net extra memory, and the startup check
includes it alongside the existing KV pool and workspace. These settings
require the 14B EXL3 multi-row profile with four slots and ordinary
attention on a 74-SM SM80 device. The default is zero. The metric
`meshify_exl3_resident_prefill_batches_total` counts batches that used a
resident matrix in prefill.
With that mode and `--mixed-chunk 256`, `serve --exl3-wide-prefill`
opts into a wider attention tile for a batch with two decode tokens and
one 256-token prefill chunk. Every history must be at or below 8,192
tokens; the 32K serving profile still uses normal attention outside
that shape. The option is off by default. The
`meshify_exl3_wide_prefill_batches_total` metric records use.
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

For fixed batch replays, `meshify-tools compare-fixed-replays BASELINE CANDIDATE`
checks that batch and score rows align, then reports changed logit fingerprints,
greedy choices, runner-up IDs and the closest or most narrowed score gaps.
Use receipts pinned to the same capture. This compares recorded top scores;
it does not bound changes to the rest of the vocabulary.
Use `meshify-replay trace-cases --model-dir PATH --out PATH MANIFEST...`
to export verified prompt IDs from replay fixtures.

```sh
target/release/meshify-replay generate --model-dir .work/models/awq14 \
  --suite mixed --split dev --seed 1842 --rate 0.125 --out .work/fixtures/awq-dev-0125.jsonl
target/release/meshify-replay verify --model-dir .work/models/awq14 --manifest .work/fixtures/awq-dev-0125.jsonl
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
Both commands require `isolation.json` from a completed `meshify-tools sweep`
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
Use `target/release/meshify-tools comparator stage --help` to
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
`meshify-tools sweep` checks for one stable compute process on the selected
GPU and none on other cards. It samples board power and VRAM before and
after each replay and every five seconds during it. Evidence records the
sample count and sampled VRAM peak after the replay and final checks pass.
`--diagnostic-peers` and native tool checks write unscored smoke receipts.
Use `meshify-tools verify-reference --endpoint URL --model NAME`
with a local comparator that exposes `/tokenize` to check prompt IDs, and
`meshify-tools compare-traces BASELINE CANDIDATE` to find the first differing
greedy token in a pair of engine traces.
`meshify-tools audit-forwards RUN_DIR` reads the two saved metrics
snapshots and separates decode-only forward time from batches that
also process prompts. Its fixed-mix estimate does not measure client p95.
