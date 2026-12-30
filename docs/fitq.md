# DeepSeek V4.1 Flash 1214: FITQ 2.0

The native runner reads the Morrowmake 2.60 bpw checkpoint directly.
It uses the existing 1214 chat renderer, MLA cache, scheduler and DSpark
verifier. It does not run model-repository code or convert the checkpoint
to EXL3. The example below uses the matching EXL3 snapshot twice: once
for the DSpark weights and once for the dense BF16 image tower and
aligner. The packed FITQ vision tensors alone do not provide this CPU path.

## Check before loading

Use a complete snapshot of
`Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw` at
`7909f6e2e8aa5b920d9f03551bc8bcfdba15b4d1`.
Keep the original config, tokenizer, template, index, manifest, source
files and all 54 shards together. Use a data volume for model and scratch.
The tested configuration used the following inputs. Set the three
directories to separate, empty locations with sufficient space. The
EXL3 donor is a complete snapshot (183.7 GB); the loader opens the
archive index for MTP and, when enabled, vision. The optional
original FP8 tables add 203.1 GB on NVMe.

```sh
model_dir="/path/to/fitq"
draft_dir="/path/to/exl3-donor"
engram_dir="/path/on/nvme/to/1214-engram"
hf download Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw \
  --revision 7909f6e2e8aa5b920d9f03551bc8bcfdba15b4d1 --local-dir "$model_dir"
hf download SourceHat-Labs/DeepSeek-V4.1-Flash-1214-EXL3-2.5bpw \
  --revision 2b040a4d53f944717d4c8272deabae9daa2da3f7 --local-dir "$draft_dir"
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  model.safetensors.index.json model-00047-of-00048.safetensors \
  model-00048-of-00048.safetensors \
  --revision 8108c1f477ea07125394e8be834696f6f9b13cfe --local-dir "$engram_dir"
```

If using the bundled fq6 tables instead, skip the third download and
set `engram_dir="$model_dir"`. The measurements below used FP8 tables.
Put the native binaries on `PATH` and check the eight-slot ceiling before
serving:

```sh
ampweave inspect-deepseek --model-dir "$model_dir" --verify-fitq --dspark \
  --dspark-model-dir "$draft_dir" \
  --max-context 524288 --kv-tokens 1572864 --state-slots 11 --batch-rows 135 \
  --workspace-mib 512 --rank-budget-mib 65536 --rank-budget-mib 65536 \
  --rank-budget-mib 65536
```

The full check compares all FITQ shard and logical tensor SHA-256 digests. It
uses a bounded buffer, including for the two 69 GiB table files. Keep the
snapshot immutable after verification. Use `--manifest-only` instead of
`--verify-fitq` for an estimate during transfer. That mode does not verify
payloads. Each rank budget represents the entire available device in MiB;
the planner subtracts the workspace allowance and charges cache mirrors,
not just layers. Eleven state slots allow eight active requests plus three
prefix retention rings. The batch dimension allows 128 mixed prefill
rows and seven other active requests. This estimate checks the floor;
it does not measure the final shared pool or host RAM for vision.

## Serving

Use three ordered, peer-connected 64 GiB SM80 devices. Set `model_dir` to
the verified FITQ directory, `draft_dir` to a matching EXL3 2.5 bpw donor,
and `engram_dir` to the original 1214 FP8 tables on NVMe. The three UUIDs
must be visible to the process in pipeline order. The host default is loopback.

```sh
export CUDA_VISIBLE_DEVICES="GPU-first,GPU-second,GPU-third"
export AMPWEAVE_KV_SLOT_THRESHOLDS=524288,1048576,1572864,2097153,2621441,3145729,3670017
ampweave serve-deepseek --model-dir "$model_dir" --engram-dir "$engram_dir" \
  --served-model-name deepseek-v4.1-flash-1214 --prompt-1214 \
  --max-context 524288 --kv-tokens 1572864 --max-running 8 \
  --auto-kv-slot-budget 1572864 --workspace-mib 512 \
  --idle-chunk 128 --mixed-chunk 128 --transport require-peer \
  --dspark --sampled-dspark --dspark-model-dir "$draft_dir" \
  --vision --vision-model-dir "$draft_dir" \
  --host 127.0.0.1 --port 8000
```

After readiness, run the local smoke check on an idle endpoint:

```sh
python3 -B tools/ampweave/check_chat.py --port 8000 \
  --model deepseek-v4.1-flash-1214 --drafts
```

Set `engram_dir` to a verified original 1214 FP8 table directory for
higher-fidelity lookups, or to `model_dir` to read the bundled fq6 tables.
The bundled path requires `packedrow` with `fq6` for both tables.
A different FITQ snapshot can pass `--manifest-only` even if it uses
`int8row` tables that this path cannot serve. The manifest check alone
does not qualify a new quantization.
Only the lookup tables change; projections and the tokenizer come from the
FITQ checkpoint. The external directory must contain a matching index and
both original weight/scale shards. No additional staging is performed.

Each pipeline rank owns contiguous layers and keeps each FITQ matrix on
one device. After loading the weights, draft and work buffers, the server
measures free memory on each rank. The tightest rank sets the shared KV
capacity. On the tested SM80 devices, the CUDA pool grew in 32 MiB blocks;
the planner charges whole blocks and rechecks the workspace after allocation.

`--kv-tokens` sets the shared minimum, while `--max-context` limits each
request. Read the [live pool and slot count](serving.md#memory-and-concurrency)
after readiness. If the minimum does not fit, check free memory on each
device and reduce the shared floor and slot budget together. Keep enough
space for your longest request, including generated tokens. For text only,
remove `--vision` and `--vision-model-dir` with its value; keep the DSpark flags.

For example, the [three-card serving run](qualification.md#fitq-with-automatic-kv-sizing)
measured 1,957,120 shared positions. The thresholds admitted four requests
under the eight-request ceiling. Three full 524,288-token reservations left
384,256 positions. A fourth full reservation queued, while a shorter fourth
request fit. This is a reservation test; the [concurrent retrievals](qualification.md#concurrent-long-prompts)
report how many input tokens the model actually processed.

With that automatic pool and CPU vision enabled, five timed text runs
after warmup gave 352.85 prefill tokens/s at 4K and 343.96 at 16K.
Single-request decode was 70.75 tokens/s. Four concurrent clients
delivered 113.81 tokens/s in aggregate. See the
[measurement details](qualification.md#fitq-with-automatic-kv-sizing)
for latency and variability. The separate one-slot comparison against
0.1.1 uses different memory settings.

### Multi-row verification

Each SM80 warp owns 16 output columns. Earlier dense launches advanced the
block by two warps even though it contained four, overlapping adjacent output
tiles and leaving part of the projection unwritten. This could produce
non-finite router scores on the first multi-row verification step. The column
stride is now derived from the launch width, including the one-warp routed
case. The regression panel exercised all 15 codebooks, partial tiles, grouped
BF16 projections and mixed experts against golden vectors.

With the matching donor loaded, the target verifies up to five proposals.
Under sustained prefill, check the [draft counters](serving.md#speculative-decoding)
over an interval with active decode traffic. A depth of five confirms that
weights were loaded; only counter deltas show that the drafter ran.
To measure decode while another prompt is loading, start an idle local
server with at least two slots and the settings above:

```sh
python3 -B tools/ampweave/benchmark_overlap.py --port 8000 \
  --model deepseek-v4.1-flash-1214 --repeats 5
```

Each trial counts from 1 to 20 while the other request runs prefill.
The client cancels the long request at the end of the short stream.
That cancellation adds one to the failed-request counter. A measurement
is invalid if the long prompt finishes early or another client joins.

Both greedy and seeded sampled checks require accepted proposals and a match
against the same request with `"speculative_decoding": false`. To compare a
server without the draft weights, omit `--dspark`, `--sampled-dspark` and
`--dspark-model-dir`. Leaving DSpark on but omitting the donor directory
uses the embedded BF16/F32 MTP (26.50 GiB rather than 6.75 GiB).
Both inspection and serving accept this selector. The donor must match the
text configuration, special token IDs and tokenizer hash. Only the MTP
layers are loaded from it; target verification uses the FITQ trunk.
The grouped output projection shares a single packed bank across all
eight groups. Gate/up and down stream from disk in physical order using
the existing pair of bounded staging buffers. The SM80 path groups up
to eight token/expert pairs, decodes packed weights to 8-bit fragments
and uses integer tensor cores. It scatters projections back into their
original routing order before the FP32 weighted sum. Dense prefill
reuses the same decoded weights across up to 32 rows. On short calls,
several warps process independent 128-element integer dots in parallel.
The kernel stores those dots in shared memory and applies each block
scale in the original order, avoiding a reordered FP32 sum.

When the bundled lookup tables are selected they are read by row via
positional I/O. Their FP16
scales occupy 1.43 GiB of host memory. The scale cache has a 2 GiB
aggregate cap; larger arrays fall back to positional reads. No full-table
host allocation or separate Engram download is needed.

### When a tool call keeps failing

A model can request the same tool again after the client rejects it. In a
bounded test, some requests still retried with speculative decoding off.
Matching the target's tokens does not guarantee the model will recover
from a tool error.

For custom tools in Responses, compare the returned `namespace`, `name`,
and `call_id` with the tool definition and the client's dispatch log.
Send the error as a `custom_tool_call_output` with that `call_id`. If the
tool is unavailable, remove it from the next request and ask for an answer
using existing evidence. Bound retries in the client. `max_output_tokens`
limits a single response, not the number of requests an agent can make.

## Historical measurements

These measurements used one active text request on three cards, a
524,288-token floor, `--auto-kv-slot-budget 500000` and
`--workspace-mib 1536`. See the [qualification record](qualification.md)
for the current release. A 33,632-token uncached retrieval ran at
311.8 prefill tok/s. A separate long run retrieved the exact key from
495,950 uncached tokens at 274.4 prefill tok/s. Both rates use prompt
tokens divided by the server's prefill time.

Single-request decode on a short greedy counting task ran at 59.1 tok/s
(58 token intervals after the first token). DSpark accepted 49 of 50
proposals on that task and 48 of 50 with seeded sampling. Both answers
matched the draft-disabled controls. These are individual checks, not a
throughput guarantee or the three-request [EXL3 result](deepseek-v41-performance.md).

## Conformance checks

```sh
cargo test --offline --locked -p ampweave-core --test fitq
AMPWEAVE_FITQ_MODEL="$model_dir" AMPWEAVE_ENGRAM_DIR="$engram_dir" \
  AMPWEAVE_DSPARK_DIR="$draft_dir" cargo test --offline --locked \
  -p ampweave-core --test fitq_deepseek -- --ignored --nocapture
python3 -B tools/compare_fitq.py "$fitq_ref/vectors_v2/e2e_256x512"
```

The last command needs NumPy, a C++ compiler, and Morrowmake's
[reference vectors](https://github.com/Morrowmake/fitq/tree/d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8/vectors_v2).
It executes the tile decoder on the CPU and compares the resulting
integer block dots and reference outputs with the upstream golden data.
It is not a GPU test. To exercise the production CUDA kernels on an
exclusively assigned SM80 device, compile `tools/fitq_probe.cu` as a shared
library with the same CUDA flags as the native build and pass
`--cuda-lib /path/to/fitq-probe.so`. The GPU probe also covers partial
batches, sliced output offsets, fused grouped output and mixed-code experts.
