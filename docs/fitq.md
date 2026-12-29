# DeepSeek V4.1 Flash 1214: FITQ 2.0

The native text runner reads the Morrowmake 2.60 bpw checkpoint directly.
It uses the existing 1214 chat renderer, MLA cache, scheduler and DSpark
verifier. It does not run model-repository code or convert the checkpoint
to EXL3. The image encoder is outside this serving path.

## Check before loading

Use a complete snapshot of
`Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw` at
`7909f6e2e8aa5b920d9f03551bc8bcfdba15b4d1`.
Keep the original config, tokenizer, template, index, manifest, source
files and all 54 shards together. Use a data volume for model and scratch.
The tested configuration used the following inputs. Set the three
directories to separate, empty locations with sufficient space. The
EXL3 donor is a complete snapshot (183.7 GB); the loader opens the
archive index even though it only uses the MTP layers. The optional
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
Put the native binaries on `PATH` and check placement before serving:

```sh
ampweave inspect-deepseek --model-dir "$model_dir" --verify-fitq --dspark \
  --dspark-model-dir "$draft_dir" \
  --max-context 524288 --kv-tokens 524288 --state-slots 4 --batch-rows 256 \
  --workspace-mib 1536 --rank-budget-mib 65536 --rank-budget-mib 65536 \
  --rank-budget-mib 65536
```

The full check compares all FITQ shard and logical tensor SHA-256 digests. It
uses a bounded buffer, including for the two 69 GiB table files. Keep the
snapshot immutable after verification. Use `--manifest-only` instead of
`--verify-fitq` for an estimate during transfer. That mode does not verify
payloads. Each rank budget represents the entire available device in MiB;
the planner subtracts the workspace allowance and charges cache mirrors,
not just layers. Four state slots here mean one active request plus the
existing exact-prefix retention rings, not four concurrent requests.

## Serving

Use three ordered, peer-connected 64 GiB SM80 devices. Set `model_dir` to
the verified FITQ directory, `draft_dir` to a matching EXL3 2.5 bpw donor,
and `engram_dir` to the original 1214 FP8 tables on NVMe. The three UUIDs
must be visible to the process in pipeline order. The host default is loopback.

```sh
export CUDA_VISIBLE_DEVICES="GPU-first,GPU-second,GPU-third"
ampweave serve-deepseek --model-dir "$model_dir" --engram-dir "$engram_dir" \
  --served-model-name deepseek-v4.1-flash-1214-fitq2-2p60 --prompt-1214 \
  --max-context 524288 --kv-tokens 524288 --max-running 1 \
  --auto-kv-slot-budget 500000 --workspace-mib 1536 \
  --idle-chunk 128 --mixed-chunk 128 --transport require-peer \
  --dspark --sampled-dspark --dspark-model-dir "$draft_dir" \
  --host 127.0.0.1 --port 8000
```

After readiness, run the local smoke check on an idle endpoint:

```sh
python3 -B tools/ampweave/check_chat.py --port 8000 \
  --model deepseek-v4.1-flash-1214-fitq2-2p60 --drafts
```

Set `engram_dir` to a verified original 1214 FP8 table directory for
higher-fidelity lookups, or to `model_dir` to read the bundled fq6 tables.
Only the lookup tables change; projections and the tokenizer come from the
FITQ checkpoint. The external directory must contain a matching index and
both original weight/scale shards. No additional staging is performed.

The service measures available memory after the selected weights and work
buffers have been loaded. The KV argument is a floor; use the reported
pool for actual capacity. Each FITQ matrix stays on one device. Pipeline
ranks own contiguous layers, so the TP=1 restriction is respected.

### Multi-row verification

Each SM80 warp owns 16 output columns. Earlier dense launches advanced the
block by two warps even though it contained four, overlapping adjacent output
tiles and leaving part of the projection unwritten. This could produce
non-finite router scores on the first multi-row verification step. The column
stride is now derived from the launch width, including the one-warp routed
case. The regression panel exercised all 15 codebooks, partial tiles, grouped
BF16 projections and mixed experts against golden vectors.

With the matching donor loaded, the target verifies up to five proposals.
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

## Measured checks

With the three-card recipe above, a 33,632-token uncached retrieval ran at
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
