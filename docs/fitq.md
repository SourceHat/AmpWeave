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

```sh
ampweave inspect-deepseek --model-dir "$model_dir" --verify-fitq --dspark \
  --dspark-model-dir "$draft_dir" \
  --max-context 524288 --kv-tokens 524288 --state-slots 4 --batch-rows 256 \
  --workspace-mib 1536 --rank-budget-mib 65536 --rank-budget-mib 65536 \
  --rank-budget-mib 65536
```

Here and below, set `draft_dir` to the matching EXL3 2.5 bpw 1214 donor.
The full check compares all FITQ shard and logical tensor SHA-256 digests. It
uses a bounded buffer, including for the two 69 GiB table files. Keep the
snapshot immutable after verification. Use `--manifest-only` instead of
`--verify-fitq` for an estimate during transfer. That mode does not verify
payloads. Each rank budget represents the entire available device in MiB;
the planner subtracts the workspace allowance and charges cache mirrors,
not just layers. Four state slots here mean one active request plus the
existing exact-prefix retention rings, not four concurrent requests.

## Serving

Use ordered GPU UUIDs from the job allocator. For the qualified three-card
layout, use the original 1214 FP8 tables as `engram_dir` and keep prefill on
the one-row FITQ path:

```sh
ampweave serve-deepseek --model-dir "$model_dir" --engram-dir "$engram_dir" \
  --served-model-name deepseek-v4.1-flash-1214-fitq2-2p60 --prompt-1214 \
  --max-context 524288 --kv-tokens 524288 --max-running 1 \
  --auto-kv-slot-budget 500000 --workspace-mib 1536 \
  --idle-chunk 1 --mixed-chunk 128 --transport require-peer
```

This is target-only FITQ. It is the production-safe command for the pinned
checkpoint. DSpark verification is experimental and must not be added to this
command until its multi-token verification path is repaired.

Set `engram_dir` to a verified original 1214 FP8 table directory for
higher-fidelity lookups, or to `model_dir` to read the bundled fq6 tables.
Only the lookup tables change; projections and the tokenizer come from the
FITQ checkpoint. The external directory must contain a matching index and
both original weight/scale shards. No additional staging is performed.

The service measures available memory after the selected weights and work
buffers have been loaded. The KV argument is a floor; use the reported
pool for actual capacity. Each FITQ matrix stays on one device. Pipeline
ranks own contiguous layers, so the TP=1 restriction is respected.

### Current safe serving mode

The qualified Meshify fallback for the 2.60 bpw checkpoint is target-only FITQ
with one-row prefill chunks. Use `--idle-chunk 1 --mixed-chunk 128` and omit
the DSpark flags. This keeps every FITQ projection on the verified single-row
path and serves the pinned model with FP8 KV. The scheduler accepts the
one-row idle chunk specifically for this recovery mode. The multi-token DSpark
verification arm is not enabled in the production profile: its first
multi-token router batch currently produces non-finite logits before the FITQ
expert launch, so enabling it would turn a valid target-only service into a
request-time CUDA failure.

For a target-only comparison omit all four draft switches or set
`speculative_decoding: false` per request. Omitting just `--dspark-model-dir`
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
