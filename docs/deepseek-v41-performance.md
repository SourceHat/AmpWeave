# DeepSeek V4.1 Flash Performance Recipe

This note records the winning AmpWeave configuration for the local DeepSeek
V4.1 Flash 1214 EXL3 2.5 bpw checkpoint. The goal was three concurrent
500K-class requests, at least 100 aggregate decode tok/s, and at least 800
tok/s prefill on short uncached prompts.

## Winning configuration

- GPUs: three peer-connected 64 GiB cards, ranks 2/3/4 in the qualification
- KV: FP8, `1,572,864` physical tokens (three page-aligned 500K budgets)
- Context: `524,288` tokens per request
- Slots: `3`
- Projection residency: disabled, leaving memory for the pipeline workspace
- Prefill: peer pipeline, `256` idle and mixed chunks
- Drafting: DSpark5 with sampled verification
- Transport: `require-peer`

The 1,572,864-token pool is `3 * 524,288`, so three requests can each grow to
the internal 524K ceiling without overcommitting the pool. The user-facing
500K budget remains inside that ceiling.

## Launch

AmpWeave requires ordered GPU UUIDs. Build the current release first, then
replace the `GPU-*` values with the three admitted peer UUIDs:

```sh
UUIDS="GPU-first,GPU-second,GPU-third"
MODEL_DIR="/srv/meshify-work/projects/deepseek-v41-flash-1214-20261214/DeepSeek-V4.1-Flash-1214-EXL3-2.5bpw"
ENGRAM_DIR="/var/cache/meshify/engram/deepseek-v41-1214-r1"

CUDA_VISIBLE_DEVICES="$UUIDS" \
LD_LIBRARY_PATH=/usr/local/cuda-13.1/lib64 \
CUDA_MODULE_LOADING=LAZY TOKENIZERS_PARALLELISM=false \
target/release/ampweave serve-deepseek \
  --host 127.0.0.1 --port 8172 --allow-unauthenticated \
  --model-dir "$MODEL_DIR" --engram-dir "$ENGRAM_DIR" \
  --served-model-name deepseek-v4.1-flash-1214-exl3-2p5 \
  --prompt-1214 --max-context 524288 \
  --kv-tokens 1572864 --max-running 3 \
  --idle-chunk 256 --mixed-chunk 256 --workspace-mib 256 \
  --transport require-peer --dspark --sampled-dspark \
  --auto-kv-slot-budget 1572864 --pipeline-prefill
```

The winning arm deliberately omits `--resident-projections`. Retaining the
projection bases consumes about 6 GiB and makes the three-slot pipelined
window fail placement or OOM at larger chunks.

## What changed

The serving geometry in `crates/engine/src/serve_deepseek.rs` now allows an
automatic budget equal to the physical aggregate pool when multiple slots
share that pool. Automatic sizing is capped at the requested pool floor even
when resident projections are disabled, so freed memory is available to
prefill workspaces.

The peer pipeline in `crates/cuda/src/native/deepseek/pipeline.rs` no longer
requires one active slot. It accepts the extra decode-lane rows in the rolling
window, while the engine keeps the pipeline workspace at one page. The
pipeline still requires peer links and 256-row scheduler chunks.

## Measured result

The release hash was
`b533bf4c03d5f2291e6abfbb6531576429299b043d5bc523dba4cc1958e8d272`.

| Check | Result |
| --- | ---: |
| Uncached prefill, 3 x 12,019 tokens | 1,108 tok/s median |
| Concurrent decode, 3 x 192 tokens | 106.5 aggregate tok/s |
| Long-context request | 498,013 prompt tokens, HTTP 200 |
| Long-context response | `OK` in 715.6 s |

The full-context prefill rate is lower because attention work grows with the
history length. The long request is the capacity and correctness gate; the
short uncached screen is the prefill throughput target.

## Experiments that failed

- Four slots with a 2,097,152-token resident pool decoded at 135.8 aggregate
  tok/s and passed a 498K request, but the four-slot arm used the older
  non-pipelined prefill path.
- Resident projection plus 1,024-row or 896-row chunks hit CUDA OOM or failed
  trunk placement.
- Three slots with 1.5M KV, no resident projections and 1,024/512 chunks were
  stable at 737 prefill tok/s but only 95.5 aggregate decode tok/s.
- Three slots with resident projections and 512/512 chunks reached 99.8
  aggregate decode tok/s and 736 prefill tok/s, just below both targets.

These negative results are retained in `ledger.jsonl`; do not return to the
failed resident/high-chunk arms without a memory or kernel change.

## Verification

```sh
curl -fsS http://127.0.0.1:8172/readyz
curl -fsS http://127.0.0.1:8172/metrics
cargo build --locked --release -p ampweave --features native
cargo test --locked -p ampweave --lib
```

The final CPU suite passed 55 tests, with 10 ignored benchmark tests. The
full receipt is `.work/runs/20261228-pipeline-3slot/receipt.json`. After the
qualification run, the three reserved Qwen replicas were restored on ports
8184, 8185 and 8198 and each returned HTTP 200 from `/readyz`.

