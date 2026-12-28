# Mistral 5 Nano

AmpWeave serves the hybrid Nano GGUF directly on CUDA. The server reads its
Tekken tokenizer from the file. Use `--tokenizer-dir` only to override it with
a matching external tokenizer. Build the native backend first (see the
[serving guide](serving.md)).

```sh
AMPWEAVE_MISTRAL_BATCH=1 ampweave serve-mistral5 \
  --model-file "$MODEL_FILE" --device "$GPU_UUID" \
  --max-context 524288 --kv-tokens 1339904 --max-running 3 \
  --cache-mode f16 --served-model-name mistral-5-nano \
  --host 127.0.0.1 --port 8080
```

For FP8 use `--cache-mode fp8-kv-fp16-dsa --kv-tokens 2229760 --max-running 5`.
These are examples for the mixed Q8_0/MXFP4/Q2_K Nano artifact, not automatic
memory sizing. The KV budget is shared, in multiples of 256 tokens. The two
examples admit three and five concurrent requests respectively, with room for
two and four full 524288-token histories by token budget. Shorter requests can
share the remaining pages. Actual capacity also depends on weight, recurrent
state, workspace and retained-prefix memory.

`ampweave inspect-mistral5 --file "$MODEL_FILE"` reports the model shape,
tensor inventory and auxiliary tensors. For the memory estimator, use
`ampweave plan-mistral5-memory --file "$MODEL_FILE" --context 524288 --prefill-chunk 512`.
The estimator's FP8 spelling is `fp8_kv_fp16_dsa`.

## Execution

The GPU owns the wide residual streams, GDP convolution histories and recurrent
state, sparse attention keys and values, router and experts. The server runs
position-independent block groups as CUDA graphs. Greedy decoding returns a
device-selected ID; sampling can request the final logits. There is no CPU
inference fallback or dependency on another server.

- FP8 stores finite E4M3 keys and values with FP16 row scales and keeps the DSA
  index in FP16. FP16 and diagnostic FP32 caches use their native formats.
- Chunked prefill batches projections, organizes expert assignments into
  independent tiles, and enforces a separate causal attention boundary for
  each row. Short tails and unsupported chunk shapes use the single-row GPU path.
- A saved prefix retains the original append-only attention history and a copy
  of the recurrent state. Each restored request gets a private writable history.
- Set `AMPWEAVE_Q8_FAST=0` to compare the original packed Q8 projection, or
  `AMPWEAVE_MISTRAL_MOE_GRAPHS=0` to compare eager CUDA execution.

## Chat and experimental features

`/v1/chat/completions` supports streaming, tool calls, tool-result continuation
and separate reasoning and visible text. Use the tool call ID returned by the
server in the following tool message. `reasoning_effort` accepts `low`, `high`
or `max`; `none` omits the effort prefix. If the model opens a reasoning span
itself, the stream parser still keeps it separate from the answer. A length
finish can occur before the first visible token.

`--mtp` opts into one draft proposal on eligible greedy decode rows. The
draft head uses its own attention history. Only a proposal that matches the
target pick is committed, followed by a target bonus token. Check the
`ampweave_draft_proposed_tokens_total` and
`ampweave_draft_accepted_tokens_total` counters. This option is experimental;
it does not change the sampling contract or imply a measured speedup.

The experimental [NemoSand](https://github.com/RNA4219/NemoSand) M4-Sparse
adapter is external to the engine. Supply all five inputs to `serve-mistral5`:

```sh
--nemosand-meta "$ADAPTER/ds41_engram_meta.json" \
--nemosand-token-map "$ADAPTER/ds41_token_map.bin" \
--nemosand-engram "$ENGRAM_FILE" \
--nemosand-adapter-dir "$ADAPTER" \
--nemosand-donor-tokenizer-dir "$DONOR_TOKENIZER"
```

Use the matching DeepSeek V4.1 Flash 1214 donor tokenizer and Q8_0 Engram
table. The auxiliary lookup reads the selected rows only. Each request
maintains its own eight-token suffix and clears it on control symbols.
The folded adapter projects on the GPU and updates the third residual stream
before block 1. `--nemosand-mode shuffled-hash` is the control for the default
`true-hash`; use `--nemosand-seed` for reproducibility. Run
`inspect-nemo-sand --meta PATH --token-map PATH --engram PATH --slot 0`
to inspect row IDs without running inference. The adapter does not enable
vision. Its performance and quality must be evaluated separately.

## Qualification snapshot

The native Nano qualification at a matched 200 W limit measured the following
results against the DwarfStar reference. These are evidence for the pinned
artifact and host recipe, not a universal hardware claim.

| Metric | AmpWeave FP16 | DwarfStar FP16 | AmpWeave FP8 | DwarfStar FP8 |
| --- | ---: | ---: | ---: | ---: |
| Streaming tok/s | **57.08** | 47.71 | **57.57** | 45.40 |
| TTFT | **110 ms** | 148 ms | **109 ms** | 149 ms |
| 16K prefill | **1,116** | 896 | **1,035** | 719 |
| 65K prefill | **1,116** | 838 | **1,024** | 674 |
| 490K prefill | **1,006** | 755 | **923** | 587 |
| Concurrent requests | **3/3** | — | **5/5** | 5/5 |

Both cache modes passed 494,509-token retrieval, tools, prefix reuse and
cancellation recovery. FP16 matched the saved greedy reference exactly. FP8
produced different reasoning text while preserving the correct final answer;
repetitive synthetic prompts remain a known limitation. NemoSand quality
improvement is not established by this snapshot.
