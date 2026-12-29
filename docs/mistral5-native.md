# Mistral 5 Nano

AmpWeave serves the hybrid Nano GGUF directly on CUDA. The server reads its
Tekken tokenizer from the file. Use `--tokenizer-dir` only to override it with
a matching external tokenizer. Build the native backend first (see the
[serving guide](serving.md)).

Use the [Balanced GGUF](https://huggingface.co/antirez/mistral-5-nano-gguf/tree/f945e289c70ea361978573377000f3b740b55923)
named `NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-Q2_K.gguf`. Set
`MODEL_FILE` to that file and `GPU_UUID` to the selected device.

```sh
AMPWEAVE_Q8_FAST=1 AMPWEAVE_MISTRAL_BATCH=1 ampweave serve-mistral5 \
  --model-file "$MODEL_FILE" --device "$GPU_UUID" \
  --mtp --max-context 524288 --request-context 500000 --kv-tokens 1339904 --max-running 3 \
  --cache-mode f16 --served-model-name mistral-5-nano \
  --host 127.0.0.1 --port 8080
```

For FP8 use `--cache-mode fp8-kv-fp16-dsa --kv-tokens 2229760 --max-running 5`.
These are examples for the mixed Q8_0/MXFP4/Q2_K Nano artifact, not automatic
memory sizing. The KV budget is shared, in multiples of 256 tokens. The two
examples admit three and five concurrent requests respectively, with room for
two and four full 500,000-token requests by token budget. The 524,288-token
internal allocation is separate from the public prompt-plus-generation cap. Shorter requests can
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
or `max`; `none` closes the reasoning span in the generation prompt. If the model opens a reasoning span
itself, the stream parser still keeps it separate from the answer. A length
finish can occur before the first visible token.

`--mtp` opts into one draft proposal on eligible greedy and sampled decode rows. The
draft head uses its own attention history. Only a proposal that matches the
target pick is committed, followed by a target bonus token. Check the
`ampweave_draft_proposed_tokens_total` and
`ampweave_draft_accepted_tokens_total` counters. Pass `"speculative_decoding": false`
for a control with the same sampler and seed. A high acceptance ratio
on a short copy task does not establish a speedup on unrelated prompts.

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

## Shared pool and overload

The Balanced GGUF used here has SHA-256
`e935991be58f1984d767266063a83bf953249ddfc07d1a5d473ca23afb7dd42a`.
Neither configuration needs an external drafter or an Engram table. If
using NemoSand, keep the optional table on NVMe.

The checks below used the public 500,000-token cap and enabled MTP. Each
mode ran for one hour including the capacity test. Long prompts contained
497,513 to 497,515 tokens. The remaining slot took a much smaller request;
a further arrival queued and completed once capacity became available.

| Cache | Shared KV tokens | Active slots | Simultaneous long prompts | Mixed checks | Peak GPU memory (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 1,339,904 | 3 | 2 | 5,196 | 57,402 |
| FP8 K/V, FP16 DSA | 2,229,760 | 5 | 4 | 2,466 | 58,048 |

No mixed check failed. The two modes spent different amounts of the hour
processing long prompts, so the check counts are not a throughput comparison.
Neither configuration guarantees that every slot can hold 500,000 tokens.

## Historical performance

The native Nano qualification at a matched 200 W limit measured the following
results against the DwarfStar reference. These are evidence for the pinned
artifact and host recipe, not a universal hardware claim.

| Metric | AmpWeave FP16 | DwarfStar FP16 | AmpWeave FP8 | DwarfStar FP8 |
| --- | ---: | ---: | ---: | ---: |
| Streaming decode tok/s | **57.08** | 47.71 | **57.57** | 45.40 |
| TTFT | **110 ms** | 148 ms | **109 ms** | 149 ms |
| 16K prefill tok/s | **1,116** | 896 | **1,035** | 719 |
| 65K prefill tok/s | **1,116** | 838 | **1,024** | 674 |
| 490K prefill tok/s | **1,006** | 755 | **923** | 587 |
| Concurrent requests | **3/3** | — | **5/5** | 5/5 |

Both cache modes passed 494,509-token retrieval, tools, prefix reuse and
cancellation recovery. FP16 matched the saved greedy reference exactly. FP8
produced different reasoning text while preserving the correct final answer;
repetitive synthetic prompts remain a known limitation. NemoSand quality
improvement is not established by this snapshot.
