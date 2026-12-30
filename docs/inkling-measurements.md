# Historical Inkling measurements

These experiments predate 0.2.0 and used target-only decoding. For
the release measurements with prompt lookup and CPU vision enabled,
see the [qualification report](qualification.md#long-context-prefill)
and [serving recipes](model-recipes.md#inkling-2-mini).

These runs compare the 28.60 GB AmpWeave v1 Inkling Derisked checkpoint
with the verified 8.29 bpw EXL3 control from the same source revision.
Each comparison used the same 64 GiB CMP 170HX (compute capability 8.0),
two request slots, Q8 KV, target-only greedy decoding, and 256-row prefill
chunks in both engines. The checkpoint and serving interface do not require
that device model or SM count.

| Workload and measurement | AmpWeave | EXL3 | Change |
| --- | ---: | ---: | ---: |
| 2K single request, visible decode | 38.66 tokens/s | 21.48 tokens/s | +80.0% |
| 2K two requests, visible tokens over total wall time | 17.54 tokens/s | 8.27 tokens/s | +112.1% |
| 475K retrieval, cold first visible answer | 2,263.82 s | 2,090.00 s | +8.3% latency |
| 475K retrieval, restored first visible answer | 25.21 s | 30.56 s | -17.5% latency |

At 2K all three arms reproduced the same twelve complete transcripts with
zero cache hits. The rate for one request excludes the first visible frame;
the paired rate counts both answers over the full wall time. The table
uses the faster EXL3 control for each metric. The paired 95% bootstrap
intervals for the gain are +76.9% to +80.6% across six single requests
and +112.1% to +113.8% across three pairs. The 2K run used a 131,072-token
KV pool and a 36 GiB software cap.

At 475K both engines returned all three keys correctly on both documents.
Each overlapping repeat restored 474,880 tokens. The two documents had
distinct first pages. The table reports medians over those two cases.
The run used 1,048,576 global KV tokens and a 48 GiB software cap.
These short answers measure retrieval and cache restore. Long visible
decode throughput still needs its own comparison.

The prefill runs above both used a 256-row chunk. AmpWeave serving defaults
to 512 rows. A 1,024-row operator test was faster, but the full model's
logits differed at the wider chunk. It is not a verified lossless change.
Cold 32K client latency, mixed streaming behavior, and GPU execution on a
second architecture are separate checks. A successful CUDA build alone
does not verify another architecture.

See [AmpWeave v1](ampweave-v1.md) for the checkpoint seals, fixture generator,
and commands that reproduce these comparisons. The standalone converter
and synthetic fixture do not need the real model weights.
