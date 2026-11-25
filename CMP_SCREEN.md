# CMP development screens - 2026-11-25

These are development observations, not qualified comparisons. Other host GPU workloads were present during the completed mixed runs. The interrupted isolated vLLM 1,024-row run is not scored. EXL3 and AWQ are separate weight tiers.

| Engine | Weight and KV tier | Valid replies | Warm hits | Warm p95 TTFT | SLO goodput | Sampled peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| vLLM 0.34.0 | AWQ, BF16 KV | 23/23 | 5/7 | 1.77 s | 0.117 req/s | 17.50 GiB |
| SGLang 0.5.23 | AWQ, BF16 KV | 23/23 | 5/7 | 1.95 s | 0.117 req/s | 18.41 GiB |
| Tabby/ExLlamaV3 1.6.7 | EXL3, FP16 KV | 23/23 | 5/7 | 5.72 s | 0.117 req/s | 15.02 GiB |

Offered schedule: 0.125 requests/s, 180 seconds, 23 arrivals. All three miss the 1.50 s warm p95 TTFT limit. Peak memory is sampled by the launcher, including startup.

| Internal trace | Reference | Candidate | Result |
| --- | ---: | ---: | --- |
| 2K code steady decode | 3.26 tok/s | 66.53 tok/s | Marlin fails greedy parity |
| 8K computed prefill | 1145 tok/s | 2477 tok/s | Marlin remains opt-in |
| Greedy decode on Marlin (CPU vs GPU selection) | 67.11 tok/s | 71.33 tok/s | +5.4% to +7.3%, identical IDs on all traced cases in both pairs |

Internal traces used the same GPU 1 and fixed 192-step 2K code/prose inputs. Peer processes were recorded; this is not a release comparison. The compact 8K and the 14B 32K retrieval checks, as well as native tool and cancellation checks, are separately recorded under the run root.

## Exact AWQ eager unpacking

The eager reference now unpacks eight adjacent AWQ values per thread and
shares each scale and zero-point load across four rows. The BF16 weights
and cuBLAS call are unchanged. On one 74-SM 64 GiB CMP at 250 W:

| Workload | Scalar unpack | Vector unpack | Pair 1 / pair 2 |
| --- | ---: | ---: | ---: |
| 2K C1 steady decode, tok/s | 3.23-3.26 | 18.86-18.89 | 5.79x / 5.85x |
| 8K cold computed prefill, tok/s | 1,117-1,210 | 2,963-2,967 | 2.45x / 2.66x |
| Sampled peak VRAM | 17,764 MiB | 17,764 MiB | No change |

These are medians from two matched pairs in A-B-B-A order, with three waves
per cell. Each load has six 32-step code/prose traces and three 8K cold
prompts. Both used the 32,768-token context, 49,152 BF16 KV tokens, and four
slots. All 18 paired cases matched greedy tokens and stopping. A scalar
CPU check matched 121,896,960 dequantized values across K and MLP down
projections from the FP16-scale 4B and BF16-scale 14B packs. The full
192-step held-out decode traces, held-out 8K/16K prefill, and six chunk
boundary traces matched across all 496 output steps. The 14B HTTP smoke
passed the 32K retrieval case, the four-slot wave, and a native function
call after a streaming disconnect. Peer GPUs were active, so this is an
internal development comparison.

The measured copy bandwidth puts the approximate 2K C1 eager ceiling
at 26 tok/s, including reads and writes of the reconstructed weights.
At 18.9 tok/s the new path reaches roughly 73% of that estimate.

## Follow-up diagnostics

- In the real four-row layer 0 Q projection, default eager matched
  12,486 of 20,480 values from the round-once FP32 reference, and Marlin
  matched 20,470. Disallowing reduced-precision cuBLAS reduction made
  eager match all 20,480. Small differences remained at 512 rows.
- Full-precision eager still disagreed with Marlin at code token 164 and
  prose token 47 on the same recorded histories. A held-out prose input
  first differed at token 24. Switching Marlin from its eight-row tile
  to its 16-row tile left all three first differences unchanged.
- Caching rounded RoPE values preserved all 19 trace cases in both
  pairs. The 8K prefill changes were about -0.6% and +1.1%, within the
  2.2% control drift; the cache was discarded.
- Keeping eager prefill's KV and switching to Marlin for decode fixed the
  code mismatch but still changed prose. The hybrid remains a diagnostic.

## Resident AWQ weights

The optional `--awq-resident-mib 3072` budget kept about 3,020 MiB of extra
BF16 MLP weights resident. It uses the same dequantized values and cuBLAS
calls as the packed eager path. The corrected comparison built both arms
with vectorized unpacking. The first attempted comparison used scalar
unpacking in the candidate and is excluded.

| Internal trace | Packed eager | With resident weights | Change, pair 1 / pair 2 |
| --- | ---: | ---: | ---: |
| 2K C1 steady decode, tok/s | 19.11-19.23 | 20.94-20.98 | +8.9% / +9.8% |
| 8K cold computed prefill, tok/s | 3,013-3,056 | 3,101-3,116 | +2.0% / +2.9% |
| Sampled peak VRAM | 17,764 MiB | 20,804 MiB | +3,040 MiB |

Both A-B-B-A pairs matched all short trace cases. The combined runner
matched all 496 held-out and boundary steps, passed 32K retrieval and
the four-slot wave, and returned the expected native tool call. It used
49,152 KV tokens, four slots, and the same 22 GiB cap. The default budget
is zero. These are private development observations with peer GPUs active.

## Prefix admission under pressure

On a deliberately small 16,384-token pool, an 8K primer shared a
16-token head with a subsequent cold request. The old scheduler could
not reclaim any idle tail with that head retained. Both requests expired
with HTTP 429 in both control loads. Trimming only the cached tail freed
the required space while leaving live page references intact. Both
candidate loads served both requests; the returning request reused
8,144 tokens and reached first visible output in 299-320 ms. The baseline
did not complete, so there is no latency ratio.

Nsight Systems put eager unpacking at 47.2% of GPU kernel time in the
decode-heavy capture, including the initial 2K prefill. In a separate
8K Marlin capture, projection and attention accounted for 73.2% and
19.9%, respectively. These profiles identify where to investigate; the
instrumented times are excluded from the paired timing tables.

Raw inputs, traces, build digests, device samples, and comparison JSON
are under `.work/runs/20261125-marlin-parity/`.
