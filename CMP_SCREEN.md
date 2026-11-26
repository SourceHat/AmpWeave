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

## Snapshot verification on CPU

A warm-cache A-B-B-A check of `inspect-model` measured 4.55/4.54 s
with serial verification and 2.31/2.31 s with one helper thread on
the sealed 14B AWQ snapshot. This saves about 49% of the verification
and inspection phase. All four outputs matched byte for byte and
the timed arms did not read from disk. The compact AWQ snapshot
stayed serial and measured 1.22-1.25 s across the same check.

The initial EXL3 bracket read different amounts from disk, and
its 8.17 GB and 0.58 GB shards were too different in size for
the result to justify concurrent reads. The final code leaves
that pack serial and verifies the same seal. No GPU warmup or
serving latency is included. Receipts: `snapshot-verify-parallel/`.

## Tensor reads before CUDA upload

The loader reads packed weights into their final 16-bit or 32-bit
host buffers. It keeps the same validated offsets, dtypes and
little-endian bits and avoids allocating a second full buffer.

| 14B checkpoint slice | Original read and copy | Direct typed read | Peak host RSS |
| --- | ---: | ---: | ---: |
| AWQ, cached | 1.35 s | 0.70 s | 2.90 -> 1.45 GiB |
| EXL3, disk reads | 3.79 s | 3.08 s | 2.90 -> 1.45 GiB |

Each A-B-B-A bracket read 26 tensors, including the embedding and
layer zero. Disk input matched within each bracket: zero for AWQ
and the same nonzero block count for EXL3. All 1,682,712,064 words
matched the original reads. These timings exclude checkpoint hashing,
GPU upload and warmup. Receipts: `typed-tensor-load/`.

## Sampled token selection on CPU

The GPU owner thread now ranks logits with a stable radix sort and
reuses its buffers across requests. Logit order, ties by token ID,
floating-point accumulation and seeded draws stay the same.

| Synthetic 151,936-logit row | Original sampler | New sampler | CPU time reduction |
| --- | ---: | ---: | ---: |
| Peaked | 8.50 ms | 3.39 ms | 60.1% |
| Spread, top-p 1.0 | 8.60 ms | 3.85 ms | 55.2% |
| Many ties | 8.02 ms | 3.51 ms | 56.3% |

Each row uses two controls and two candidates in A-B-B-A order on
one pinned CPU, with 192 decisions per wave. All 1,152 candidate
choices matched the original sampler and control drift was below
0.5%. This measures only CPU sampling, with no GPU forward, logit
transfer, or streaming. Greedy mode uses the same path as before.
Receipts and benchmark source: `sampling-sort/`.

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

The isolated C1 A-B-A trace increased the budget from 3,072 to
4,096 MiB on the same eager path, keeping 32 MLP matrices instead
of 24. The candidate matched all 216 greedy choices and stopping
positions against each control. All three loads kept four slots
and 49,152 KV tokens at 250 W.

| Median of three fixed traces per class | 3 GiB, A1 / A2 | 4 GiB, B1 | Gain against A1 / A2 |
| --- | ---: | ---: | ---: |
| 2K code steady decode | 21.22 / 21.20 tok/s | 21.93 tok/s | 3.38% / 3.45% |
| 2K prose steady decode | 21.21 / 21.14 tok/s | 21.87 tok/s | 3.12% / 3.48% |
| 8K computed prefill | 3,132 / 3,128 tok/s | 3,162 tok/s | 0.95% / 1.09% |
| Sampled peak VRAM | 20,804 / 20,804 MiB | 21,796 MiB | 732 MiB below cap |

Control drift was at most 0.34%. Peer GPUs were active and there
was one candidate load. Keep this as an unscored decode lead for
held-out confirmation.
Receipt: `awq-resident-budget-screen/cmp0-d8d56150/`.

An independent cooled A-B-B-A confirmed the C1 decode gain. Each load
ran five fresh short traces per class, held-out 192-step code and
prose, cold 8K/16K and six chunk boundaries. The 856 greedy choices
and stopping positions matched in each pair. Control drift stayed
below 0.11%; candidate peak was 21,796 MiB in both loads.

| Median fixed trace | 3 GiB, A1 / A2 | 4 GiB, B1 / B2 | Paired gain |
| --- | ---: | ---: | ---: |
| Short code decode | 21.16 / 21.17 tok/s | 21.88 / 21.87 tok/s | 3.39% / 3.30% |
| Short prose decode | 21.15 / 21.16 tok/s | 21.83 / 21.86 tok/s | 3.25% / 3.29% |
| Held-out code decode | 21.02 / 21.03 tok/s | 21.73 / 21.72 tok/s | 3.38% / 3.28% |
| Held-out prose decode | 21.00 / 21.02 tok/s | 21.73 / 21.71 tok/s | 3.45% / 3.27% |

Computed 8K and 16K prefill improved by 0.85-1.15%. Peer GPUs
were active, so these remain unscored fixed traces.
Receipt: `awq-resident-budget-confirm/cmp0-d8d56150/`.

The four-request A-B-A used six short and two held-out 2K waves.
The trace auditor verified ordered membership and shared decode
turns. All 2,304 greedy choices and stopping positions matched
against both controls. Both budgets used four slots, 49,152 KV
tokens and 250 W; they peaked at 20,804/21,796 MiB.

| Aggregate fixed decode | 3 GiB, A1 / A2 | 4 GiB, B1 | Gain vs A1 / A2 |
| --- | ---: | ---: | ---: |
| Short code | 85.00 / 84.96 tok/s | 87.89 tok/s | 3.39% / 3.45% |
| Short prose | 84.74 / 84.78 tok/s | 87.69 tok/s | 3.48% / 3.43% |
| Held-out code | 84.49 / 84.51 tok/s | 87.40 tok/s | 3.44% / 3.41% |
| Held-out prose | 84.32 / 84.40 tok/s | 87.30 tok/s | 3.54% / 3.43% |

Control drift stayed below 0.11%; median computed 2K prefill
gained 1.11-1.16%. This run also had peer GPUs active and one
candidate load.
Receipt: `awq-resident-c4/cmp0-075cc4dd/`.

The isolated 4 GiB server passed mixed prefill cancellation while
two decoders finished, then returned HARBOR from an uncached 8K
retry. All six feature requests passed: 32,704-token retrieval,
the four-slot wave, and a native tool call. A clean reload gave the
same uncached reply. Both loads drained and sampled 21,796 MiB
at 250 W, 732 MiB below the cap. The main serving cap remains 3 GiB.
Receipt: `cmp0-075cc4dd-awq-resident-features/`.

The independent C4 A-B-B-A then matched 2,816 greedy choices and
stopping positions per pair. Both candidates gained at every decode
cell, each with 21,796 MiB sampled peak at 250 W. Control drift
was at most 0.38% and computed 2K prefill gained 0.61-1.04%.

| Aggregate decode | 3 GiB, A1 / A2 | 4 GiB, B1 / B2 | Paired gain |
| --- | ---: | ---: | ---: |
| Short code | 85.00 / 84.68 tok/s | 87.77 / 87.58 tok/s | 3.26% / 3.42% |
| Short prose | 84.77 / 84.52 tok/s | 87.49 / 87.35 tok/s | 3.21% / 3.35% |
| Held-out code | 84.41 / 84.23 tok/s | 87.26 / 86.97 tok/s | 3.38% / 3.25% |
| Held-out prose | 84.32 / 84.01 tok/s | 87.08 / 86.82 tok/s | 3.28% / 3.35% |

These remain peer-present diagnostics. Carry the 4 GiB option to
the private branch for parity with the current loader.
Receipt: `awq-resident-c4-confirm/cmp0-fecfafa2/`.

The guarded forward port at `5273d7b` on
`perf/awq-resident-integration` keeps the typed loader and zero
default. The native build includes SM80 and SM120, and all 28
workspace tests passed. On the 74-SM SM80 CMP it matched 2,032
archived choices and stops at 4 GiB and another 496 at 3 GiB.
It repeated mixed cancellation, uncached 8K recovery, 32K retrieval,
four slots, native tools, and clean reload. Both 4 GiB loads peaked
at 21,796 MiB. These are correctness checks; main remains capped at
3 GiB. Receipts: `awq-resident-integration-parity/cmp0-fecfafa2/`
and `cmp0-fecfafa2-awq-integration-features/`.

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

### Prefix lookup on CPU

The scheduler now skips prefixes whose first token differs and
compares the remaining tokens in blocks of complete pages. The
cache hit, tie order and physical page ownership stay the same.
With 64 cached branches that share an 8K prefix, a CPU A-B-B-A
microbenchmark measured the median time to admit a warm request:

| Page tokens | Serial token comparison | Block comparison |
| --- | ---: | ---: |
| 16 | 150.7/151.0 us | 38.3/38.1 us |
| 256 | 150.5/148.1 us | 36.2/36.6 us |

Each cell has 1,000 samples per arm and the same cache hits. A
plain page comparison slowed unrelated prompts, particularly for
256-token pages. With the first-token filter, both cold medians
improved and p95 stayed within 5% of the matched controls.
These timings only cover the CPU scheduler, with no CUDA work.
Receipts: `prefix-page-compare/`.

## Additional screens

| Change | Observed result | Decision |
| --- | --- | --- |
| 128 vs. 256 mixed prefill rows | Client p95 decode gaps fell from 124-127 ms to 91 ms; cold 8K first-token latency rose from 3.72-3.82 s to 5.31-5.35 s. Prose output changed. | Keep 256 as the default. |
| Warp reduction in RMSNorm | Exact short traces; decode changed by +0.8% and -0.2% across the two pairs. | Discard; within drift. |
| Unsplit FlashInfer decode at GQA ratio 5 | CPU-reference operator normalized RMSE was 0.00167. Both held-out decode cases changed tokens, and longer-context decode slowed. | Keep paged prefill for decode. |
| Eight-row eager AWQ unpack tile | Identical short traces; 2K decode regressed by 0.8-1.4%. | Keep four rows. |

## Native EXL3 serving

The standalone runner loaded the pinned EXL3 pack with FP16 KV,
256-token pages, a 49,152-token pool, and four slots on the 64 GiB CMP.
It passed 8K prefill, a native function call, exact retrieval from a
32,704-token prompt, and all four simultaneous 2K/4K/8K/16K requests.
The full smoke sampled 17,926 MiB; readiness took 22.5 s on a warm
reload. These are functional results, not evidence of a speed win over
Tabby. Raw outputs are in `exl3-engine-retry/` and `exl3-full-smoke/`.

Reconstructing the EXL3 output head once at load removes its repeated
reconstruction and shrinks the shared projection scratch. Both matched
pairs kept the same model, FP16 cache, and slot allocation:

| EXL3 internal trace | Reconstruct per token | Reconstruct once | Change, pair 1 / pair 2 |
| --- | ---: | ---: | ---: |
| 2K C1 steady decode, tok/s | 11.17-11.37 | 11.70-11.73 | +3.2% / +4.7% |
| 8K cold computed prefill, tok/s | 2,233-2,267 | 2,242-2,258 | -0.4% / +0.4% |
| Sampled peak VRAM | 17,924 MiB | 17,540 MiB | -384 MiB |

All short cases in both pairs and all 400 held-out steps matched.
The new build repeated the 32K, four-slot, and native tool smoke checks.
Peer GPUs were active during these internal timings.

Raw inputs, traces, build digests, device samples, and comparison JSON
are under `.work/runs/20261125-marlin-parity/`.

## EXL3 single-row attention

The fused route reads the packed weights directly for Q, K, V and the
attention output projection. The MLP and larger batches continue with the
same reconstruction and cuBLAS math. The private `exl3-attention` projection
mode is opt-in and requires SM80.

| EXL3 internal trace | Eager | Fused attention | Change, pair 1 / pair 2 |
| --- | ---: | ---: | ---: |
| 2K C1 steady decode, tok/s | 11.50-11.79 | 13.46-13.54 | +14.9% / +17.1% |
| 8K cold computed prefill, tok/s | 2,203-2,249 | 2,219-2,225 | -1.0% / +0.7% |
| Sampled peak VRAM | 17,540 MiB | 17,542 MiB | +2 MiB |

The integrated runner repeated the three-wave screen with five waves per
cell in A-B-B-A order. Decode control drift was 2.4%. Both arms used
49,152 FP16 KV tokens, 256-token pages, and
four slots on the same 64 GiB CMP at 250 W. All 936 held-out output steps
matched, including one-row tails at chunk boundaries. The integrated binary
also matched the eager response hashes and stopping reasons in the 32K
retrieval, four-slot wave, and native tool checks. Full fusion and MLP-only
fusion both changed a held-out prose token at position 63 and were discarded.

Peer GPUs were active; these are internal development measurements. Raw
receipts are in `exl3-attention-integrated-pairs/` and `exl3-attention-http/`;
see also `exl3-attention-extra-parity.json` in the same run root. The
instrumented short trace put original-basis reconstruction at 47.7% of GPU
kernel time.

## EXL3 original-basis MLP

The single-row MLP path uses reconstructed FP16 weights in the same thread
block that produced them. Only FP32 partial sums go through device memory.
The integrated runner changed 2K C1 decode from 13.14-13.19 to 17.51-17.59
tok/s (+33.4% and +33.2%) over the fused attention path in five-wave
A-B-B-A pairs. Decode control drift was 0.4%. Sampled peak stayed at
about 17.1 GiB; cold 8K prefill changed by +1.9% and +3.3%.
All 784 held-out steps matched, along with the response hashes and
stopping reasons in retrieval, the four-slot wave, and native tools.
Receipts are in `exl3-single-row-confirm/`, `exl3-single-row-holdout/`,
and `exl3-single-row-http/`. The earlier prototype results are in
`exl3-mlp-dot-pairs/`.

## EXL3 idle prefill shape

Both arms used fused attention, four slots, 49,152 FP16 KV tokens and a
256-row mixed chunk on the same CMP. Raising only the idle chunk kept
the results below the 22 GiB cap:

| EXL3 internal trace | 512 rows | 1,024 rows | Change, pair 1 / pair 2 |
| --- | ---: | ---: | ---: |
| 8K cold computed prefill, tok/s | 2,211-2,251 | 2,924-2,930 | +30.2% / +32.2% |
| 16K cold computed prefill, tok/s | 1,750-1,915 | 2,265-2,276 | +18.9% / +29.4% |
| 2K C1 steady decode, tok/s | 12.88-13.36 | 12.99-13.06 | -2.2% / +0.8% |
| Sampled peak VRAM | 17,542 MiB | 17,606 MiB | +64 MiB |

Each pair matched all 960 generated steps, including the chunk boundary
cases. Each load had five 8K prompts and one 16K prompt. The lower sample
count at 16K and 8.6% incumbent drift make that estimate less precise.
The 896-row EXL3 route and both larger AWQ sizes changed held-out greedy
output. Keep the default chunk at 512. The 1,024-row EXL3 results are from
`prefill-chunk-confirm-exl3/`.

The combined `--projection exl3-single-row --idle-chunk 1024` path matched
all 960 steps against both individual paths. It measured 17.43 tok/s on
2K C1 decode and 2,921 tok/s on cold 8K prefill. Decode stayed within
0.5% of the decode-only build and prefill within 0.1% of the prefill-only
build. The combined build sampled 17,606 MiB. These are trace results;
the same-card mixed replay is a separate check. See `exl3-stack/`.

An AWQ packed dot prototype retained the same BF16 unpacking but changed
the order of reduction. It reached roughly 49 tok/s on 2K C1, and changed
held-out prose at output 62. The prototype stays out of serving. See
`awq-packed-dot-first/A1-vs-B1.json`.

On the same forced history, eager favored token 1986 over 10234 by
0.00970 in logit score. The packed attention-only and MLP-only variants
both favored 10234. Eager with full precision cuBLAS reductions during
prefill alone also flipped the choice; changing only the decode
reductions kept all 63 greedy IDs. This isolates a sensitivity in the
reference prefill without qualifying either packed path. See
`awq-token62/` and `awq-token62-phases/`.

The 30-request EXL3 replay at 0.25 requests/s completed 21 requests in
both arms and rejected nine with HTTP 429. Applying the single-row MLP
and larger idle prefill left p95 client time per output token at about
148 ms. Nsight profiles with two and four code requests attributed
56.3% and 52.5% of GPU kernel time to original-basis reconstruction.
Those captures included prefill and code generation; they are
diagnostics, not steady decode timing. See `exl3-stack-mixed-{control,candidate}/`
and `exl3-multirow-profiles/`.

## EXL3 concurrent decode

One reconstructed MLP weight tile now serves up to four requests in a
decode batch. The `exl3-multi-row` mode keeps the single-row paths and
uses the batched MLP on four-bit projections only when every row is a
decode token. Attention and batches that include prefill use their
previous paths.

| Active requests | Before, tok/s per request | Batched MLP, tok/s per request | Change, pair 1 / pair 2 |
| --- | ---: | ---: | ---: |
| 2 | 11.68-11.76 | 14.69-14.71 | +24.9% / +26.0% |
| 3 | 11.58 | 14.02-14.05 | +21.1% / +21.3% |
| 4 | 11.53-11.68 | 13.66-13.68 | +17.1% / +18.5% |

Each load ran five fixed-width waves with 2K prompts and 32 output steps.
All 1,728 fresh held-out steps matched across the three widths. Prompt
timing varied less than 1%, and every arm sampled the same 17,606 MiB
peak with four slots and 49,152 FP16 KV tokens. Each comparison used one
card at 250 W. Peer workloads were active. Receipts:
`exl3-multirow-confirm-c{2,3,4}/` and `exl3-multirow-heldout-c{2,3,4}/`.

The integrated build repeated all 1,728 held-out steps and passed 32K
retrieval, the four-slot wave, and the native tool check. See
`exl3-multirow-main/` and `exl3-multirow-main-http/`.

The first mixed replay enabled the new MLP at widths two and four.
At 0.125 requests/s both arms finished 23/23 and fell short of the
latency gates. Client p95 time per output token was 134 ms versus
136 ms (limit 80 ms). Warm p95 first-visible latency was 8.21 s
versus 9.25 s, with five full prefix hits and two partial hits in
each arm. On the control, batches containing both decode and prefill
took 42% of forward time. The replay supports the next mixed-prefill
experiment and does not qualify a throughput win. See
`exl3-multirow-mixed-0125-{control,candidate}/`.

The integrated two-through-four path also finished 23/23 at 0.125
requests/s. Compared with the single-row mode, p95 client time per output
token moved from 133.3 to 130.8 ms and p95 stream gap from 183 to 191 ms.
Both arms had five full warm hits and two partial hits and failed the
mixed latency gates. Batches with prefill and live decoders accounted for
41-43% of total forward time. See `exl3-full-multirow-mixed-0125-*/`.

## Mixed prefill and cache pressure

In three short waves with two generators and an 8K arrival, reducing
the mixed chunk from 256 to 128 rows shortened median wave p95 visible
gaps from 170 to 123 ms. Cold 8K time to first visible token rose from
4.10 to 5.87 s, time per output token stayed near 91 ms, and one prose
response changed. Keep 256. See `exl3-short-mixed-chunk-*/`.
At 512 rows, median cold 8K first-token time improved from 4.10 to 3.00 s,
but median wave p95 visible gaps rose from 171 to 231 ms, above the
200 ms limit. Output hashes also differed. See `exl3-mixed-512-chunk-*/`.

Keeping 3 GiB of reconstructed MLP weights on the GPU reduced median
cold 8K first-token time from 4.07 to 3.98 s in the same screen, with
no material change in time per output token. Sampled peak increased
from 17,606 to 20,678 MiB. In the five-wave A-B-B-A repeat the paired
first-token improvements were 2.4% and 5.4%, below the 10% drift between
control loads. All response hashes matched in both pairs. Keep this
candidate out of the runner. See `exl3-short-mixed-resident-*/` and
`exl3-confirm-mixed-resident-*/`.

A phase-tagged Nsight capture isolated 25 turns with two decoders and
prefill. Mean projected GPU time was 163 ms per mixed turn versus
68 ms for two decoders alone. Within the mixed turn, reconstruction
accounted for 58 ms of kernel time, GEMM and its reductions for 69 ms,
and paged attention for 26 ms. These are instrumented diagnostics.
See `exl3-mixed-nvtx/range-kernels.csv` and `exl3-mixed-nvtx/range-gpu.csv`.

The forward counters also bound what it would take to hit an 80 ms
mean per decode row at the observed mix. In the earlier 0.125 req/s
EXL3 control, the mean was 92.5 ms, 18.5% of decode rows shared a
batch with prefill, and those mixed batches would need about 39%
less time if everything else stayed fixed. Two-decoder batches
averaged 72.9 ms alone and 170.3 ms with prefill, which occupied
21.6% of their turns. Four-decoder batches with no prefill already
averaged 81.9 ms in that run.

The resident weight and exclusive reclaim run was closer to the
modeled mean target: 81.0 ms and 13.6% mixed rows. It still had
105.8 ms client p95 time per token. These are separate historical
configurations and schedules, not a paired speed comparison.
An 80 ms forward mean does not establish a client p95 pass.
Receipts: `forward-load-audit/`.

A separate screen uses the exact 16K fixed batch capture with
two decoders and 256-token prefill chunks. Holding both decoders
active throughout the prefill window, adding enough decode-only
steps to reach an 80 ms mean at the recorded costs would take
29.7-29.9 s for the controls and 26.6 s with the wider 16K path.
The latter would need about 23% less mixed forward time, or
decode-only steps of at most 47.3 ms instead of 63.4 ms, to fit
both limits at this overlap. Even the fastest observed decode-only
step leaves the wide arm above 16 s in the model.

The first 8K of the same capture also misses its 8 s budget in
this model. The live replay can behave differently because a
decoder may finish while prefill is underway, and the client
TPOT covers the complete reply. These are conditional estimates
for choosing a trial, with no new device timings.
Receipt: `prefill-budget-screen/screen.json`.

The scheduler now checks physical capacity before evicting cached pages.
In a deliberately small 3,072-token pool, a queued request could not fit
until another request finished. The old scheduler evicted a prefix on
the failed attempt. The returning 513-token request now reused 512
tokens with the same reply and stop reason. Server prefill fell from
183 to 52 ms; the blocked request still waited about 5.36 s in both
arms. See `exl3-cache-pressure/` for the functional test. This is a
targeted cache result, not an open-loop throughput claim.

At 0.125 requests/s, the capacity guard and control both finished 23/23
with five full warm hits and two partial hits. Both failed the latency
gates. Client p95 time per output token was 117 ms for the control and
132 ms for the guard. The guard fixes unnecessary eviction but showed
no mixed throughput gain in this diagnostic. In the control, the
slowest warm request spent 157 ms in the admission queue and 4.18 s
in prefill. About 3.62 s remained between dispatch and first visible
output after accounting for those measured stages. See
`exl3-capacity-mixed-0125-{control,candidate}/`.

## EXL3 mixed projection probes

At 258 rows (256 prefill and two decode), using two weight buffers in
series cost the same as reusing one. Overlapping the up reconstruction
with the gate GEMM preserved all 8,982,528 FP16 outputs on each card.
Even if the time saved at layer 0 held across all 40 layers, it would
save only about 1.1-1.4 ms of the 163 ms mixed turn. Keep serial scratch.

| 74-SM CMP | One buffer, ms per pair | Two serial buffers | Two overlapping streams |
| --- | ---: | ---: | ---: |
| GPU 0 | 1.643 | 1.642 | 1.608 |
| GPU 1 | 1.641 | 1.638 | 1.614 |

A separate CUDA prototype used each reconstructed weight tile from
shared memory for the entire 258-row batch. The unsplit accumulation
matched all 5,812,224 FP16 values across both shapes. It took 1.77x
as long for gate and 2.44x as long for down. Four splits still took
longer and changed some values. Keep reconstruction followed by cuBLAS.

| Actual packed projection | Reconstruction and cuBLAS, ms | Fused, one split | Fused, four splits |
| --- | ---: | ---: | ---: |
| Layer 0 gate, 258 x 5120 x 17408 | 0.760 | 1.347 | 1.401 |
| Layer 15 down, 258 x 17408 x 5120 | 0.864 | 2.111 | 1.642 |

Both tables use medians of repeated CUDA event timings with neighbouring
controls. Training was active on other GPUs. These are operator results;
no serving recipe changed. Receipts: `exl3-gate-up/` and
`exl3-fused-prefill/`.

## EXL3 mixed attention tiles

With two decoders and a 256-row prefill, widening the query tile in
FlashInfer from 16 to 64 reduced attention operator time by 42-43%.
Both arms used 256-token FP16 pages and 49,152 physical KV tokens.
The pinned dispatcher rejected the 32-row tile for this head shape.

| Prefill sequence history | Tile 16 | Tile 64 |
| --- | ---: | ---: |
| 4,197 tokens | 0.506 ms | 0.290 ms |
| 8,393 tokens | 0.977 ms | 0.565 ms |

In two full-model short pairs, with the order reversed on the second
74-SM CMP, the wide tile reduced mean C2 mixed forward time by 5.5%
and 8.3%. All arms completed nine requests and sampled 17,606 MiB.
The same prose response changed in both pairs. Keep this uniform
wide tile out of the serving path.

| Three-wave median | GPU 0, tile 16 to 64 | GPU 1, tile 16 to 64 |
| --- | ---: | ---: |
| Cold 8K first visible token | 4.069 to 3.855 s | 4.185 to 3.827 s |
| Client p95 time per output token | 90.9 to 89.5 ms | 91.8 to 88.7 ms |
| Client p95 visible stream gap | 168.6 to 157.1 ms | 172.1 to 154.6 ms |

Using separate query worklists keeps tile 16 for decoders and uses tile
64 for prefill. That returned all 10,240 decode values bit for bit on
each operator probe and kept a 41-44% reduction in joined attention
time. Prefill values still differed. The split path cut mixed C2
forward time by 5.4% and 7.9%, but each three-wave pair still had one
changed prose reply. Those changes can enter during the early prefill
of the second request, while just one other request is decoding.

Restricting the split path to at least two decoders removed that early
case but did not establish parity. Median cold 8K first-token time fell
from 4.111 to 3.914 s on GPU 0 and 4.186 to 3.883 s on GPU 1. The two
pairs matched 9/9 and 8/9 response hashes and stop reasons, respectively.
The wrapper reported a shell parse error after collecting all waves;
the timing, parity and device receipts were complete. Keep the existing
attention dispatch. Compare fixed batch descriptors before attributing
the remaining prose difference to the kernel or changed arrival timing.

All tests had peer training activity and are unscored.
Receipts: `exl3-attn-tile/`, `exl3-attn-tile-mixed/`, and
`exl3-attn-tile-split-mixed/`, with the two decoder trial in
`exl3-attn-tile-split-c2-mixed/`.

### Fixed batches explain the prose mismatch

Two fresh captures of wave 24119 ran the code and prose prompts in
opposite prefill orders. The first different prose choice was token
25 (ID 2990 versus 7424). Each capture contains 137 batches and 260
scored rows. Replaying each with both tile settings reproduced all
520 greedy choices, with all 512 code and prose logit rows bit for
bit. Only the eight logit rows for the 8K request changed bits; it
returned the same answer and stop token. Replaying either capture
with tile 16 on the other CMP produced a byte identical receipt.
The prose difference follows the batch schedule even with tile 16.

The 8K arrival in this wave reused 1,792 tokens from an earlier
prompt. Its earlier timing compares a partially cached request in
both arms. The first offline replay excluded shared pages and
stopped there; the corrected replay accepts complete shared pages
only when an earlier captured batch wrote them. Fixed-batch results
and failed attempts are in `exl3-fixed-batch/`.

The follow-up confirmation uses fresh prompts with distinct
prefixes and separately tests each arrival order. The serving
default remains tile 16 until that comparison and the applicable
feature and output checks pass.

### Distinct cold prefixes and matched arrival order

The two five-wave A-B-B-A blocks completed all 120 requests, including
40 genuinely cold 8K arrivals. All 60 matched control-to-candidate
responses agreed on output hash and stop reason, at 17,606 MiB sampled
peak in every arm. One prose response changed between the prose-first
control loads, and changed the same way between the two candidate loads.

| Arrival order | Cold 8K first token, pair 1 | Cold 8K first token, pair 2 | Control drift |
| --- | ---: | ---: | ---: |
| Code first | 5.142 to 4.940 s (3.9% less) | 5.302 to 4.984 s (6.0% less) | 3.1% |
| Prose first | 5.166 to 4.993 s (3.4% less) | 5.700 to 5.313 s (6.8% less) | 10.3% |

The code-first improvement cleared drift. The prose-first block
remained inconclusive: sampled mean SM clocks fell from 1,364 MHz in
A1 to 1,231 MHz in A2, with GPU temperature reaching 85 C. The extra
pair started the loads at 43 C and 45 C, without changing board
settings. Mean SM clocks matched within 1 MHz. Cold 8K first-token
time fell from 5.180 to 4.901 s (5.4%), and mean C2 mixed forward time
fell from 160.1 to 151.2 ms (5.5%). All 15 responses matched, and both
loads peaked at 17,606 MiB.

All arms were peer-present diagnostics; their median wave p95 time per
output token remained above 80 ms. See `exl3-attn-distinct-confirm/`
and `exl3-attn-distinct-cool-pair/`. A narrower build restricts the
wide tile to two decoders and one 256-row prefill, with every history
at or below 8,192 tokens. Its 32,704-token retrieval, four-slot wave
and native tool call passed. That feature wave did not produce the
eligible shape, so the activation assertion failed. Separate paired
waves check activation and output parity on the narrow build.
Receipts: `exl3-wide-guarded-feature/` and
`exl3-wide-guarded-activation/`.

Both narrow-build activation pairs matched all 18 responses and
stopping decisions at zero cached tokens on the 8K arrivals. The
tracked `--exl3-wide-prefill` option repeated a three-wave pair:
5.077 to 4.884 s cold 8K first-token time (3.8%), all nine responses
and stop reasons exact, and 96 wide batches on the candidate versus
zero on the control. Both sampled 17,606 MiB. Median wave p95 time
per output token was 95.0 versus 93.9 ms; the 80 ms target remains open.
During a separate cancellation check, the active prefill disconnected
after the first wide batch. Both decoding requests finished, the
queue and active slots drained, and retrying the 8K request returned
the exact expected answer with zero cached tokens. Peer training was
active. See `exl3-wide-tracked-pair/` and `exl3-wide-tracked-cancel/`.

### Combined EXL3 QKV operator

A native probe reconstructed the three QKV tensors into one weight
buffer, multiplied once, then split the outputs. In the 258-row mixed
shape it took 0.461 ms versus 0.500 ms for three calls. Q matched
exactly; K and V changed FP16 values. At 1,024 idle prefill rows all
7,340,032 outputs matched, with latency 0.687 versus 0.711 ms. Those
savings are under 1% of a full mixed turn even if repeated at every
layer. Keep the existing projections. See `exl3-qkv-probe/`.

### Batched decode attention projections

The existing four-bit EXL3 batched dot kernel can also consume the Q,
K, V and output projections in a decode-only batch. In the first
three-wave C2 screen it raised median decode from 15.03 and 14.89
tok/s per request on the neighbouring controls to 16.11 tok/s
(7.2% and 8.2%). All 192 greedy choices matched. This is a screen
with peer activity; it does not qualify the faster route. See
`exl3-decode-attn-rows-screen-c2/`. On the separate 384-choice
held-out C2 trace, decode rose from 14.87 to 16.02 tok/s per
request, but prose first differed at step 174 (ID 26052 vs 501).
Keep the current attention projections. See
`exl3-decode-attn-rows-heldout-c2/`.

Changing only the Q projection preserved all 384 greedy choices
on the forced history, including the close choice at step 174.
Changing only the output projection flipped that same choice from
26052 to 501. The control margin was 0.00088; the alternative
margin was 0.00658 for token 501. The Q-only route then failed the
GPU-greedy three-wave screen: both controls agreed, but prose
changed at step 25 in all three waves. It gained 2.7-3.0% of
decode speed. Keep Q and output projections on the existing path.
See `exl3-decode-attn-subset-{q,o}-c2/` and
`exl3-decode-attn-q-greedy-screen-c2/`.

### C1 graph replay of one attention block

A native CUDA graph captured one width-1 attention block with
the real packed Q/K/V/O projections, Q/K norms, RoPE, KV writes,
and paged attention. The probe restaged token positions and page
tables outside capture. It cleared eager outputs and restored the
starting KV buffers before testing the graph. At 2,048, 2,049 and
2,304 history tokens, including page remaps, all 15,360 output
halves matched eager exactly. Capture plus upload took 4.22 ms.
At the final shape, median device time was 0.217 ms eager versus
0.206 ms replayed, excluding staging. This validates an operator,
not an end-to-end decode gain. See `exl3-graph-attention/`.

### Full C1 decode graph

The standalone full graph captured embeddings, all decoder layers, the
output head and GPU greedy selection. Each comparison started from a
fresh eager prefill and fed back the same dynamic eager token IDs.
Timing includes the checked metadata uploads and token readback.

| Prompt tokens | CMP 0 graph vs eager controls | CMP 1 graph vs eager controls |
| --- | ---: | ---: |
| 2,047 | 2.09% less time per step | 1.88% less |
| 2,048 | 1.30% less | 1.54% less |
| 2,049 | 1.44% less | 0.97% less |
| 8,192 | 1.61% less | 1.25% less |

All 256 captured decode choices and stopping positions agreed with
eager. The eight extra checks beyond the capture limit used eager and
agreed as well. Capture plus upload took 3.4-3.9 ms; both cards sampled
17,644 MiB, including 38 MiB of graph allocation. Staging without
capture did not materially improve timing. The median reduction was
1.52% and 1.39% across the tested shapes; keep this experimental and
test a two-decoder graph separately. All results are unscored.
Receipts: `exl3-c1-full-graph/`.

### Wide prefill coverage at 0.125 requests/s

The opt-in path activated in 8 of 183 batches that contained
two decode rows plus prefill (8 of 507 total prefill batches).
At 0.125 requests/s, all 23 requests completed, with five full
warm hits and two partial hits. Warm p95 first-token time was
7.94 s and client p95 time per output token was 116.6 ms. The
workload still misses the latency gates. The cooled same-card
control also completed 23/23, with all responses, stop reasons
and cache counts matching the candidate. Both sampled 17,606 MiB
and had the same goodput, 0.0278 requests/s. Client p95 time per
output token was 116.8 versus 116.6 ms; warm p95 first-token
time was 7.97 versus 7.94 s. Leave the option off by default.
Both loads are unscored peer-present diagnostics.
See `exl3-wide-mixed-coverage-*/`.

### Full C2 decode graph

The graph ran the existing two-row MLP path with a separate KV page
table for each request. At four prompt lengths, each card ran 32 decode
steps for both requests. All 512 token choices and stopping positions
matched dynamic eager, including both sides of the 2,048-token page
boundary. This screen did not exercise fallback above the capture range.

| Prompt tokens per request | CMP 0 eager / graph, ms per step | CMP 1 eager / graph, ms per step |
| --- | ---: | ---: |
| 2,047 | 66.85 / 65.88 | 67.19 / 65.72 |
| 2,048 | 67.35 / 65.86 | 67.59 / 66.38 |
| 2,049 | 67.55 / 66.51 | 67.96 / 66.58 |
| 8,192 | 71.23 / 69.73 | 71.53 / 70.75 |

Eager is the mean of the two bracketing medians. These step times
include metadata staging and token readback. The median reductions
across shapes were 1.82% and 1.91%; staged eager moved less than 0.5%
in either direction. Capture and upload took 80-85 ms and added
42 MiB to a sampled peak of 17,646 MiB. Neither card cleared the
2% gate across the suite. Keep the graph in diagnostics and target
the mixed-turn reconstruction cost next. Peer work was active
throughout, so the runs are unscored. Receipts: `exl3-c2-full-graph/`.

### EXL3 reconstruction thread count

At 256 threads per 128x128 tile, the sum of the seven projection
medians was 1.467 ms at layer 0 and 1.465 ms at layer 15. Running
128 threads took 1.488 and 1.497 ms; 512 took 1.484 and 1.490 ms.
Each variant matched all 660,602,880 FP16 weight values across
the two layers. The three MLP projections all slowed down on
both cards, so keep the existing launch width. These were
bracketed operator timings, not serving runs; peer training was
active. Receipts: `exl3-reconstruct-width/`.

### EXL3 packed weight staging

At the original 256-thread width, asynchronous copies into shared
memory changed the summed operator medians from 1.460 to 1.420 ms
at layer 0 and from 1.455 to 1.412 ms at layer 15. Reading one word
per warp lane and obtaining its adjacent word with a shuffle took
1.434 and 1.435 ms. Both variants matched every one of the
660,602,880 reconstructed FP16 values. The faster copy path saves
2.8-2.9% of reconstruction time, about 1% of a profiled mixed turn.
Keep the result as a possible addition to a larger improvement.
Neither path has been integrated. Receipts: `exl3-reconstruct-io/`.

The same async copy is built as an isolated packed decode operator
for widths 2 through 4. In the archived two-decoder profile,
packed MLP dot kernels took 44.4 ms of the 67.8 ms forward.
This probe changes the initial tile copy only and keeps the
FP32 accumulation and FP16 conversion in the same order.
The SM80 and SM120 cubins use the same registers and shared
memory as their controls. Compare gate, up and down on three
input seeds, with bit checks for every partial and output and
timing bracketed by controls. Build and offline checks passed.

The layer-0 C2 run matched all 12,533,760 partials and 239,616
outputs bit for bit. Up and down each saved less than 0.7% against
both controls. Gate took 0.418 ms between controls of 0.464 and
0.376 ms, leaving no repeatable gain. Keep the existing copy path.
Receipts: `exl3-dot-stage-preflight/` and
`exl3-dot-stage/cmp0-524ad78f-layer0-c2/`.

### EXL3 resident weights for batched decode

Reading a resident FP16 matrix preserves the packed dot kernel's
per-lane FMA, warp sum, and cross-split reduction. On three inputs
per projection, it matched all 37,601,280 FP32 partial sums and
718,848 FP16 outputs.

| Real MLP projection | C2 packed / resident, ms | C4 packed / resident, ms |
| --- | ---: | ---: |
| Gate | 0.463 / 0.138 | 0.412 / 0.147 |
| Up | 0.376 / 0.132 | 0.411 / 0.147 |
| Down | 0.377 / 0.141 | 0.415 / 0.160 |

C2 uses layer 0 on CMP 0; C4 uses layer 15 on CMP 1. Each number
is a median from five bracketed operator waves that repeat one
projection at a time. Receipts: `exl3-dense-decode/`.

The full model used the resident path only for decode batches of
two to four rows and kept the packed weights for the other shapes.
It cached the first 18 MLP matrices in 3,060 MiB. Each load ran
three waves with 2,048 input tokens and 32 output steps per request.

| Decode width | Control medians, tok/s per request | Resident, tok/s per request | Gain over the two controls |
| --- | ---: | ---: | ---: |
| 2 | 15.00 / 14.85 | 16.01 | 6.8% / 7.9% |
| 4 | 14.04 / 13.94 | 14.89 | 6.1% / 6.8% |

All 576 greedy choices and stopping positions matched both controls.
Prefill varied less than 1%. Sampled peak rose from 17,606 to
20,678 MiB, within 22 GiB. Both arms used four slots and 49,152
FP16 KV tokens. The cooled A-B-B-A trials use fresh held-out inputs
as well as five short waves per load. This remains an unscored
EXL3 diagnostic with peer training active. No serving default
changed. Receipts: `exl3-dense-decode-bracket-c{2,4}/`.

The cooled A-B-B-A loads started at 42-45 C. Each load ran five
short waves and a separate held-out wave of 192 steps per request.

| Decode width | Steady decode gain, short pairs | Control drift | Held-out choices matched |
| --- | ---: | ---: | ---: |
| 2 | 6.26% / 6.72% | 0.60% | 768 / 768 |
| 4 | 7.08% / 7.10% | 0.04% | 1,536 / 1,536 |

Stopping positions also matched, prefill varied by less than 0.5%,
and sampled peaks remained 17,606 / 20,678 MiB. These are unscored
peer-present diagnostics. Receipts: `exl3-dense-decode-confirm-c{2,4}/`.

### Reuse the decode weight cache for prefill

The next trial passes the same resident FP16 weights to the same
cuBLAS call instead of reconstructing them in each prefill chunk.
Both arms keep the decode cache and peak at 20,678 MiB. On two recorded
137-batch schedules, output logits matched bit for bit for all 520
scored rows.

| Fixed capture | Two decoders plus prefill, control / reuse | Reduction |
| --- | ---: | ---: |
| CMP 0 | 162.80 / 155.62 ms | 4.4% |
| CMP 1 | 163.14 / 157.55 ms | 3.4% |

Each capture had 25 of these mixed turns. The cache was used in all
35 batches containing prefill per capture. The path did not activate
in decode-only batches, whose median forward times stayed within 0.4%.
The fixed schedules verify arithmetic and isolate forward time. Cooled
HTTP brackets used distinct prompts and both arrival orders.
Receipts: `exl3-dense-combined-fixed/`.

The three-wave HTTP brackets compared prefill reuse with the
decode-only cache. They matched all 18 replies, finish reasons and
cache counts against both controls. Every cold 8K arrival had zero
cached tokens and each load sampled 20,678 MiB.

| Arrival order | Cold 8K first token, controls / reuse | Client p95 time per output token, controls / reuse |
| --- | ---: | ---: |
| Code first | 5.122 / 5.131 s to 4.888 s | 92.26 / 92.32 ms to 90.05 ms |
| Prose first | 5.129 / 5.130 s to 4.906 s | 92.69 / 92.63 ms to 90.35 ms |

First-token time fell 4.4-4.7%, versus less than 0.2% control drift.
Median wave p95 visible gaps fell from 170-172 ms to 163-164 ms.
The path activated in all 126 prefill batches per candidate load.
This is an unscored screen; the regular mixed traffic and feature
checks are separate. Receipts: `exl3-dense-combined-http/`.

The combined cache passed live cancellation after the first
resident prefill batch with two decoders. Both decoders finished
and the scheduler returned to no active or queued requests.
The retry reused zero tokens, processed all 8,192 input tokens
and returned the expected answer. The same process passed
32,704-token retrieval, the 2K/4K/8K/16K four-slot smoke and the
native tool call, then shut down cleanly. Peak was 20,678 MiB.
Receipts: `exl3-dense-combined-features/`.

On the 0.125 requests/s mixed schedule, the stacked cache and the
unmodified runner each completed all 23 requests. The stack reused
weights in 507 prefill batches and returned the same cache counts
and stopping reasons. One 16K reply at the 80-second arrival had a
different text hash (both produced 192 tokens and passed the fixture).

| Mixed metric | Control | Stack | Limit |
| --- | ---: | ---: | ---: |
| Cold 2K p95 first token | 3.59 s | 3.13 s | 2.50 s |
| Cold 8K p95 first token | 9.26 s | 8.53 s | 8.00 s |
| Cold 16K p95 first token | 12.09 s | 11.58 s | 16.00 s |
| Warm p95 first token | 7.87 s | 7.26 s | 1.50 s |
| Client p95 time per output token | 116.16 ms | 104.65 ms | 80 ms |
| Client p95 visible gap | 178.11 ms | 169.06 ms | 200 ms |

Five versus eight requests met their individual limits. Neither
arm passed the workload gates. Peak rose from 17,606 to 20,678 MiB.
This is an unscored diagnostic with peer activity. A repeat of the
137-batch fixed schedule with the entire cache toggled matched all
260 logit rows. A targeted 16K capture used the same fixture that
changed in the live replay, with two decoders and 64 mixed C2
turns. On its frozen 274-batch schedule, all 448 logit rows matched
and median C2 mixed forward time fell from 177.50 to 171.50 ms.
These captures verify the executed arithmetic. They do not recreate
the original mixed schedule.
Receipts: `exl3-dense-combined-mixed-card0-0125-*/` and
`exl3-dense-stack-{fixed,16k}/`.

### Warm KV eviction under pressure

The first 96 seconds of the mixed schedule reproduced both partial
hits on the combined stack. A cold 8K admission reclaimed 21 of 32
pages from one 8K primer while an idle 64-page cold tail was available.
At the 80-second cold 16K admission, removing the other primer's 32
shared references freed zero pages. The following trim removed 24
pages from its returning branch even though two idle cold 8K tails
remained. The affected warm requests reused 2,816 and 2,560 tokens
and took 3.77 and 7.42 s to first output. The two full hits took
0.42 and 0.37 s.

The tested policy changes only victim selection: use the longest
idle tail whose pages can be freed immediately. Stop at the shared
portion, and fall back to the existing order if no exclusive tail
exists. The page pool, admission order and decoder are unchanged.
The Rust scheduler passed eight local tests, including retaining
an older prefix under pressure and reclaiming shared-only tails.

On the same CMP, all four warm returns kept their full 8,192-token
prefixes. Reclaiming a cold tail first cut the 48-second return
from 3.77 to 0.39 s. The 88-second return fell from 7.42 to 3.73 s;
only 0.36 s was its own prefill, with 0.06 s of admission queue.
The remaining delay points to the preceding 16K prefill. All 12
requests completed and passed their fixture checks. Eleven reply
hashes matched; the same 16K response as in the regular replay
switched hashes even though the weight cache stayed enabled.

A separate scheduling trial lets a request with at least 512 cached
tokens and at most 512 fresh tokens go first for at most two
consecutive prefill turns. Its core tests passed, including a
case that forces the oldest request to make progress on the
third turn. Full-duration reclaim and the short priority diagnostic
finished. On the 180-second run, exclusive reclaim kept all seven
warm prefixes at 8,192 tokens. Warm p95 fell from 7.26 to 3.62 s,
and cold 2K/8K/16K first-token p95s each moved less than 1%.
Client p95 time per token went from
104.65 to 105.83 ms. All 23 fixture checks passed; one cold 8K
reply hash changed.

With two-turn warm priority, the late return in the 96-second run
took 0.46 s instead of 3.73 s. The trace shows exactly two
overtakes, of 512 and 256 remaining tokens, before the cold
request resumed. Four warm prefixes were fully retained in
both arms. Cold 16K p95 rose from 11.37 to 11.77 s, and client
p95 time per token stayed near 104 ms. All 12 fixture checks
passed; the cold 16K reply hash changed. Both policies sampled
20,678 MiB.

On the full development replay, adding priority to exclusive
reclaim cut warm p95 from 3.62 to 0.42 s. All 23 reply hashes,
stop reasons and cache counts matched, including all seven
full warm hits. Cold 16K p95 rose from 11.66 to 11.94 s.
Client p95 time per output token increased from 105.83 to
108.29 ms; nine rather than ten requests met their individual
latency limits. Neither run passed the mixed gate.

An independently generated 96-second held-out control exposed
heavier pressure. Cold requests used the available idle pages
and three warm returns reused 5,120, zero and 8,192 tokens.
Priority only applies to the last of these. The first candidate
load missed its 45 C startup requirement before allocating a
GPU context. The identical retry lowered first-token time for
the full hit from 0.76 to 0.46 s with two overtakes. It could
not help the partial or zero hits: warm p95 went from 8.41 to
9.00 s and only three of 12 requests met their individual
latency limits in either arm. Both completed 12/12, with the
same cache counts and stop reasons. One cold 8K reply hash
changed. Keep the scheduling change experimental.

Receipts: `exl3-kv-event-card1-96s-traced/`,
`exl3-kv-reclaim-card0-full-exclusive-traced/`,
`exl3-kv-reclaim-card1-first96-exclusive-traced/` and
`exl3-kv-warm-first-card1-first96-priority-traced/` and
`exl3-kv-warm-first-card0-full-priority-traced/`. Held-out
receipts: `exl3-kv-warm-heldout-card1-seed77143-control/` and
`exl3-kv-warm-first-card1-seed77143-retry-traced/`. All are unscored.

The 88-second return on the short development replay had an
8,192-token hit in both arms. Queue and prefill forwards account
for 0.41 s of the control's 3.73 s to first output, leaving 3.31 s
outside those counters. With priority, those same counters account
for 0.45 s of 0.46 s. The engine and Rust replay now measure time
from admission to the first prefill forward and the gaps between
its prefill forwards. Older receipts report these fields as
unavailable. The isolated repeat is built; it has no live results.

On held-out seed 77143, the first two cold 16K requests and the
next cold 8K request together reserved 65 + 65 + 33 physical pages
at epoch 115. With 192 pages in the pool, only 29 could hold idle
prefixes, fewer than the 32 for one full warm prefix. This bound
holds for that set of live reservations regardless of trim order.
Later, another cold admission had to reclaim nine idle pages;
the surviving primer was the only idle tail in that trace.
Waiting for the first cold request to finish would have delayed
the earlier 8K admission by roughly 13 s on the recorded timeline,
past its 8 s first-token limit. Changing idle eviction alone
cannot keep both full primers under that overlap. The server now
reports the live, idle-cached and free page counts from one
scheduler turn, and the scheduler uses the live count for its
capacity check. No new GPU timings. The calculation is in
`kv-page-pressure-audit-77143.json`.

### Single-request resident EXL3 dot

The layer-0 operator compares C1 resident weights against the
packed C1 kernel, using identical FP32 reduction order. All
6,266,880 FP32 partial sums and 119,808 output halves match.
Bracketed gate/up/down kernel medians fell from
0.445/0.364/0.365 ms to 0.125/0.122/0.128 ms. This only
measures the three projections and does not include serving.
The full-model bracket holds the existing cache and prefill
routes fixed, enabling resident dot only in C1 decode. Both
45 C controls agreed with all 132 greedy choices and stopping
positions. Median decode was 18.96/18.91 tok/s in the controls
and 20.53 tok/s with resident C1, an 8.3-8.6% gain against
0.23% control drift. All arms sampled under 20,679 MiB.
The independent layer-15 operator matched a further 6,266,880
FP32 partial sums and 119,808 output halves. Its three
projection medians fell from 0.358-0.359 to 0.121-0.127 ms.
The cooled A-B-B-A confirmation used five short waves for each
of code and prose, a separate pair of 192-step requests, and an
8K prefill check. Both pairs matched all 712 choices and stopping
positions. Short decode rose 8.50%/8.77% against 0.22% control
drift, and the holdout rose 8.09%/8.88%. Prefill stayed within
0.25%. All four loads sampled 20,676 MiB peak. These are unscored.
Receipts: `exl3-dense-c1/`, `exl3-dense-c1-short-card0-c1/` and
`exl3-dense-c1-confirm-card0-c1/`.

### Releasing packed copies of resident weights

The `drop-fixed` trial reconstructs the same 18 matrices,
synchronizes their final read, and frees the packed tensors
and scales. The 274-batch 16K replay matched all 448 logit rows
bit for bit and used the resident prefill route in the same
74 batches. Sampled peak dropped from 20,678 to 19,910 MiB
while keeping the 49,152-token KV allocation. The wall-time
changes in this single replay are diagnostic only.

The separate `drop-fill` trial charges the net bytes after packed
copies are released. It loaded 24 resident matrices rather than
18 at the same 20,678 MiB sampled peak. The frozen schedule still
matched all 448 logit rows and 74 prefill activations. The C1
boundary bracket, including a 2,049-token prompt ending in one
prefill row, matched all 132 choices and stopping positions. The
C4 bracket used three complete four-request waves and matched all
384 choices and stopping positions. Both kept the 49,152-token pool.

| Internal trace | Keep packed copies | Release packed copies and refill | Gain vs both controls |
| --- | ---: | ---: | ---: |
| C1 boundary decode | 20.43-20.61 tok/s | 21.08 tok/s | 2.30-3.21% |
| C4 per-request decode | 15.00-15.05 tok/s | 15.36 tok/s | 2.02-2.36% |

The first C4 launch had an incomplete final group and produced no
comparison. The first feature run shut down when a training job took
the card. The retry on CMP 0 cancelled an active resident mixed
prefill, drained the two decoders, and returned the exact answer
from an uncached retry. It also passed 32,704-token retrieval, the
four-slot wave and a native tool call, and shut down at 20,678 MiB
sampled peak. The timing results remain unscored and the path stays
experimental.
Receipts: `exl3-dense-retire-fixed/`, `exl3-dense-retire-short-card1-c1/`,
`exl3-dense-retire-bracket-card0-retry-c4/` and
`exl3-dense-retire-features-card0/`.

The C2 mixed HTTP bracket reused the same runner and 3,072 MiB net
budget. All nine matched replies, stopping decisions and cache counts
agreed with both controls. Each load executed 96 mixed turns with two
decoders, and all cold 8K arrivals had zero reused tokens. Median cold
8K first-token times were 4.906/4.902 s for the controls and 4.783 s
for the 24-matrix candidate, a gain of 2.4-2.5%. Median wave p95
client time per output token was 90.27/90.19 -> 88.46 ms, and median
wave p95 observed stream gap was 164.39/164.01 -> 161.50 ms. All
arms sampled 20,678 MiB. The screen remains unscored; client TPOT
still exceeds the 80 ms mixed qualification limit.
Receipts: `exl3-dense-retire-http/code-first/`.

### More net residency under the memory cap

Both arms dropped packed copies. The only change was the net budget:
3,072 MiB kept 24 matrices and 4,096 MiB kept 32. The cooled A-B-A
replay of a captured 16K workload matched all 448 logit rows across
274 batches. All three loads used resident weights on the same 74
prefill batches. Peak rose from 20,678 to 21,670 MiB against the
22,528 MiB limit, with the same four slots and 49,152 FP16 KV tokens.

| Fixed batch | 24 matrices, control medians | 32 matrices | Change vs controls |
| --- | ---: | ---: | ---: |
| Decode only (200) | 54.24 / 54.44 ms | 52.33 ms | 3.5-3.9% faster |
| Prefill with two decoders (64) | 166.16 / 167.12 ms | 164.85 ms | 0.8-1.4% faster |
| Prefill only (2) | 303.24 / 304.46 ms | 306.30 ms | 0.6-1.0% slower |

This is a decode lead; the mixed improvement is below 2%. The run
is unscored. Receipt: `exl3-dense-budget-fixed/card0-16k/`.

The independent short C1 and C4 brackets matched every greedy choice
and stopping point (200 and 384 choices per candidate). With 32
resident matrices, short C1 code/prose moved from 21.19/21.20 to
22.00 tok/s, up 3.8% against at most 0.1% control drift. C4 moved
from 15.39/15.36 to 15.87 tok/s per request, up 3.1-3.4% against
0.23% drift. Computed prefill remained within 1.1%, including the
cold 8K C1 case. The 32-matrix runs sampled at most 21,670 MiB.
These are peer-present screens; the candidate has one load per
width. Receipts: `exl3-dense-budget-short-card1-c1/` and
`exl3-dense-budget-short-card0-c4/`.

The C1 A-B-B-A confirmation used five short waves for each of code
and prose, two independent 192-step traces and a cold 8K check. Both
pairs matched all 712 choices and stopping positions. Short decode
gained 3.37%/3.93%, and the 192-step holdout gained 4.06%/4.35%.
Computed prefill stayed within 1.3%; control drift was under 0.5%
for decode. These loads sampled 20,676 versus 21,668 MiB with other
GPUs active. Receipt: `exl3-dense-budget-confirm-card1-c1/`.

The packaged residency option matched the prototype on CMP 0 at
all three budgets: 132 greedy choices per budget with one request
and 768 per budget with four. Within each pair, both builds also
sampled the same peak VRAM. With four requests, peak was
17,606 / 20,678 / 21,670 MiB at 0 / 3,072 / 4,096 MiB,
respectively. These checks establish prototype-to-product parity on
the traced shapes. They do not qualify throughput or change the
default. Receipts: `exl3-resident-product-parity/cmp0-c65a357d-c1/`
and `exl3-resident-product-parity/cmp0-c65a357d-c4/`.

The packaged C4 speed check then compared 24 and 32 resident
matrices in four cooled loads on CMP 0. Each arm started at
45 C with a 250 W limit; peaks were 20,678 and 21,670 MiB.
All 2,816 greedy choices matched between the paired arms.

| C4 fixed trace, median per request | 3 GiB, A1 / A2 | 4 GiB, B1 / B2 | Paired gain |
| --- | ---: | ---: | ---: |
| Short decode | 15.37 / 15.31 tok/s | 15.81 / 15.78 tok/s | 2.87% / 3.06% |
| Held-out decode | 15.23 / 15.21 tok/s | 15.72 / 15.71 tok/s | 3.22% / 3.25% |

Decode control drift was at most 0.35%; computed prefill was
within 1.2%. This is an unscored fixed-shape check with peer
GPUs active. It does not establish a mixed-load or comparator
win. Receipt: `cmp0-f8402bce-resident-confirm-c4/`.

At 4 GiB, the packaged server passed the lifecycle check on
CMP 0. Cancelling prefill during a three-request batch let both
decoders finish and left no active or queued work. An uncached 8K retry returned
the expected answer. The server also passed 32,704-token retrieval,
the four-slot wave and a native tool call. A clean reload returned
the same 8K answer from a cold cache and shut down cleanly.
Peak was 21,670 MiB before reload and 21,668 MiB after reload,
both at 250 W. This was a feature check with peer GPUs active.
Receipt: `cmp0-e3e96bb1-resident-features/`.

The forward port at `555263a` also passed the full lifecycle
check at 4 GiB, after matching all 900 checked C1/C4 greedy
choices against the prototype. The two decoders finished after
the mixed prefill disconnect, the six feature requests passed,
and both the retry and reload returned HARBOR with no cached
tokens. Sampled peaks were again 21,670 / 21,668 MiB at 250 W.
The option remains off by default on the private branch.
Receipt: `cmp0-d8d56150-resident-integration-features/`.

### cuBLAS algorithm for the EXL3 down projection

A Rust diagnostic called the CUDA 13.1 cuBLASLt heuristic for actual
EXL3 gate and down weights at 258 rows, the shape of a 256-token
prefill with two decoders. It kept FP16 operands and outputs, FP32
compute and the same matrix layout. At layers 0 and 15, four choices
per projection matched all FP16 output bits on three synthetic input
seeds. The gate choices had no repeatable improvement. Split-K choices
changed output bits and are excluded.

For the down projection, algorithm 6, tile 24, one K partition and
zero extra workspace matched all 7,925,760 checked values across the
two cards. The faster of the two control medians was 0.510/0.506 ms;
the candidate took 0.410/0.406 ms, about 20% less in both cases. An
alternate exact tile was slightly slower. As this only measures one
projection, the full replay enabled the choice only for the
two-decoder/256-prefill shape. The cooled A-B-A loads matched all
448 logit rows across 274 batches. Only the 64 eligible candidate
batches activated, all at the same 20,678 MiB peak. Their median
time was 165.67/167.00 -> 163.84 ms, 1.1-1.9% lower. The two
pure prefill batches never used the route, so their variation is
not evidence for it. Skip the live test: the mixed gain fell below
2% against both controls. No serving setting has changed.
Receipts: `exl3-lt-trial/` and `exl3-lt-route-fixed/card0-16k/`.

The async packed-weight staging and down projection ran alone
and together between two controls on CMP 0. Both changes ran only
with a 256-token prefill and two decoders on the same 24-matrix,
49,152-token recipe. All 448 logit rows matched across 274 batches.

| Median forward time, 64 eligible batches | A1 | Staging | Down | Both | A2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed C2 | 167.120 ms | 166.194 ms | 164.840 ms | 163.685 ms | 167.512 ms |

The stack reduced median time by 2.06-2.28% versus controls
and 0.70% versus down alone. It beat both controls in all 64
matched batches and down alone in 60. All five arms sampled
20,678 MiB. Neither change ran in the two pure prefill batches.
Keep this as an unscored lead and compare the stack against the
16K wide attention path on the same capture. Receipt:
`exl3-mixed-kernel-stack/cmp0-524ad78f/`.

### Wider attention through 16K history

The same EXL3 attention worklist ran with an 8,192-token history
limit in both controls and 16,384 in the candidate. It used tile 16
for the two decoder rows and tile 64 for the 256 prefill rows. The
32 newly routed batches fell from 184.97/186.07 to 159.77 ms, a
13.6-14.1% reduction. The 32 batches through 8K and decode-only
batches stayed within 0.7%. All arms sampled 20,678 MiB with the
same four slots and 49,152 FP16 KV tokens.

All 448 selected greedy IDs agreed across the fixed replay. The
logit fingerprints differed for 192 scored rows, all in the 16K
request; both concurrently decoding requests stayed bit exact.
Checked CPU tests cover the 8K and 16K boundaries and page writes.
This supports a held-out live screen, with no change to defaults.
Unscored receipt: `exl3-wide-history-fixed/card0-16k/`.

Auditing the same fixed replay also matched every runner-up ID. On
the 16K request, the largest relative gap narrowing occurred at
output 34 (0.05296 to 0.01655). The closest changed row was output 84
(0.00854 to 0.00980), where the gap widened. Both controls are bit
exact. The short live fixture's eight-token cap cannot exercise
those later positions; a separate 96-token development replay
covers them without rerunning all 192 steps. This observation is
about the recorded top scores, not a bound on every logit.
Receipt: `exl3-wide-history-margin-audit/`.

The live screen now counts wide attention separately when a
history exceeds 8,192 tokens. The archived fixed replay's
32/64/32 wide batches split into 0/32/0 above that boundary.
The live report requires the extension to run in each candidate
wave, no extension in the controls, exact replies and stop
reasons, and zero cold 16K prefix reuse. The launcher checks
the GPU lease and matched power throughout.

The first live control reused 1,792 tokens from a preceding prose
request and stopped before loading the candidate. Changing one
synthetic system nonce in each 16K prompt kept the rendered
lengths and reduced the maximum shared prefix to five tokens.
The retry ran three waves per load. Every 16K request reported
zero cached tokens, and all nine matched replies, token counts
and stop reasons agreed across the three loads.

| Live measurement | 8K guard, A1 / A2 | 16K guard, B1 |
| --- | ---: | ---: |
| Median cold 16K first token | 10.503 / 10.499 s | 9.673 s |
| Median wave p95 client time per token | 117.54 / 117.95 ms | 111.03 ms |
| Median wave p95 visible stream gap | 199.89 / 199.72 ms | 166.48 ms |
| Median wave mean forward time, prefill with two decoders | 163.19 / 163.76 ms | 150.07 ms |
| Added wide batches per wave | 0 / 0 | 32 |

Both controls put the first-token gain at 7.9%. All loads sampled
20,678 MiB on CMP 0 at the same 250 W limit. Other GPUs were active,
there was one candidate load, and client time per token still
exceeded the 80 ms target. Keep this as an unscored lead and leave
the defaults unchanged. Receipts: `exl3-wide-history-live-v4/code-first/`
and `exl3-wide-history-cold-retry/`.

The longer development fixture returned 96 tokens in every arm,
covering both near-tie positions. All three replies, stop reasons
and token counts matched both controls. The above-8K path ran
0/32/0 times with no cold reuse. The 16K first token arrived at
10.439/10.489 s in the controls and 9.614 s in the candidate.
All three loads sampled 20,678 MiB at 250 W. This is an unscored
development check. The first attempt's launcher looked for the
wrong fixture filename after its valid control; the retry fixed
receipt collection and kept the fixture and engine unchanged.
Receipts: `exl3-wide-history-near-tie-v2/code-first/` and
`exl3-wide-history-near-tie-v3/code-first/`.

Adding async reconstruction staging and cuBLASLt down to 16K
wide attention matched all 448 checked logit rows across the
same 274 fixed batches. The first control also matched the archived
wide-only run. All 64 eligible batches used wide attention in every
arm and both projection changes in the candidate. Each load peaked
at 20,678 MiB at 250 W.

| Median forward time | Wide only, A1 / A2 | Wide plus prefill stack | Reduction vs A1 / A2 |
| --- | ---: | ---: | ---: |
| Through 8K history, 32 mixed C2 batches | 139.352 / 139.880 ms | 135.417 ms | 2.82% / 3.19% |
| Over 8K through 16K, 32 mixed C2 batches | 159.612 / 159.567 ms | 154.857 ms | 2.98% / 2.95% |

The stack beat both controls in all 64 eligible batches. Control
drift was at most 0.38%; decode and mixed C1 varied by less than
0.4%. Neither projection change ran in pure prefill.
Receipt: `exl3-wide-kernel-stack/cmp0-d8d56150/`.

A held-out live A-B-A then ran three waves per load. Every wave
had 64 wide batches and 32 above 8K, with both projection changes
active in all 64 candidate batches and none in the controls. All
27 requests completed. The nine matched replies, stop reasons, and
token counts were exact across loads, with zero cold prefix reuse.

| Median across three live waves | Wide only, A1 / A2 | Wide plus prefill stack | Reduction vs A1 / A2 |
| --- | ---: | ---: | ---: |
| Cold 16K first token | 9.705 / 9.658 s | 9.378 s | 3.36% / 2.90% |
| Mean forward time with two decoders and prefill | 150.50 / 150.69 ms | 146.29 ms | 2.80% / 2.92% |
| Wave p95 client time per output token | 111.30 / 111.45 ms | 109.24 ms | 1.86% / 1.99% |
| Wave p95 visible stream gap | 167.63 / 167.12 ms | 162.71 ms | 2.93% / 2.64% |

All loads sampled 20,678 MiB at 250 W. This is an unscored TTFT
lead with peer GPUs active and one candidate load. Client TPOT
still misses the 80 ms target. Recalculating the fixed-overlap
budget with the faster kernels still requires about 20% less
mixed time, or pure C2 turns of at most 49.21 ms instead of 63.07
ms, to meet both 80 ms mean during prefill and the 16 s deadline.
This model does not predict client p95. Profile the remaining
kernel costs before trying cadence alone.
Receipts: `exl3-wide-kernel-stack-live/cmp0-075cc4dd/` and
`prefill-budget-wide-stack/screen.json`.

The instrumented replay of this stack matched all 448 archived
logit rows. Nsight recorded 32 mixed turns in each history band
and 17 pure two-request decode turns. All values below are mean
GPU times per turn. Kernel times are sums within each category.

| Phase | Projected time | GEMM and reductions | Reconstruction | Paged attention | MLP dot |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed C2 through 8K | 137.02 ms | 65.27 ms | 48.54 ms | 12.80 ms | -- |
| Mixed C2 over 8K | 157.18 ms | 64.96 ms | 48.30 ms | 33.54 ms | -- |
| Pure C2 decode | 65.80 ms | 5.85 ms | 11.48 ms | 4.83 ms | 39.23 ms |

GEMM and reconstruction remain the largest mixed costs. Most of
the added cost above 8K is attention. The first pure C2 target is
the packed MLP dot kernel, which used 35.28 ms by itself. Use the
profile to choose the next operator probe; these instrumented and
peer-present times are unscored. Peak sampled 20,706 MiB.
Receipt: `exl3-wide-stack-profile/cmp0-075cc4dd/final-review.json`.

An offline audit of the same trace matched all 40 layers in each
of the 64 mixed turns. The two largest GEMMs were gate and up:
32.53 ms combined through 8K and 32.37 ms above 8K. Reconstructing
their weights took another 24.43/24.30 ms. The down projection
used its existing cuBLASLt route and took 17.61/17.53 ms in GEMM.
This directs the next operator comparison at joining gate and up
without changing their output. Receipt: `exl3-wide-stack-projection-audit/`.

Two layer-0 operator screens followed the profile:

| Change | Correctness | Timing against both controls |
| --- | --- | --- |
| Stage FP32 activations in the retired packed scratch, pure C2 | All 12,533,760 FP32 partials and 239,616 FP16 outputs matched | 0.53-0.65% faster against each projection's faster control |
| Join the 258-row gate and up GEMMs | All 26,947,584 FP16 outputs matched | 0.888 ms vs 0.859/0.871 ms, 1.95-3.48% slower |

The activation variant used the same registers and shared memory
with no spills. The joined timing excluded weight packing,
reconstruction, and gated activation. Neither cleared the
operator screen. Keep the existing kernels. Unscored receipts:
`exl3-activation-stage/cmp0-fecfafa2-layer0-c2/` and
`exl3-gate-up-concat/cmp0-fecfafa2-layer0/`.

In all 17 pure C2 turns of the archived profile, rebuilding Q and
O weights took 9.15 ms per turn. A Q or O FP16 matrix needs 50 MiB
with its packed copy retained for single-row decode. An extra GiB
could hold 20 such matrices, avoiding an estimated 2.29 ms of
reconstruction per turn. This estimate does not include the cost
of giving up the extra MLP residents at a fixed budget. Compare
the two selections at 4 GiB with exact outputs before serving.
Receipt: `exl3-pure-c2-projection-audit/`.
