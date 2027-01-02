# AmpWeave 0.2.2 qualification

## Multi-image chat

Executable SHA-256: `e3fe5c9d2d0deb72b890b2356494640514a74919ffd18a37f1df34e23d3203b5`.

On one 48 GiB SM80 GPU, Qwen4 35B A3B EXL3 K8 received a synthetic red
3840x2160 image, an assistant acknowledgment and a blue 7680x4320 image.
The final question asked for both colors in order. Chat Completions and
Responses returned HTTP 400 (vision patch budget) on 0.2.1 before projection.
The 0.2.2 CUDA vision run returned **red, blue** on both APIs. Each prompt
had 24,550 tokens, including 8,160 and 16,320 image positions. A separate
Responses request with a noisy blue image used 99,596,900 bytes of JSON
and returned both colors correctly. These are direct engine tests. They
do not measure a proxy's upload limits, OCR accuracy or CPU vision latency.

The new engine sizes the full prompt before projection and retires deferred
CUDA scratch before testing whether the next image fits. It still charges live
embeddings and respects the operator's memory reserve. The CUDA vision run
had one slot and 346,368 KV positions. The control used CPU vision; its
rejection occurs in the shared prompt builder before either encoder runs.

### Processor and scheduler tests

The opt-in display test decoded 3840x2160, 7680x4320 and 8192x4320 PNGs
using all five chat preprocessing paths: Qwen-compatible (also used by
MiMo), GLM, Inkling, DeepSeek 1214 and Mistral Nano. That test uses
synthetic processor settings. A model can scale down the full frame.
The test checks valid patch layouts, not the output quality of every
checkpoint. Run it without model weights:

```sh
cargo test --release --locked -p ampweave --lib display_screenshots_decode_on_every_chat_processor -- --ignored --nocapture
```

The default tests cover nine full-HD screenshots (18,360 image positions),
exact context boundaries, row separators, malformed images, cache isolation,
cancellation and retained branches in shared-page and private-history decoders.
A Mistral HTTP fixture verifies a hit for the repeated image and misses for
changed bytes or a new cache scope. No snapshot or restore quota was raised.

### CPU projection and cache checks

With the same model on the same card, the normal CPU vision configuration
retained two active slots and 692,736 KV positions. Two smaller color images
(256x256 and 320x256) used two CPU projections on the first call, two cache
hits on replay and two new projections after a scope change. The three
answers preserved color order. End-to-end times were 3.90, 0.26 and 4.07 s.
These individual timings do not establish a speedup for cold 8K processing.

Two overlapping conversations recovered their own labels over three turns.
After a competing history grew through five turns, a 24,753-token return
restored 24,576 positions, an edit restored 20,480, and a different scope
restored none. Tool call/result, reasoning replay, streaming and non-streaming
JSON, and greedy and seeded draft parity also passed. The high-resolution
generation test used CUDA vision; the other processor families were checked
with synthetic input tests, not a new full hardware matrix.

## Historical 0.2.1 qualification

## Qwen4 cache replay

Executable SHA-256: `98a1e39cd3b0851a80a8ef4ed9d4004f95763e15974c6151f7affcdd52ffb3c6`.

The first replay used one 48 GiB SM80 GPU with Qwen4 35B A3B EXL3 K8,
CPU vision, Q8 KV, MTP and lookup enabled. The control and candidate ran
one at a time on the same 110 W device. Both reported 692,736 shared KV
tokens and two active slots. The measured interval runs from HTTP submission
to the first nonempty generated delta, excluding initial role announcements.
The first table compares individual synthetic requests, not percentiles.

| Request | Input | 0.2.0 cached | 0.2.1 cached | 0.2.0 first output | 0.2.1 first output |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial prompt | 192,049 | 0 | 0 | 162.04 s | 164.46 s |
| Return after a competing conversation | 192,177 | 0 | 192,000 | 176.07 s | 0.40 s |
| Edited return after a third conversation | 192,177 | 0 | 187,904 | 173.46 s | 5.30 s |

The initial prompt placed a verification code at the beginning of a long
log. Each competing conversation grew through five turns, from 17,438
to 35,870 tokens in steps of 4,608. The original conversation then returned
with 128 more tokens. After the third conversation advanced, one token
near the end of the original log changed. The model retrieved the expected
code in each case. With a different cache key the same 192,177-token
prompt restored zero tokens in both versions (176.32 s on the control,
172.69 s on the patch). A second 0.2.0 run after the patch took 166.78 s
for the initial prompt, 176.44 s for the return and 172.49 s for the
edited return, again with no reuse.
The improvement comes from avoiding recomputation; it does not speed up
a genuinely cold prompt.

To reproduce the scheduler interleaving without a GPU, run
`cargo test --locked -p ampweave-core --lib qwen4_exact_hit_protects`.
For the hardware replay use the [refreshed K8 weights](model-recipes.md#reproduce-the-qwen4-benchmarks)
and a dedicated server. Enable CPU vision, MTP depth 2, short MTP depth 3,
mixed drafts, INT8 draft head and experts, prompt lookup depth 64 and
generated lookup. Use temperature 0, seed 1729, no thinking, and independent
stable `prompt_cache_key` values for the three histories. Send full histories
on each Chat Completions call. Read `usage.prompt_tokens_details.cached_tokens`
from the final usage event with `stream_options.include_usage` enabled.
The system does not need a gateway or an explicit session pin for this test.

For a separate context check, a synthetic archive held three distinct labels
near the beginning, middle and end. The first input had 261,974 tokens.
Extending the archive to 523,862 tokens restored 261,888 tokens and took
485.73 seconds to first text while processing the new portion. An immediate
replay restored 523,776 tokens and took 0.29 seconds to first text. All three
responses returned the expected labels in order. This is a retrieval check,
not a general long-context quality score.

### Replaying an image

A 256 by 256 solid red PNG produced the correct answer on both builds.
The full prompt was only 102 tokens, shorter than a decoder page, so
each call reported zero cached prompt tokens. The CPU encoder ran twice
on 0.2.0. On 0.2.1 it ran once and the repeated call used the projection
cache. Changing the cache key caused a new projection. In a separate
red, blue, red sequence, the encoder ran twice, with one hit and three
correct color answers. The real CPU encoder also produced identical
131,072-element embedding buffers on cold and replay paths.

The first and repeated image took 7.72 and 9.23 seconds to first text
on 0.2.0 and 1.95 and 0.14 seconds on 0.2.1. Host CPU load varied between
runs. The counter changes and same-build repeats establish reuse; the
different first-call times do not establish a faster vision tower. The
second stock run took 1.78 and 1.85 seconds for the same two images;
its encoder still ran twice.

The replay checked a function call, its streamed result, and a follow-up
that retained assistant reasoning. Greedy and seeded sampling on the patch
also matched their respective speculation-disabled controls. All tests use
synthetic inputs. A change of worker, cache scope or earlier history can
still cause a miss, as can exhausting the KV pool or both checkpoint quotas.

### Decode controls on 48 GiB

In the three interleaved launches the median single-stream rate across six
counting responses was 46.32, 47.46 and 47.42 tokens/s, in control, patch,
control order. The two-call trials completed 63.19, 63.25 and 63.23
output tokens/s including request overhead. The server reached two active
calls on each launch. The patch also served two independent growing
conversations through three simultaneous rounds with correct per-conversation
answers. Both reused 17,920 tokens on the last round.

As a separate check, the bundled benchmark's counting workload measured
47.43 tokens/s per single decode on 0.2.1 and 47.59 on the final control.
Aggregate two-client decode was 68.06 and 68.47 tokens/s respectively.
These are medians of seven measured runs after warmup. Single decode uses
the server's decode duration; aggregate decode starts at first visible
output and ends when both streams finish. A separate prompt-copy test
showed more variability with speculative lookup. These measurements do
not establish a change in raw generation speed.

### Four-slot replay on 64 GiB

A second SM80 card ran the executable extracted from the binary archive.
Both builds used a 175 W limit, 1,947,904 shared KV tokens, a 1,048,576-token
per-request cap and four active slots. To test both checkpoint quotas, each
competing conversation advanced through seven turns. The original prompt
contained 24,625 tokens. On the 24,753-token return the control restored
zero tokens (14.67 s to first text); 0.2.1 restored 24,576 (0.20 s).
After an edit, the control again restored zero (14.75 s); 0.2.1 restored
20,480 (2.77 s). The second stock control took 14.71 and 14.82 s for
the two returns, with no reuse. Changing the key restored zero on
the patched server.

Four simultaneous conversations returned their respective labels correctly
over three rounds, with prefix reuse on both follow-ups. The packaged
checker passed streaming and non-streaming JSON object and schema checks
and greedy draft parity. The first control and patched engine measured
52.81 and 52.17 tokens/s solo and 126.89 and 125.38 tokens/s at width four,
respectively, using the same seven-run decode method as on the 48 GiB card.
The final control measured 52.79 and 126.88 tokens/s. All three launches
retained the same KV capacity and reached four simultaneous requests.

## Historical 0.2.0 qualification

The remaining tables and checks below describe 0.2.0. They were not
rerun as a full hardware matrix for this Qwen4 patch.

**Release evidence.** 33 launch configurations, including 28 for chat,
with 1,142 checks in the main runs. Repeats with different served
names use the same weights and flags. The row count does not equal the
number of distinct models. The hardware
was Linux x86-64, NVIDIA SM80 and CUDA 13.1. Compiled targets beyond SM80
have not been qualified by these runs.

Executable SHA-256: `eeb352cc2bedf71845be9f692b77ba183f920e18c6a6cde927f6a30b9840c534`.

The separate opt-in CUDA test inventory has **65 of
65 available checks passing**. It includes CPU controls,
kernel comparisons and checkpoint-dependent tests. Another
9 checks require unavailable checkpoint variants.
Those checks are excluded from the pass count.

## Matched performance

All rates are tokens per second. Each cell gives the median +/- median
absolute deviation of five timed repetitions after warmup. Prompt lengths
are actual server counts. Driver: 615.71.09. The two version runs use identical prompts, seed,
checkpoint, cache flags, card placement and driver for a given workload.
These comparisons use the older release's settings; the automatic pool
measurements below were collected separately. The inputs are synthetic
retrieval and counting tasks, not a sample of production traffic.

| Workload | 4K prefill | 16K prefill | Single decode | Clients | Aggregate decode | Aggregate / client |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen4 K8 / 48 GiB | 2,158.1 +/- 1.6 | 2,111.4 +/- 5.2 | 52.90 +/- 0.01 | 2 | 77.30 +/- 0.01 | 38.65 +/- 0.01 |
| Qwen4 K8 / 64 GiB | 1,688.9 +/- 0.4 | 1,636.7 +/- 1.1 | 52.16 +/- 0.01 | 4 | 125.58 +/- 0.06 | 31.39 +/- 0.02 |
| Nano / FP16 | 1,091.5 +/- 2.5 | 1,055.1 +/- 3.7 | 56.03 +/- 0.19 | 3 | 52.94 +/- 0.11 | 17.65 +/- 0.04 |
| Nano / FP8 KV | 1,011.9 +/- 1.8 | 969.0 +/- 2.7 | 56.22 +/- 0.15 | 4 | 52.60 +/- 0.03 | 13.15 +/- 0.01 |
| DeepSeek / FITQ | 361.0 +/- 1.8 | 339.6 +/- 3.3 | 72.58 +/- 0.97 | 1 | - | - |
| DeepSeek / EXL3 2.5 | 887.4 +/- 8.8 | 886.9 +/- 4.5 | 47.57 +/- 0.88 | 3 | 97.65 +/- 0.37 | 32.55 +/- 0.12 |

The single-stream rate divides output tokens after the first by server
decode time. Aggregate decode divides all post-first tokens by the interval
from the first visible token in the group to completion of the last stream.
Aggregate / client is that rate divided by width, not an individual
service guarantee. A dash means no concurrent result was collected.

| Workload | TTFT (ms) | Mean ITL (ms) | Server queue (ms) |
| --- | --- | --- | --- |
| Qwen4 K8 / 48 GiB | 97.06 +/- 0.10 | 18.92 +/- 0.00 | 0.054 +/- 0.006 |
| Qwen4 K8 / 64 GiB | 106.52 +/- 0.18 | 19.16 +/- 0.00 | 0.019 +/- 0.004 |
| Nano / FP16 | 103.76 +/- 1.57 | 17.80 +/- 0.07 | 0.021 +/- 0.003 |
| Nano / FP8 KV | 100.12 +/- 0.43 | 17.75 +/- 0.02 | 0.021 +/- 0.002 |
| DeepSeek / FITQ | 188.91 +/- 7.34 | 14.29 +/- 0.09 | 0.053 +/- 0.001 |
| DeepSeek / EXL3 2.5 | 182.75 +/- 6.46 | 21.56 +/- 0.18 | 0.051 +/- 0.006 |

TTFT measures wall time from submission to first visible content. Mean
inter-token latency divides the remaining stream time by the remaining
output token count. Queue time comes from the server's single-stream
timing record. For batched emissions, mean ITL is not a measure of jitter.

| Workload | Power limit per card (W) | 4K inputs | 16K inputs | Start upper bound (s) |
| --- | --- | --- | --- | --- |
| Qwen4 K8 / 48 GiB | 175 | 4,077-4,078 | 16,577-16,578 | 136.7 |
| Qwen4 K8 / 64 GiB | 200 | 4,077-4,078 | 16,577-16,578 | 116.9 |
| Nano / FP16 | 200 | 4,097-4,099 | 16,373-16,375 | 386.3 |
| Nano / FP8 KV | 200 | 4,097-4,099 | 16,373-16,375 | 217.5 |
| DeepSeek / FITQ | 175 / 200 / 200 | 4,098-4,100 | 16,356-16,358 | 463.2 |
| DeepSeek / EXL3 2.5 | 175 / 200 / 200 | 4,098-4,100 | 16,356-16,358 | 382.2 |

The same command-line floor can yield different physical pools. These are
the actual positions and active limits from the paired benchmark servers.

| Workload | 0.1.1 KV | 0.2.0 KV | 0.1.1 slots | 0.2.0 slots |
| --- | --- | --- | --- | --- |
| Qwen4 K8 / 48 GiB | 704,768 | 704,768 | 2 | 2 |
| Qwen4 K8 / 64 GiB | 1,960,192 | 1,960,192 | 4 | 4 |
| Nano / FP16 | 1,339,904 | 1,339,904 | 3 | 3 |
| Nano / FP8 KV | 2,229,760 | 2,229,760 | 5 | 5 |
| DeepSeek / FITQ | 524,288 | 928,256 | 1 | 1 |
| DeepSeek / EXL3 2.5 | 1,572,864 | 4,538,368 | 3 | 3 |

### Reproducing the short workloads

Use the matching load flags from the deployment recipes. For the paired
run, omit the optional slot thresholds, start each server on an idle GPU
allocation, and select the benchmark client count from the rate table.
Use the public benchmark script from 0.2.0 against both versions:

```sh
python3 -B tools/ampweave/benchmark_release.py --url http://127.0.0.1:8000 \
  --model "$MODEL" --width "$CLIENTS" --repeats 5
```

- Qwen4: use the [refreshed K8 draft](model-recipes.md#reproduce-the-qwen4-benchmarks),
  CPU vision and a 262,144-position floor. Set the active limit to two
  on 48 GiB and four on 64 GiB. The quick start uses the original draft.
- Nano: MTP, a 500,000-token request cap, no image encoder or automatic
  reserve, and fixed pools of 1,339,904 (FP16, three slots) or 2,229,760
  (FP8 KV, five slots). The FP8 short batch uses four clients.
- DeepSeek EXL3 2.5: three slots and a 1,572,864-token floor, 256-row
  idle and mixed chunks, 256 MiB workspace, pipelined prefill and
  sampled DSpark5. Omit vision in the paired run.
- FITQ: one active slot, a 524,288-position floor, 128-row idle and mixed
  chunks, 1,536 MiB workspace and a 500,000-position automatic slot
  budget. Use DSpark5 and its sampled verifier with the dense draft
  companion, without image input. The actual pool is measured at startup.
  The separate multi-slot serving run uses different workspace settings.

### Comparison with 0.1.1

Each pair is **0.1.1 / 0.2.0 (change)**. Positive throughput changes and
negative latency changes are favorable. Small differences can reflect
run-to-run variation. Compare within each row.

| Workload | 4K prefill | 16K prefill | Single decode | Aggregate decode | TTFT (ms) | Mean ITL (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen4 K8 / 48 GiB | 2,133.6 / 2,158.1 (+1.1%) | 2,105.3 / 2,111.4 (+0.3%) | 52.8 / 52.9 (+0.3%) | 77.0 / 77.3 (+0.4%) | 101.3 / 97.1 (-4.2%) | 19.0 / 18.9 (-0.3%) |
| Qwen4 K8 / 64 GiB | 1,685.1 / 1,688.9 (+0.2%) | 1,637.2 / 1,636.7 (-0.0%) | 52.1 / 52.2 (+0.1%) | 125.1 / 125.6 (+0.4%) | 119.8 / 106.5 (-11.1%) | 19.2 / 19.2 (-0.1%) |
| Nano / FP16 | 1,089.5 / 1,091.5 (+0.2%) | 1,052.6 / 1,055.1 (+0.2%) | 56.5 / 56.0 (-0.8%) | 53.3 / 52.9 (-0.8%) | 101.1 / 103.8 (+2.6%) | 17.9 / 17.8 (-0.3%) |
| Nano / FP8 KV | 1,014.6 / 1,011.9 (-0.3%) | 967.2 / 969.0 (+0.2%) | 52.0 / 56.2 (+8.2%) | 50.4 / 52.6 (+4.4%) | 116.7 / 100.1 (-14.2%) | 18.2 / 17.7 (-2.3%) |
| DeepSeek / FITQ | 359.4 / 361.0 (+0.5%) | 347.0 / 339.6 (-2.1%) | 68.2 / 72.6 (+6.4%) | - | 190.0 / 188.9 (-0.6%) | 14.0 / 14.3 (+1.9%) |
| DeepSeek / EXL3 2.5 | 874.0 / 887.4 (+1.5%) | 836.8 / 886.9 (+6.0%) | 44.0 / 47.6 (+8.1%) | 95.2 / 97.7 (+2.6%) | 182.7 / 182.7 (+0.0%) | 21.4 / 21.6 (+0.9%) |


### FITQ at equal capacity

Identical automatic sizing arguments can produce different allocations
across releases. We repeated the single-client FITQ comparison with both
versions fixed at 524,288 shared KV positions, leaving the prompt lengths,
cards, power limits, DSpark5 and workspace unchanged. The table shows five
new runs per version. The two comparisons measure different pool policies;
neither isolates the cost of a specific kernel.

| Fixed FITQ pool | 0.1.1 | 0.2.0 | Change |
| --- | --- | --- | --- |
| 4K prefill (tok/s) | 347.13 +/- 1.09 | 357.60 +/- 1.61 | +3.0% |
| 16K prefill (tok/s) | 324.64 +/- 3.84 | 339.78 +/- 4.18 | +4.7% |
| Decode (tok/s) | 70.74 +/- 2.10 | 71.41 +/- 0.76 | +0.9% |
| Time to first token (ms) | 177.33 +/- 3.42 | 195.51 +/- 9.30 | +10.3% |


First-token latency on this fixed pool crossed the 10% review threshold.
A fresh server with the same executable, hardware, warmup and five streamed
prompts measured 189.36 +/- 0.55 ms
(+6.8% vs 0.1.1). The table retains the first run.

### Speculation during the benchmark

Counters include warmup, calibration, counting, streaming and retrieval.
Acceptance depends on prompt and draft depth. It is not a speed multiplier.

| Workload | Proposed | Accepted | Acceptance |
| --- | --- | --- | --- |
| Qwen4 K8 / 48 GiB | 1,123 | 1,123 | 100.0% |
| Qwen4 K8 / 64 GiB | 1,583 | 1,583 | 100.0% |
| Nano / FP16 | 804 | 763 | 94.9% |
| Nano / FP8 KV | 945 | 909 | 96.2% |
| DeepSeek / FITQ | 640 | 581 | 90.8% |
| DeepSeek / EXL3 2.5 | 1,375 | 1,304 | 94.8% |


## FITQ with automatic KV sizing

The [FITQ serving recipe](fitq.md#serving) uses CPU vision and DSpark5
on three 64 GiB cards. With 1,957,120 shared KV positions, the
server admitted 4 active requests. These are five-run
medians and median absolute deviations measured on that server with the
same short text workloads. The one-slot baseline above uses a different
workspace and cache configuration; it is not a comparison of these settings.

| Measurement | Median +/- MAD | Unit |
| --- | --- | --- |
| 4K prefill | 352.85 +/- 2.88 | tokens/s |
| 16K prefill | 343.96 +/- 0.79 | tokens/s |
| Single decode | 70.75 +/- 2.40 | tokens/s |
| Visible TTFT | 175.84 +/- 0.27 | ms |
| Mean inter-token latency | 14.07 +/- 0.18 | ms |
| Server queue | 0.04 +/- 0.00 | ms |
| Aggregate decode (4 clients) | 113.81 +/- 0.04 | tokens/s |
| Aggregate / client | 28.45 +/- 0.01 | tokens/s |

### Optional copy lookup with DSpark5

On a separate one-slot FITQ server, a copy hit supplied three tokens and
a miss could fall back to the five-token neural draft. The counting check
proposed 36 tokens through copy lookup and
10 through DSpark5. The target accepted
44 of 46 in total. The visible
answer matched the target-only control. Separate greedy, seeded sampling,
output-limit and cancellation checks passed on the same worker.
The performance measurements use DSpark5 without copy lookup.


## DFly2-B6 on HY4

The two modes alternate on the same native server using the same greedy
counting request and separate cache namespaces. After a warmup pair, each
mode has five timed runs. Both answers in each pair must match exactly.
The default must accept proposals; the control explicitly disables them.
Numbers are single-request decode tokens/s, median +/- MAD.

| Checkpoint | Target only | DFly2-B6 | Ratio |
| --- | --- | --- | --- |
| HY4 Flash EXL3 4.875 | 30.68 +/- 0.22 | 92.13 +/- 0.06 | 3.00x |
| HY4 Flash EXL3 8.0 | 27.50 +/- 0.10 | 84.61 +/- 1.06 | 3.08x |

## FITQ under continuous prefill

The same 59-token stream finished in **2.15 seconds**
instead of 27.84 seconds. Its post-first-token decode rate
increased 16.5x. While that stream was running, the other
request processed 34.2% fewer prompt tokens per second. The
worker only reserves decode time when an eligible decoder is present.
The first two builds allowed 4 active requests
from 1,969,920 shared KV positions. The last row repeats
the workload on the release binary, with 4 slots and
1,957,120 measured KV positions.

The first two rows isolate the scheduling change within the 0.2.0
release cycle. Neither is 0.1.1. Each trial starts a long uncached
retrieval, waits for prefill to begin, then streams a short counting
request. The long request must still be ingesting tokens when the count
finishes. It is cancelled before the next trial. One warmup and five timed
trials use the same three devices, checkpoints, sampler and capacity flags.

Use a dedicated, idle local server with a minimum of two active slots.
Each trial cancels one background stream. This increments the failed counter.

```sh
python3 -B tools/ampweave/benchmark_overlap.py --port 8000 --model "$MODEL" --repeats 5
```

| Worker | Stream decode (tok/s) | Concurrent prefill (tok/s) | TTFT (ms) | Accepted/proposed |
| --- | --- | --- | --- | --- |
| Before fix | 2.12 +/- 0.01 | 271.24 +/- 1.33 | 488.45 +/- 8.11 | 0/0 |
| With bounded decode turns | 34.96 +/- 0.03 | 178.58 +/- 0.18 | 492.66 +/- 3.68 | 235/250 |
| 0.2.0 release | 34.60 +/- 0.14 | 179.36 +/- 1.43 | 468.06 +/- 13.60 | 235/250 |

Decode measures output after the first visible token. Prefill counts the
other request's computed prompt tokens during the short request, including
its queue and first-token delay. Rates and latency are medians +/- MAD;
draft counts are totals across five runs. This measures contention, not
peak isolated performance or time to finish the long prompt.

## Shared KV and request limits

A request limit covers input plus generated tokens. KV positions are shared
on a replica. Slots bound active requests, not reserved full contexts. The
largest retrieval is a completed prompt with the expected synthetic key.
Greedy and sampled columns count accepted/proposed draft tokens in separate
short checks with matching visible target-only answers.

| Configuration | GPUs x GiB | KV positions | Slots | Request limit | Largest retrieval | Greedy | Sampled |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen4 K8, original MTP (quick start) | 1 x 64 | 32,768 | 1 | 32,768 | 31,967 | 46/48 | 45/48 |
| Qwen4 K8, CPU vision (48 GiB) | 1 x 48 | 691,456 | 2 | 691,456 | 129,852 | 54/54 | 51/54 |
| Qwen4 K8, CUDA vision (48 GiB) | 1 x 48 | 345,344 | 1 | 345,344 | 31,967 | 54/54 | 51/54 |
| Qwen4 K8, CPU vision (64 GiB) | 1 x 64 | 1,947,904 | 4 | 1,048,576 | 1,038,293 | 54/54 | 51/54 |
| Cyber-Frost EXL3 K6 | 1 x 48 | 1,287,424 | 3 | 1,048,576 | 31,967 | 54/54 | 51/54 |
| Cyber-Frost EXL3 K8 | 1 x 48 | 691,456 | 2 | 691,456 | 31,967 | 54/54 | 51/54 |
| DeepSeek 1214 EXL3 2.5 | 3 x 64 | 4,488,192 | 8 | 524,288 | 130,440 | 49/50 | 48/50 |
| DeepSeek 1214 EXL3 3.4 | 4 x 64 | 2,093,312 | 4 | 524,288 | 32,088 | 49/50 | 48/50 |
| DeepSeek 1214 FITQ 2.60 | 3 x 64 | 1,957,120 | 4 | 524,288 | 497,604 | 49/50 | 48/50 |
| GLM 5.3 Flash | 3 x 64 | 2,987,520 | 6 | 524,288 | 492,845 | 29/29 | 29/29 |
| Apex Flash 1 | 3 x 64 | 1,904,640 | 4 | 524,288 | 31,925 | 29/29 | 29/29 |
| HY4 Flash EXL3 4.875 | 2 x 64 | 1,048,576 | 2 | 524,288 | 130,440 | 48/48 | 48/48 |
| HY4 Flash EXL3 8.0 | 3 x 64 | 1,048,576 | 2 | 524,288 | 32,088 | 48/48 | 48/48 |
| Inkling 2 Mini EXL3 8.6, smaller context | 1 x 48 | 1,216,768 | 3 | 1,007,360 | 32,100 | 41/43 | 41/43 |
| Inkling 2 Mini EXL3 8.6 | 1 x 64 | 2,172,416 | 5 | 1,048,576 | 1,042,601 | 41/43 | 41/43 |
| Inkling Derisked EXL3 | 1 x 48 | 1,204,992 | 3 | 1,048,576 | 32,100 | 41/43 | 41/43 |
| Inkling Derisked EXL3 (64 GiB) | 1 x 64 | 2,160,896 | 5 | 1,048,576 | 32,100 | 41/43 | 41/43 |
| Inkling abliterated EXL3, smaller context | 1 x 48 | 1,216,768 | 3 | 393,216 | 32,100 | 41/43 | 41/43 |
| Inkling abliterated EXL3 | 1 x 48 | 1,216,768 | 3 | 1,048,576 | 32,100 | 41/43 | 41/43 |
| Inkling Derisked GGUF Q3 | 1 x 64 | 2,915,584 | 6 | 524,288 | 130,460 | 41/43 | 41/43 |
| Inkling Derisked GGUF Q4 | 1 x 64 | 2,703,616 | 6 | 524,288 | 32,100 | 41/43 | 41/43 |
| Nano Balanced, FP16 | 1 x 64 | 1,431,040 | 3 | 500,000 | 494,615 | 29/30 | 29/30 |
| Nano Balanced, FP8 KV | 1 x 64 | 2,398,976 | 5 | 500,000 | 494,615 | 29/30 | 29/30 |
| Nano Balanced, FP16 repeat B | 1 x 64 | 1,431,040 | 3 | 500,000 | 32,087 | 29/30 | 29/30 |
| Nano Balanced, FP16 repeat A | 1 x 64 | 1,431,040 | 3 | 500,000 | 32,087 | 29/30 | 29/30 |
| Nano Balanced, FP8 KV repeat | 1 x 64 | 2,398,976 | 5 | 500,000 | 32,087 | 29/30 | 29/30 |
| Nano NemoSand, FP16 | 1 x 64 | 1,535,744 | 3 | 500,000 | 32,087 | 29/30 | 29/30 |
| Nano NemoSand, FP8 KV | 1 x 64 | 2,572,032 | 5 | 500,000 | 32,087 | 29/30 | 29/30 |

Each chat run checked readiness, model discovery, normal and streamed Chat
Completions and Responses, structured JSON, tools and continuation, reasoning,
context rejection, queue progression, cancellation, prefix isolation and
slot reuse. Draft counters are deltas from a controlled request; one
matching sample does not establish distributional equivalence. HY4 is
text-only. Chat requests containing audio or video are rejected.

### Long-context prefill

Each chat configuration has one approximately 32K retrieval. Selected
configurations also have longer inputs. These are individual observations,
separate from the five-run benchmarks. The rate divides uncached input tokens by the server's
prefill time for that prompt. It excludes calibration requests, queuing and
decode. A dash indicates that the run could not be isolated from other
requests on the same replica. The experimental NemoSand rows include
additional table lookups and are much slower on this workload.

| Configuration | Input tokens | Cached | Prefill (s) | Prefill (tok/s) |
| --- | --- | --- | --- | --- |
| Qwen4 K8, original MTP (quick start) | 31,967 | 0 | 20.40 | 1,567.3 |
| Qwen4 K8, CPU vision (48 GiB) | 31,967 | 0 | 15.79 | 2,024.1 |
| Qwen4 K8, CPU vision (48 GiB) | 129,852 | 0 | 82.84 | 1,567.6 |
| Qwen4 K8, CUDA vision (48 GiB) | 31,967 | 0 | 15.83 | 2,019.3 |
| Qwen4 K8, CPU vision (64 GiB) | 31,967 | 0 | 20.31 | 1,573.9 |
| Qwen4 K8, CPU vision (64 GiB) | 129,852 | 0 | 104.72 | 1,240.0 |
| Qwen4 K8, CPU vision (64 GiB) | 495,387 | 0 | 658.72 | 752.0 |
| Qwen4 K8, CPU vision (64 GiB) | 1,038,293 | 0 | 2,062.12 | 503.5 |
| Cyber-Frost EXL3 K6 | 31,967 | 0 | 15.17 | 2,107.8 |
| Cyber-Frost EXL3 K8 | 31,967 | 0 | 15.80 | 2,023.8 |
| DeepSeek 1214 EXL3 2.5 | 32,088 | 0 | 39.37 | 815.1 |
| DeepSeek 1214 EXL3 2.5 | 130,440 | 0 | 177.93 | 733.1 |
| DeepSeek 1214 EXL3 3.4 | 32,088 | 0 | 29.27 | 1,096.1 |
| DeepSeek 1214 FITQ 2.60 | 32,088 | 0 | 97.09 | 330.5 |
| DeepSeek 1214 FITQ 2.60 | 130,440 | 0 | 408.75 | 319.1 |
| DeepSeek 1214 FITQ 2.60 | 497,604 | 0 | 1,751.84 | 284.0 |
| GLM 5.3 Flash | 31,925 | 0 | 59.99 | 532.2 |
| GLM 5.3 Flash | 129,018 | 0 | 295.82 | 436.1 |
| GLM 5.3 Flash | 492,845 | 0 | 1,867.03 | 264.0 |
| Apex Flash 1 | 31,925 | 0 | 60.58 | 527.0 |
| HY4 Flash EXL3 4.875 | 32,088 | 0 | 52.65 | 609.5 |
| HY4 Flash EXL3 4.875 | 130,440 | 0 | 255.68 | 510.2 |
| HY4 Flash EXL3 8.0 | 32,088 | 0 | 48.61 | 660.1 |
| Inkling 2 Mini EXL3 8.6, smaller context | 32,100 | 0 | 25.78 | 1,245.4 |
| Inkling 2 Mini EXL3 8.6 | 32,100 | 0 | 32.57 | 985.4 |
| Inkling 2 Mini EXL3 8.6 | 130,460 | 0 | 209.42 | 623.0 |
| Inkling 2 Mini EXL3 8.6 | 1,042,601 | 0 | 7,532.16 | 138.4 |
| Inkling Derisked EXL3 | 32,100 | 0 | 27.65 | 1,160.9 |
| Inkling Derisked EXL3 (64 GiB) | 32,100 | 0 | 35.08 | 914.9 |
| Inkling abliterated EXL3, smaller context | 32,100 | 0 | 25.85 | 1,241.7 |
| Inkling abliterated EXL3 | 32,100 | 0 | 25.98 | 1,235.7 |
| Inkling Derisked GGUF Q3 | 32,100 | 0 | 54.95 | 584.2 |
| Inkling Derisked GGUF Q3 | 130,460 | 0 | 298.24 | 437.4 |
| Inkling Derisked GGUF Q4 | 32,100 | 0 | 53.08 | 604.8 |
| Nano Balanced, FP16 | 32,087 | 0 | 31.40 | 1,021.8 |
| Nano Balanced, FP16 | 130,439 | 0 | 135.41 | 963.3 |
| Nano Balanced, FP16 | 494,615 | 0 | 556.98 | 888.0 |
| Nano Balanced, FP8 KV | 32,087 | 0 | 32.81 | 978.0 |
| Nano Balanced, FP8 KV | 130,439 | 0 | 142.03 | 918.4 |
| Nano Balanced, FP8 KV | 494,615 | 0 | 582.61 | 849.0 |
| Nano Balanced, FP16 repeat B | 32,087 | 0 | 31.48 | 1,019.3 |
| Nano Balanced, FP16 repeat A | 32,087 | 0 | 31.45 | 1,020.3 |
| Nano Balanced, FP8 KV repeat | 32,087 | 0 | 32.99 | 972.8 |
| Nano NemoSand, FP16 | 32,087 | 0 | 682.83 | 47.0 |
| Nano NemoSand, FP8 KV | 32,087 | 0 | 718.13 | 44.7 |


### Recovery after a rejected tool call

This separate behavior probe gave DeepSeek two failed calls to an
unavailable custom tool and allowed up to three more responses. One task
could be answered from an archive; the other required acknowledging that
live state was unknown. The check looked for the correct build ID or an
explicit limitation in a completed answer. No generated code ran.

| Checkpoint | Greedy | Sampled | Failed cases recovered with drafts off |
| --- | --- | --- | --- |
| DeepSeek 1214 FITQ 2.60 | 2/2 | 4/6 | 0/2 |
| DeepSeek 1214 EXL3 2.5 | 1/2 | 0/6 | 0/7 |
| DeepSeek 1214 EXL3 3.4 | 2/2 | 2/6 | 0/4 |

The Responses API preserved the tool identity, but the models sometimes
kept retrying. Sampling used temperature 1, top-p 1 and seeds 131, 223
and 317. Only unsuccessful cases were repeated without speculation.
These few synthetic cases do not establish a general quality ranking.
See [handling unavailable tools](fitq.md#when-a-tool-call-keeps-failing).

## Image input

Times cover single observations of whole requests. The GPUs were dedicated
to each server, but CPU and storage were shared. In particular, the Nano
FP16 and FP8 CPU image checks ran concurrently. These numbers include
host contention and should not be used to rank the two cache modes.
The same 112 x 112
single-color PNG was submitted twice, then replaced while holding the
text fixed. Overlapping text measures time from submitting a 336 x 336
image until a second, short text request completed. It includes the
15 ms stagger. The last column shows whether the image request was
still in flight when the text reply arrived. These checks also exercised order reversal, streaming,
tools, malformed input, media limits, prompt boundaries and cancellation.

| Configuration | Encoder | First image (ms) | Repeat (ms) | Overlapping text (ms) | Text finished first |
| --- | --- | --- | --- | --- | --- |
| Qwen4 K8, original MTP (quick start) | CPU | 2,092 | 2,157 | 189 | Yes |
| Qwen4 K8, CPU vision (48 GiB) | CPU | 3,306 | 2,099 | 179 | Yes |
| Qwen4 K8, CUDA vision (48 GiB) | CUDA | 220 | 206 | 391 | No |
| Qwen4 K8, CPU vision (64 GiB) | CPU | 1,848 | 1,719 | 194 | Yes |
| Cyber-Frost EXL3 K6 | CPU | 2,025 | 1,906 | 194 | Yes |
| Cyber-Frost EXL3 K8 | CPU | 2,088 | 2,026 | 199 | Yes |
| DeepSeek 1214 EXL3 2.5 | CPU | 9,608 | 10,070 | 301 | Yes |
| DeepSeek 1214 EXL3 3.4 | CPU | 10,538 | 10,934 | 296 | Yes |
| DeepSeek 1214 FITQ 2.60 | CPU | 11,856 | 9,949 | 284 | Yes |
| GLM 5.3 Flash | CPU | 1,352 | 1,322 | 307 | Yes |
| Apex Flash 1 | CPU | 1,105 | 1,289 | 213 | Yes |
| Inkling 2 Mini EXL3 8.6, smaller context | CPU | 1,493 | 1,486 | 173 | Yes |
| Inkling 2 Mini EXL3 8.6 | CPU | 1,367 | 1,366 | 158 | Yes |
| Inkling Derisked EXL3 | CPU | 1,711 | 1,348 | 168 | Yes |
| Inkling Derisked EXL3 (64 GiB) | CPU | 1,522 | 1,443 | 161 | Yes |
| Inkling abliterated EXL3, smaller context | CPU | 1,613 | 1,454 | 154 | Yes |
| Inkling abliterated EXL3 | CPU | 1,519 | 1,541 | 155 | Yes |
| Inkling Derisked GGUF Q3 | CPU | 1,642 | 1,570 | 256 | Yes |
| Inkling Derisked GGUF Q4 | CPU | 1,839 | 1,643 | 265 | Yes |
| Nano Balanced, FP16 | CPU | 13,141 | 12,980 | 151 | Yes |
| Nano Balanced, FP8 KV | CPU | 13,885 | 12,986 | 147 | Yes |
| Nano Balanced, FP16 repeat B | CPU | 10,030 | 9,082 | 142 | Yes |
| Nano Balanced, FP16 repeat A | CPU | 10,172 | 9,856 | 145 | Yes |
| Nano Balanced, FP8 KV repeat | CPU | 10,694 | 9,099 | 138 | Yes |
| Nano NemoSand, FP16 | CPU | 11,767 | 12,255 | 371 | Yes |
| Nano NemoSand, FP8 KV | CPU | 12,897 | 12,263 | 359 | Yes |

### GLM image limitation

GLM 5.3 Flash misidentified a solid blue image as black in a 644-token
prompt with reasoning disabled. The image occupied positions 478 through
621, spanning a 512-token prefill boundary. The original failed answer
also occurred without a chunk split, on 0.1.1 and in an independent
ExLlamaV3 forward with the same token IDs. The shorter 181-token prompt
returned blue. A fresh launch with the server's default reasoning
template identified blue both before and after restoring the first 512
tokens. That template puts the image at the same positions but omits
one closing token after it, for 643 input tokens. With four colors
tested fresh and after restoring 512
tokens, the original question scored **6/8 with reasoning off** and
**8/8 with high reasoning**. A four-choice question scored **8/8 with
reasoning off** at the same image position. See the
[input and controls](glm5-next.md#image-accuracy-with-long-prefixes).

## Mixed traffic

The Qwen4 run below reports completed batches from a shortened mixed-load
test. It is not an hour-long endurance result. The other profiles used
bounded concurrency and recycling tests. The Qwen4 workload cycled through
text, streaming, prefix reuse, JSON, tool calls, Responses, sampling and
images. A case may use multiple HTTP requests,
for example a tool call followed by its result. Batches run up to one case
above the active limit. Explicit cancellation and invalid-input
checks run separately and count as expected rejections. Memory shows the
range of periodic samples of the most occupied card, not total memory
across ranks. Final active KV counts positions assigned to live requests
after the last batch drains; reusable cached prefixes are separate.

| Configuration | Minutes | Cases | Errors | Busiest GPU (MiB) | Final active KV |
| --- | --- | --- | --- | --- | --- |
| Qwen4 K8, CPU vision (64 GiB) | 20.2 | 1,531 | 0 | 63,424 to 63,424 | 0 |

### Concurrent long prompts

The reservation test admits requests at the context limit, checks that
the next full reservation queues, then cancels and recycles the slots.
KV remaining is shared capacity after rounding each reservation up to a
whole page. A shorter request still needs an available slot. This test
does not generate a full window of tokens. A separate test submits up
to three independent retrievals concurrently. Peak active requests and
sampled KV use refer to that second test. The input counts are actual
prompt tokens for successful answers.

| Configuration | Full reservations | KV remaining | Peak active | Input tokens per retrieval | Peak KV used |
| --- | --- | --- | --- | --- | --- |
| Qwen4 K8, CPU vision (64 GiB) | 1 | 899,328 | 3 | 129,877 / 129,853 / 129,828 | 390,144 |
| DeepSeek 1214 FITQ 2.60 | 3 | 384,256 | 3 | 130,440 / 130,405 / 130,387 | 391,936 |
| Nano Balanced, FP16 | 2 | 430,592 | 3 | 130,439 / 130,404 / 130,386 | 391,936 |
| Nano Balanced, FP8 KV | 4 | 398,080 | 3 | 130,439 / 130,404 / 130,386 | 391,936 |

## Decision and media checks

Both classifiers routed the long example to billing. Each image server
produced distinct, nonempty PNGs for generation and editing. Both video
jobs decoded to RGB frames with visible variation. The six-step media
requests check the API and file format, not perceptual quality. All five
servers rejected the invalid inputs in their respective tests.

| Configuration | Task | Result | Output |
| --- | --- | --- | --- |
| Clef 27B Q8 | Route 33,100 input tokens | billing | 0 generated tokens |
| RLCD 27B Q8 | Route 33,111 input tokens | billing | 0 generated tokens |
| Qwen Image 2.1 BF16 | Generate | 512 x 512 PNG | 376,333 bytes |
| Qwen Image 2.1 BF16 | Edit | 512 x 512 PNG | 148,829 bytes |
| MiniMax H3 Image INT8 ConvRot | Generate | 512 x 512 PNG | 401,096 bytes |
| MiniMax H3 Image INT8 ConvRot | Edit | 512 x 512 PNG | 169,026 bytes |
| Wan 2.2 A14B | Text to video | 320 x 192 MP4, 9 frames | 81,853 bytes |
| Wan 2.2 A14B | Image to video | 320 x 192 MP4, 9 frames | 48,244 bytes |

## Resource use

Startup is an upper bound from process launch through readiness polling.
Device memory is sampled usage on dedicated cards, in placement order;
transient peaks between samples may be higher. Host memory is the server
process high-water RSS, including mapped pages. It is not the minimum
system RAM required to start the server.

| Configuration | GPUs x GiB | Startup (s) | Peak GPU per card (MiB) | Host peak RSS (MiB) | Checks |
| --- | --- | --- | --- | --- | --- |
| Qwen4 K8, original MTP (quick start) | 1 x 64 | 92.7 | 39,358 | 2,716 | 40 |
| Qwen4 K8, CPU vision (48 GiB) | 1 x 48 | 88.5 | 47,874 | 3,014 | 40 |
| Qwen4 K8, CUDA vision (48 GiB) | 1 x 48 | 90.5 | 44,610 | 981 | 39 |
| Qwen4 K8, CPU vision (64 GiB) | 1 x 64 | 143.0 | 63,424 | 3,284 | 44 |
| Cyber-Frost EXL3 K6 | 1 x 48 | 78.3 | 47,682 | 3,282 | 39 |
| Cyber-Frost EXL3 K8 | 1 x 48 | 87.2 | 47,874 | 3,005 | 39 |
| DeepSeek 1214 EXL3 2.5 | 3 x 64 | 404.2 | 64,526 / 62,894 / 61,734 | 4,033 | 40 |
| DeepSeek 1214 EXL3 3.4 | 4 x 64 | 529.1 | 60,686 / 59,086 / 64,526 / 61,126 | 4,235 | 39 |
| DeepSeek 1214 FITQ 2.60 | 3 x 64 | 489.8 | 64,198 / 64,198 / 59,910 | 4,072 | 45 |
| GLM 5.3 Flash | 3 x 64 | 317.8 | 61,894 / 63,110 / 60,678 | 4,417 | 43 |
| Apex Flash 1 | 3 x 64 | 335.1 | 62,118 / 62,790 / 60,678 | 4,365 | 39 |
| HY4 Flash EXL3 4.875 | 2 x 64 | 263.2 | 57,608 / 58,376 | 1,838 | 34 |
| HY4 Flash EXL3 8.0 | 3 x 64 | 390.4 | 57,608 / 55,336 / 59,080 | 2,113 | 33 |
| Inkling 2 Mini EXL3 8.6, smaller context | 1 x 48 | 71.9 | 47,892 | 3,038 | 39 |
| Inkling 2 Mini EXL3 8.6 | 1 x 64 | 92.6 | 63,786 | 3,132 | 41 |
| Inkling Derisked EXL3 | 1 x 48 | 357.2 | 47,910 | 3,675 | 39 |
| Inkling Derisked EXL3 (64 GiB) | 1 x 64 | 146.8 | 63,748 | 3,678 | 39 |
| Inkling abliterated EXL3, smaller context | 1 x 48 | 83.9 | 47,916 | 2,552 | 39 |
| Inkling abliterated EXL3 | 1 x 48 | 82.4 | 47,892 | 3,103 | 39 |
| Inkling Derisked GGUF Q3 | 1 x 64 | 66.6 | 63,772 | 2,754 | 40 |
| Inkling Derisked GGUF Q4 | 1 x 64 | 80.5 | 63,800 | 2,752 | 39 |
| Nano Balanced, FP16 | 1 x 64 | 306.3 | 56,200 | 1,409 | 43 |
| Nano Balanced, FP8 KV | 1 x 64 | 299.9 | 53,036 | 1,438 | 43 |
| Nano Balanced, FP16 repeat B | 1 x 64 | 243.4 | 46,664 | 1,410 | 39 |
| Nano Balanced, FP16 repeat A | 1 x 64 | 233.6 | 46,664 | 1,410 | 39 |
| Nano Balanced, FP8 KV repeat | 1 x 64 | 187.1 | 46,284 | 1,411 | 39 |
| Nano NemoSand, FP16 | 1 x 64 | 1083.5 | 45,496 | 1,476 | 39 |
| Nano NemoSand, FP8 KV | 1 x 64 | 1076.2 | 45,098 | 1,477 | 39 |
| Clef 27B Q8 | 1 x 48 | 136.4 | 29,768 | 1,284 | 7 |
| RLCD 27B Q8 | 1 x 48 | 125.9 | 30,596 | 1,074 | 7 |
| Qwen Image 2.1 BF16 | 1 x 48 | 67.5 | 30,504 | 885 | 6 |
| MiniMax H3 Image INT8 ConvRot | 1 x 64 | 110.7 | 48,724 | 1,323 | 6 |
| Wan 2.2 A14B | 1 x 48 | 23.5 | 24,010 | 1,295 | 6 |

## Scope

The 32K retrieval and long-context probes use synthetic records, a
fresh cache namespace and a known key. A correct result is not a general
model-quality evaluation. The small color test checks image identity
and order, not document OCR. Free-form greedy text can vary around close
logits; the controlled comparisons specify exact output formatting.
A successful experimental NemoSand run does not demonstrate a quality
improvement. Historical tuning throughput uses other prompts and schedules.
