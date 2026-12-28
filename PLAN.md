# AmpWeave: public Rust inference engine

## 2026-12-28 DeepSeek Flash aggregate KV qualification

The current native release (`target/release/ampweave`, SHA-256
`a9acc7dc0ad240d78f571ef4a2c1711be7a78949675cf91a3ec1468563cbee47`) was
started on free GPUs 2, 3 and 4 with a shared FP8 physical pool of
`2,097,152` tokens, a `524,288`-token context ceiling and four active slots.
The aggregate-pool geometry now accepts `--auto-kv-slot-budget` equal to the
physical pool and shares that pool across the four slots; the old invariant
that required a separate per-slot floor was the startup failure in the prior
attempt. Resident projection retention used `5,861,097,472` bytes.

The four-request HTTP wave returned four `200` responses with 192 completion
tokens each in `5.656 s`: `135.8` aggregate decode tok/s (`34.0` tok/s per
slot). A one-request 192-token control on the same loaded service took
`3.587 s` (`53.5` tok/s). This is a capacity smoke, not a six-sample final
speed qualification. A real long-context request returned `OK` at HTTP 200
with `498,010` prompt tokens and two completion tokens in `962.414 s`, proving
the near-500K request path against the shared pool. Its effective prefill rate
was about `517.4` prompt tok/s; the earlier short prefill screen remains
`1,091` tok/s on 6,331 tokens. The long-context request used no cached prefix,
returned no error, and readiness remained 200 afterward.

The temporary DeepSeek process was stopped cleanly. Qwen replicas were
restored and ready on GPU3/port 8184, GPU4/port 8185 and GPU2/port 8198.
Receipt: `.work/runs/20261227-four-slot-2326/receipt.json`.

## 2026-12-28 high-batch and lower-KV sweep

The automatic KV cap is now applied whenever automatic sizing is enabled, even
when resident projection retention is off. This keeps the physical pool at the
requested floor and leaves the difference available to prefill workspaces. The
new release hash is `ab32cb488f1f858262e64a4cc530445a7b8b686e340150fc69afcd8d739731b9`;
the locked engine test suite still reports 55 passed and 10 ignored.

The sweep tested the user's lower-capacity option: three slots, a page-aligned
`1,572,864`-token FP8 pool and a 524,288-token request ceiling. Resident
projections plus 1,024-row chunks OOMed on the first request. Without resident
projections, 1,024/512 chunks were stable and gave a median `737` tok/s on
three uncached 12,021-token prompts, but three-way decode was `95.5` aggregate
tok/s. Resident projections with 512/512 chunks were stable at `736` tok/s
prefill and `99.8` aggregate decode tok/s. Resident 896/896 chunks OOMed during
startup. The stable 512-row arm is the closest three-slot tradeoff, but it does
not clear both 800 prefill and 100 aggregate decode targets; the earlier
four-slot 256-row resident arm remains the fastest decode result (`135.8`
aggregate tok/s) and the only near-500K long-context proof.

All three Qwen replicas were restored and ready on GPU3/8184, GPU4/8185 and
GPU2/8198 after the sweep. Negative receipts are retained in `ledger.jsonl`.

## 2026-12-28 final three-slot pipeline arm

The peer prefill path now supports multiple active slots. Its window check
accepts the extra decode-lane rows, and the engine keeps the pipeline workspace
at one page so the three-slot trunk still fits. The winning release is
`b533bf4c03d5f2291e6abfbb6531576429299b043d5bc523dba4cc1958e8d272`.

On GPUs 2/3/4 with no resident projections, FP8 KV, a `1,572,864`-token pool,
three active slots, 524,288 context, peer pipeline prefill and 256-row chunks,
three uncached 12,019-token prompts measured `1,108` tok/s median. A concurrent
three-request wave emitted 576 tokens in `5.408 s`, or `106.5` aggregate decode
tok/s. A real `498,013`-token prompt returned `OK` at HTTP 200 in `715.625 s`
with no cached prefix. This arm meets the 800 short-prefill and 100 aggregate
decode targets, keeps three 500K-class slots, and passes the near-500K context
gate. The resident-projection version did not fit this three-slot window.

Qwen was restored and all three reserved endpoints report ready: GPU3/8184,
GPU4/8185 and GPU2/8198. The final receipt is
`.work/runs/20261228-pipeline-3slot/long-context.json`; the raw wave and sweep
records are in `ledger.jsonl`.

## 2026-12-24 parity audit

The active worktree is `/srv/meshify-work/projects/deepseek-v41-flash-1214-20261214/ampweave`.
No build process named `51799` exists on the host. GPU0 (`GPU-f4618417-2477-e7ad-93f5-73312528df67`)
was returned to 0 MiB after each diagnostic.

The rebuilt release was smoke-tested directly on GPU0 after removing the
slower FP32 packed-projection shortcut and reusing each request's token-ID
buffer. The fixed 64-token probe measured `16.66 tok/s` decode and the 128-token
probe measured `15.63 tok/s`; this is within run-to-run noise and remains below
the `47.71 tok/s` DwarfStar result. The optimization is retained for lower
allocation pressure, but no performance win or MTP qualification is claimed.
MMQ runtime initialization is now gated on an explicit MMQ environment
selection; the default correctness path does not initialize the experimental
MMQ bridge.
The opt-in fused Q/K/V Q8 path (`AMPWEAVE_MMQ_FUSE_QKV=1`) measured 18.25 and
17.23 tok/s on 64- and 128-token probes, respectively, but its matched
deterministic continuation diverged at character 84. It remains rejected until
the numerical discrepancy is fixed.

An identical 13-token rendered prompt was compared with DwarfStar's CPU reference.
The first large divergence is the routed GDP block at layer 6: AmpWeave's captured
MoE tail reused stale route state. Eager CUDA MoE execution selects the same routes
as DwarfStar and restores the expected first-token special ID (`34`, `[THINK]`).
MoE graph replay is therefore opt-in (`AMPWEAVE_MISTRAL_MOE_GRAPHS=1`) and remains
unqualified; the eager path is the correctness default. No speed win is claimed:
the prior native screen was about `21.6 tok/s` versus DwarfStar's `47.71 tok/s`.
Native CUDA tests pass `53` with `55` ignored, and the locked release build passes.

## Mistral 5 native status (2026-12-22)

### 22:40 GPU routing experiment

The routed decode path no longer downloads router logits or uploads selected
routes. A device `router_topk` kernel applies the per-block probability bias,
stable top-k selection, sigmoid normalization and configured route scale into
the request buffers. The Q2_K expert-down kernel was changed from one warp per
row with serial route traversal to four route-parallel warps computing adjacent
rows. This is pending build, parity, and an A/B decode measurement; no speed
claim is made yet.

### 23:00-01:02 A/B results

The exact warm six-sample control screen (524K context, f16 KV, 96 output
tokens, three warm samples after startup) measured `28.51 tok/s` median. The
GPU-router plus route-parallel Q2_K build measured `28.31 tok/s`; the missing
MXFP4 expert-up rows were corrected separately for parity but did not change
the screen. The FP32 packed-projection shortcut measured `27.70 tok/s` and was
reverted. Main MXFP4 and Q2_K paired-row GEMV candidates measured `27.89` and
`28.02 tok/s` respectively and were reverted. The retained changes are the
device router/top-k path, route-parallel expert-down kernel, and the MXFP4
expert-up row-coverage correction. The current native path remains below the
recorded DwarfStar `47.71 tok/s` target; no performance-win claim is made.

The native Mistral path now uses Tekken vocabulary-ID-ranked byte-level BPE,
including the GPT-2 byte decoder, BOS/[INST] framing and model-settings markers.
The packed CUDA dispatcher includes Q2_K in addition to MXFP4 and Q8_0. The
forwarder follows the DwarfStar reference for per-token wide residual reset,
retention, GDP decay/gating and score-space latent-MoE routing. Native Meshify
budgets are page-aligned (`1,339,904` FP16 tokens and `2,229,760` FP8 tokens).
These are correctness fixes; the current implementation still synchronizes
host-side projection results and has not beaten the recorded DwarfStar rates.

The Mistral 5 branch now has a generic native GGUF loader and runner in
`crates/cuda/src/native/mistral5.rs`, a Mistral chat style in
`crates/core/src/chat.rs`, and `serve-mistral5` in the engine CLI. The loader
keeps MXFP4, Q2_K and Q8_0 tensors packed and validates the full hybrid tensor
contract before allocation. The runner owns per-request GDP/attention state and
implements the hybrid residual, GDP, no-position-encoding attention, dense
squared-ReLU FFN and latent expert route. It is an initial native reference
path, not yet a qualified production profile: vision, MTP, tokenizer-ID parity,
batched prefill optimization and benchmark evidence remain release gates. The
runner now has selectable F32, FP16 and FP8-style per-row KV storage, with
round-trip unit coverage; this is a storage implementation, not a parity or
performance qualification.
Meshify profiles stay unchanged until those gates pass. No public source file
contains GPU UUIDs, Meshify ports or DwarfStar integration.

> Historical draft. The [approved plan](APPROVED_PLAN.md) governs the work.
> See [current status](STATUS.md) for implementation evidence and the
> [handoff](HANDOFF.md) for where to resume.

## Product and release gates

**First customer:** a team or individual running coding assistants and tool-using agents on one NVIDIA GPU. The product promise is to serve more interactive requests on that card while meeting the same latency limits. A long prompt should interfere less with requests already generating. The distribution is a standalone binary and a container; no dependency on Meshify, a Python serving process, or a dashboard.

**Scope:** Linux x86-64, one GPU per process, RTX 3090 24 GiB (SM86) and L40S 48 GiB (SM89), text chat, shared prefix caching, and up to 32,768 total tokens per request. Four active requests per replica in the first matched suite. The local CMP 170HX is a development target, never a substitute for either certified card. Budget and pool settings are explicit. No CPU offload, tensor parallelism, training, media, generic model plugins, or full catalog port in the first release.

**Release policy:** use Apache-2.0 for the engine and publish the benchmark methodology, configuration locks, synthetic workloads and results with the eventual release. This is the product assumption. Models are downloaded by the operator from pinned upstream revisions; the binary and container ship without weights. Preserve the license and notices for every imported kernel, and do not import TabbyAPI's AGPL application code. Benchmark it as a separate service. Engineering and release rehearsals stay private until publication is authorized.

**Success:** show more successful requests per GPU at fixed service levels, under the identical pack and resource envelope, against each comparator actually named in the result. Use a 2% minimum repeatable gain for a verified improvement; aim for 15% more service-level goodput for a strong migration case. A scoped win against vLLM and SGLang in AWQ is a valid first release result. A Tabby claim requires the separate same-pack EXL3 result. A broader claim requires both GPU classes and a second model family. A smaller software footprint and easy onboarding are supporting benefits, not substitutes for speed evidence.

## Pinned comparison matrix

Model pins were resolved from public Hub metadata on 2026-11-24. Verify shard hashes, tokenizer files and licenses before first use. No timings or fit claims are implied by these pins.

| Track | Checkpoint and immutable revision | Compare on | Purpose |
| --- | --- | --- | --- |
| A: first public case | [Qwen/Qwen3-14B-AWQ](https://huggingface.co/Qwen/Qwen3-14B-AWQ/tree/31c69efc29464b6bb0aee1398b5a7b50a99340c3) at `31c69efc29464b6bb0aee1398b5a7b50a99340c3` | 3090 and L40S; AmpWeave, vLLM, SGLang | Official AWQ GEMM, int4, group 128, asymmetric zero points. Simple dense model with GQA and Q/K norms. Locks the common weights, tokenizer and quality tier. |
| B: exact Tabby comparison | [async0x42/Qwen3-14B-exl3_4.0bpw](https://huggingface.co/async0x42/Qwen3-14B-exl3_4.0bpw/tree/87661e96d18480ca71dc0383dab17dc4cc70a3ab) at `87661e96d18480ca71dc0383dab17dc4cc70a3ab` | 3090 and L40S; AmpWeave and Tabby/ExLlamaV3 | Same base and exact EXL3 shards between arms. FP16 KV for the first match. Q8 KV gets its own match if implemented. Do not compare A and B as an engine-only result. |
| C: architecture portability | [solidrust/Mistral-7B-Instruct-v0.3-AWQ](https://huggingface.co/solidrust/Mistral-7B-Instruct-v0.3-AWQ/tree/95b1295ddd1a8673117cdc7bd2a4da2a457bb3f7) at `95b1295ddd1a8673117cdc7bd2a4da2a457bb3f7` | 3090 and L40S; AmpWeave, vLLM, SGLang | Same AWQ GEMM packing, different model and template. Demonstrates that the loader, scheduler and attention interfaces generalize. |
| D: hybrid flagship | [philbert440/Qwen3.8-27B-W4A16-AWQ](https://huggingface.co/philbert440/Qwen3.8-27B-W4A16-AWQ/tree/7908d42a71077a5e4dc458f273682b12dfe384a0) at `7908d42a71077a5e4dc458f273682b12dfe384a0` | L40S first; AmpWeave, vLLM, SGLang | Text path, compressed-tensors int4 group 128 asymmetric, full and linear attention. Adds the recurrent checkpoint and graph work. Test 3090 fit separately; it is not an initial claim. |

Start the baseline lock with vLLM `v0.34.0` (`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`), SGLang `v0.5.23` (`297e54fd105e974cdf401e5b4d20253a22c16f90`), TabbyAPI `47281587fafbd69e50aaf77c7626f390811126b6` and ExLlamaV3 `v1.6.7` (`8c593e4e5c88da76a4aaf8f1b1838bb7c1fce4e0`). Seal actual dependency or container digests and compile settings before timing. Tune the incumbents on the development cases, including their supported graph, caching, chunking and attention settings. For release, repeat the relevant comparison on any newer stable release that became available, using a new lock. Unsupported or failed-to-fit configurations are disclosed, not scored as losses. Include a `mistral.rs` reference when it can load the exact benchmark pack; it is not a proxy for the three named competitors.

- Track A starts with BF16 activations and KV, a 49,152-token shared pool with 16-token pages, four active requests, and an effective VRAM cap of 22 GiB on the 3090 or 44 GiB on the L40S. The files total about 9.3 GiB; KV is 160 KiB/token, or 7.5 GiB at that pool size, before workspaces and graphs. Confirm real peak memory. The sole fit fallback is a 40,960-token pool on **all** arms of that card and track. If an incumbent cannot match the actual capacity and dtype, report it separately as a recipe comparison.
- Use that same capacity and slot rule in B and C, changing only the declared dtype in B. For D on L40S use 49,152 BF16 KV tokens and four live state slots. Budget linear attention state separately; measure it rather than treating the whole model as ordinary KV.
- For the primary claim, hold pack, tokenizer, templates, requested and allocated KV geometry, card, CPU/RAM budget, driver and board power fixed within a comparison. Read back actual slot use, cache reuse, kernel route, peak memory and clocks. Take a sustained copy bandwidth and BF16 GEMM calibration on each certified host. Estimate a per-shape compute and byte ceiling, then attribute time before writing a kernel.

## Runtime and public contract

| Layer | Implementation decision |
| --- | --- |
| Build and runtime | Rust 1.100.0, edition 2024, locked dependencies. CUDA Toolkit 12.8 for the native build, SM86 and SM89 cubins, and a pinned supported driver per test host. Use `cudarc` 0.19.10 with driver loading and thin C-ABI wrappers for native kernels. CPU parsers and schedulers build and test without a GPU. CUDA-specific code stays behind a feature. |
| HTTP and CLI | `ampweave doctor`, `inspect-model`, and `serve --model-dir PATH --device UUID --max-context 32768 --max-running 4 --kv-tokens 49152`. `doctor` reports device, kernels, budget and install problems before loading. Expose `GET /v1/models`, `POST /v1/chat/completions` (JSON and SSE), `/healthz`, `/readyz`, and `/metrics`. Bind loopback by default; non-loopback requires an API token. Axum/Tokio own request I/O. Readiness means actual allocation and one model step passed. |
| Input and model | Read only a verified local SafeTensors snapshot. Validate tensor spans, shapes, dtypes, architecture and quantization before allocation. Tokenize on a bounded CPU pool using the pinned tokenizer and chat template; match raw rendered IDs to a reference. No runtime Python or downloaded model code. Define per-architecture layer plans; quantized layout is independent from scheduler logic. Expose tokenization, queue wait, computed/cached prompt tokens, prefill, decode and client stalls as separate metrics. |
| GPU execution | One dedicated GPU owner thread per process with one primary CUDA context and compute stream. The scheduler sends bounded batch descriptors and gets completion events. Use stable buffers per slot; do not read activations or synchronize the host at every layer. Bring up with an eager dequant-to-BF16 and cuBLAS reference, using bounded layer scratch. Move to the pinned vLLM AWQ Marlin kernels (including its repack) in a Torch-free CUDA wrapper; use FlashInfer `v0.7.5.post1` (`61f84d72101563f78f51598dc4d9d82c24197055`) paged attention kernels. Compile wrappers offline and hold one layout per supported pack. Validate each dispatch against the eager path. |
| Cache and state | Separate immutable prefix storage, live KV pages, model-specific recurrent state and graph scratch. A prefix is shared only at committed page boundaries, keyed by model/weight/template revision, exact token IDs and positions, state mode, and API key namespace. Use refcounts, a generation on reused page IDs, copy-on-write for partial pages and last-use CUDA events. Evict only idle prefixes, oldest first. Reserve pages for the admitted request's remaining prompt and output; share immutable pages without double charging. Fail before launching if a request cannot ever fit. |
| Scheduler | Continuous decode batching and chunked prefill. Begin with one prefill chunk per turn: 512 rows when no one is decoding, 256 with live decodes. Serve each runnable decoder each turn; choose the oldest eligible prefill, with no extra timer to form a batch. Later test 128/256/512/896/1024 rows and pick the largest measured chunk whose p90 cost fits the remaining 80 ms decode budget. If none fits, guarantee one minimum chunk after eight decode turns with eligible prefill waiting. Start with a 32-request waiting queue and a 30 s queue deadline. A full or expired queue returns 429; a request above context returns 400. Check for disconnect or sustained blocked delivery at chunk/step boundaries; reclaim memory after last-use events. |
| Graphs | Confirm eager first. Add width 1, then 2 and 4. Key the capture by device SM and SM count, model, layout, width, kernel plan and validated visible-length band. Pass actual lengths and stable page tables; keep eager for unvalidated bounds, unsupported shapes or absent captures. Give graphs a 768 MiB starting budget; refuse new captures beyond the cap. Compare cold registration separately from warm serving. Partial graphs may be kept if the complete graph misses the mixed workload gate. |
| Sampling and tools | Greedy first, then temperature/top-p with a per-request seeded RNG, EOS and stops that span token or stream boundaries. Support `max_tokens`/`max_completion_tokens`, a default 256 output cap, and up to 4,096 requested output tokens within the total context budget. Preserve standard streaming choice/finish semantics and usage. Parse Qwen and Mistral function calls into structured results, support `auto` and `none`, and test tool results round-tripping into the next request. The server does not execute tools. Declare any unsupported sampling or structured-output option in the API error and docs. |

For hybrid Qwen, give each live request a convolution/recurrent state slot and save checkpoints at explicit prefix boundaries. Key restore by the exact prefix and offset; if a device snapshot is absent, recompute from the last proven state. Introduce a capacity-bounded device checkpoint store after eager parity. Try host checkpointing only as its own benchmarked option. MTP follows verified state restore: target-only control, then widths 1, 2 and 3 on the same weights, committing only accepted positions and restoring both KV and recurrent state on rejection. Measure verify time per emitted token and preserve output across a forced draft rejection. Keep speculation off if it costs throughput or changes exact output.

The campaign gives the priorities, not projected gains. Device checkpointing cut warm Qwen TTFT by 16.6% on the saved eight-slot recipe. Captured attention brought 16K Qwen code decode from 35.89 to 58.13 tok/s on one 48 GiB class. Its native split differed from the 64 GiB card, and some shorter variants regressed prose. Inkling's 50K replay change gained 75.3% in steady decode and about 2.5% across the whole request. Separate both timing views. The tokenizer process probe saved isolated CPU time but failed to establish a served gain; keep Python removal and host overhead as measurable hypotheses. Humming changed tokens and belongs in a later opt-in numerical tier.

## Benchmarks and correctness

Build the harness before the engine. Use self-contained synthetic code tasks, prose and recorded tool interaction shapes. Prepare calibration and held-out seeds separately; no customer traffic, chat logs, credentials or private models in the runner. Hash both the messages and the rendered token IDs. A mismatch in template, visible output length, cache hits or executed batch width is surfaced in the result, not explained away by the request parameters.

Use an immutable JSONL manifest with one record per request: ID, class, relative arrival time, messages and tool fixture, rendered input count and ID hash, output cap, seed, and optional primer ID. `bench replay --manifest PATH --target URL --lock PATH` emits one event record per request with first/last and streaming delivery timestamps, observed token counts, finish reason and any failure. Calculate all tables from these events and the lock, independently of the live serving process.

| Test | Workload and primary observation |
| --- | --- |
| Decode screen | 2,048 rendered prompt tokens, up to 192 output tokens for code and prose at C1 and C4. Record actual tokens, active concurrency, steady decode and whole-wave rate. For internal raw-step tests use exactly 192 steps; HTTP runs preserve EOS and report early finishes. |
| Prefill screen | Unique 8,192 rendered input tokens and up to eight output tokens; add 16,384 for finalists. Record measured computed input tokens/s and client time to first visible token. The warm case primes an identical 8K prefix, then appends 512 unique tokens. Count misses and evictions instead of dropping them. |
| Mixed agent load | Fixed, seeded open-loop arrival schedule. Mix 35% cold 2K requests, 20% cold 8K, 15% cold 16K and 30% returning turns with a primed 8K prefix plus 512 fresh tokens. Give each request a 192-token output cap and 90 s client deadline. Half of returning turns include a scripted tool call or result. Replays use the same transcript, arrival order and primer protocol across all engines. |
| Feature/use limit | One 32,704-token rendered retrieval request with three exact markers and a 64-token output cap, then one wave of 2K/4K/8K/16K histories. Check cross-page prefix hits, eviction, cancel while queued/prefilling/decoding, mix of short and long requests, restart, tool calls and end-of-stream. Confirm that another request can use resources once the canceled operation's CUDA event completes. |

The initial mixed-load service limits are p95 client TTFT of 2.5 s (cold 2K), 8 s (cold 8K), 16 s (cold 16K), and 1.5 s (warm). Require p95 time per output token at most 80 ms on responses with at least 32 tokens, p95 visible streaming gap at most 200 ms over those streams, and at least 99% HTTP completion. Time per output token is first-to-last visible time divided by subsequent output tokens; visible SSE gaps are reported as delivery gaps, not as raw GPU per-token intervals. Publish the observed chunk sizes. Report fractional and absolute goodput: compliant completions per second of offered time, alongside the highest tested offered rate meeting all limits. Count rejects, timeouts and corrupted outputs in the offered denominator. Short responses still count for TTFT, completion and correctness.

Screen offered rates `0.125, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4` requests/s, using 180 s of offered time per screen; the screen only locates the boundary. Extend by doubling while the highest rate meets the limits; use one additional midpoint between the best passing rate and its next failure. Warm and drain each load; rate measurements use arrival timestamps from the manifest, not response-paced sending. Count arrivals inside the offer window and allow their fixed client deadlines during drain. For the final two bracketing rates gather at least 100 requests per TTFT class per arm across independent loads. If a class cannot pass at any tested rate, report the failure and latency curve; don't relax the targets after seeing the candidate. Use sampled outputs with unit-checked syntax/tool arguments to catch degenerate speed runs.

- Screen at three short waves per cell. Confirm via independent A-B-B-A loads, five waves per short cell, and one extra matched pair if inconclusive. Require the initial matched pairs to agree in direction, median gain of at least 2% and larger than incumbent drift, and no more than 5% regression on critical secondaries. Before advertising a win, repeat the passing finalist comparison over three A-B-B-A blocks across at least two sessions and require that the 95% paired interval excludes zero. Resample matched load/trace blocks, not individual correlated tokens. Keep a separate latency or throughput recipe when the tradeoff is real.
- For our exact path changes, require identical greedy token IDs and stopping in the held-out fixtures versus the same build in eager mode. Compare each model implementation against a reference on the same pack with teacher-forced layer/logit checks; investigate the first token divergence on a shared history and distinguish numerical ties from state errors. Cross-engine comparison requires identical rendered IDs and no unexplained regression in exact retrieval, structured tool cases or held-out functional code/text checks. Report quality separately if changing packing, cache dtype or arithmetic.
- CPU CI runs parsing, allocator and scheduler property tests: refcount/eviction, stale page handle use, capacity exhaustion, shared partial pages, event-delayed free, duplicate cancellation, stop boundaries, tool parsing, invalid models and malformed requests. GPU CI exercises operators and eager/graph parity at every enabled boundary, cold and warm fixtures, and recovery after malformed or timed-out requests. Final gate is a mixed workload soak at the highest passing offered rate on each certified card, at least two hours and 1,000 arrivals: no CUDA OOM, crash, stranded live pages or new output failures; metrics and free capacity recover after drain.
- Receipts contain revision and file hashes, exact launch recipe, GPU/driver/topology, memory, power, clocks, raw request timing events, run order, seed and failure reasons. Use external idle hosts or explicit isolated reservations. Retain negative results; after three changes inside noise on one mechanism, profile a different bottleneck. Never compare a co-resident or throttled arm with an idle control.

## Work order and first implementation batch

| Milestone | Build | Exit decision |
| --- | --- | --- |
| M0: benchmark and risk spikes | Create the standalone workspace, manifest and competitor adapters. Run CPU-only fixture checks first. Calibrate both public cards, lock the A and B baseline profiles, collect stage traces, and prove a Torch-free AWQ Marlin/FlashInfer link with one real projection and paged-attention shape. In parallel, inspect the pinned ExLlamaV3 kernel dependencies and verify the EXL3 test pack format. | Release-grade receipt format, actual memory/slot matching, working native calls and a measured headroom hypothesis. If the common pack cannot fit after the specified fallback, or an engine cannot run it, produce the support matrix before proposing any comparison claim. |
| M1: narrow complete engine | Load Qwen3-14B AWQ, establish eager exactness, expose the HTTP/CLI contract, implement scheduler state and the fixed pool, then link the optimized native kernels. Keep the eager path as a diagnostic control. | Pass CPU and GPU functional tests, exact retrieval and tools, readiness/cancel/reload, and match the tuned incumbent within 5% on short critical metrics before optimizing. Investigate mismatches before layering optimizations. |
| M2: first public result | A/B decode graphs, prefix sharing, then mixed scheduling separately. Combine passing changes and compare the stack to the strongest standalone on the same pack and card. Capture before/after figures and enable only measured shape routes. | Qualify Track A on both cards. The preview's primary performance claim requires higher mixed-load goodput than the strongest matching incumbent on at least one card, with the other card's comparison disclosed. If we only win a specific latency case, report that narrower result. No blanket claim. |
| M3: Tabby and second family | Adapt the MIT ExLlamaV3 EXL3 decode/repack code within the native wrapper boundary and validate quantized GEMM math before adding scheduling. Add the small Mistral model adapter and its template. | Measure exact EXL3 versus Tabby (B), and demonstrate engine reuse and quality on C. If the EXL3 path cannot be extracted or beats neither latency nor goodput, leave the Tabby claim off the roadmap release notes and keep the benchmark result. |
| M4: hybrid flagship and product release | Load text-only Qwen3.8 hybrid W4A16 (D). Stage recurrent state, checkpoints and MTP independently. Build clean release binaries and container images with notices, versioned model support matrix, sample commands, benchmark recipes and a rollback to the previous image. | Fast routes opt in privately, then promote only after clean-build recheck. Release docs limit the claim to the exact models, GPU classes, clock/budget settings and SLOs proven. Keep a pinned fallback engine recipe per model. |

Plan for roughly 6-10 engineering weeks to a credible AWQ preview with a focused engineer and reliable access to both GPU classes; EXL3 and hybrid delivery are separate estimates after the M0 spikes. M0 can start with CPU work. Reserve the external cards for timed work only after the fixtures and native link check pass. Run unrelated work in parallel on disjoint GPUs, but isolate each judged comparison. No cloud spend or GPU allocation has been made for this plan.

For the product pilot, package a non-root container with the CUDA userspace it needs and a standalone host binary for supported driver installations. Give testers a pinned model fetch command, a capability check and one example that both streams a reply and returns a function call. Have two independent test hosts reproduce the main result before publication. Include latency curves, memory and worst cases as well as wins, with the command needed to reproduce every figure.

**First handoff:** build a local manifest and HTTP replay harness for Track A. Its first acceptance run must send the exact same rendered fixtures to tuned vLLM and SGLang, capture native/published cache capacity and device counters, and produce a rate/latency table from the saved raw events. Then wire one real Qwen projection and one paged-attention step through Rust to pin the CUDA boundary. Do not start by porting a full serving catalog.

## Evidence

- Internal campaign: `/srv/meshify-work/projects/meshify-serving-perf/RESULTS.md`, `THEORY.md`, and the test receipts and rollback references in `best-config.json`.
- Upstream references: [vLLM](https://github.com/vllm-project/vllm/tree/v0.34.0), [SGLang](https://github.com/sgl-project/sglang/tree/v0.5.23), [TabbyAPI](https://github.com/theroyallab/tabbyAPI/tree/47281587fafbd69e50aaf77c7626f390811126b6), [ExLlamaV3](https://github.com/turboderp-org/exllamav3/tree/v1.6.7), [FlashInfer hardware support](https://github.com/flashinfer-ai/flashinfer/tree/v0.7.5.post1), and [cudarc](https://crates.io/crates/cudarc/0.19.10).

## 2026-12-18 shared-engine cache and reasoning update

- `crates/engine/src/protocol.rs` accepts LiteLLM/OpenAI extension fields and
  maps `prompt_cache_key` to the hashed cache namespace. Compatibility tests
  cover `user`, `prompt_cache_key`, `parallel_tool_calls`, `top_k`,
  `frequency_penalty`, `metadata`, and `litellm_params`.
- `crates/core/src/chat.rs` preserves prior reasoning in rendered GLM history.
  `crates/core/src/scheduler.rs` retains an exact prefix and edited-tail anchor
  for recurrent contexts above 16,384 tokens, while shorter contexts keep two
  exact snapshots. An initial HTTP regression exposed loss of the 1,024-token
  hit in the short-context case; the context-sensitive policy fixed it.
- CPU tests pass: 172 passed, 17 ignored, 0 failed. The locked native release
  build passes. Installed runtime SHA-256:
  `133fcd6c0563ef81841544cc6ec99d679bf4208b13c918cc5100b1b81491a6f2`.
- GLM is ready on the same managed three-GPU UUID placement and port 8125.
  Before the restart, aggregate service counters showed 681,728 cached prompt
  tokens over seven completed requests, zero failed requests, three peer
  edges, and zero host transport bytes. A guarded two-call synthetic request
  through the engine returned HTTP 200 with LiteLLM compatibility fields; the
  warm repeat reused 2,816/2,829 prompt tokens. The latest post-restart
  aggregate sample has 239,616 cached and 130,210 computed prompt tokens,
  three completed requests, one failed request, and one active request;
  attribution is unknown. Three P2P edges have zero host fallback. The actual
  LiteLLM gateway route remains untested. See
  `.work/runs/20261218-engine-prefix-reasoning/receipt.json` and
  `ledger.jsonl` for hashes, counters, launch state, and test evidence.
