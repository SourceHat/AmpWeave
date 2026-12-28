# Current deployment handoff (2026-12-21)

## Pre-release API and capability work (2026-12-28)

The shared AmpWeave API work is documented in `docs/open-source-release-plan.md`
and `docs/pre-release-worktree-inventory.md`. Chat and Responses now expose
capability flags from `/v1/models`, accept JSON object/schema formats, preserve
tool calls, and reject unsupported image/video content with explicit 400
errors. JSON normalization covers common object, array, enum, union, and
required-property schemas and is documented as post-generation validation.

The no-CUDA target passes 60 library tests, 5 binary tests, and 7 integration
tests; the core library passes 114 tests with 4 ignored benchmarks. The native
feature check passes in `target-open-source-plan`. Strict Clippy remains blocked
only by lint findings in the dirty Mistral files, which are intentionally kept
isolated from this shared work. Step 6 remains held: no release build, license
switch, artifact generation, or publication was performed.

## DeepSeek Flash restart point (2026-12-28)

The four-slot aggregate-KV smoke is complete on the current release build. It used GPUs 2/3/4, FP8 KV, `2,097,152` physical tokens, `524,288` context and four active slots. Four 192-token requests returned HTTP 200 in `5.656 s` (`135.8` aggregate decode tok/s); a one-slot control was `53.5` tok/s. A `498,010`-token prompt returned `OK` in `962.4 s` (HTTP 200). This establishes capacity and near-500K handling, while the speed result remains a one-wave smoke. The temporary process is stopped and Qwen is restored and ready on 8184/8185/8198 (GPUs 3/4/2). Receipt: `.work/runs/20261227-four-slot-2326/receipt.json`.

The high-batch follow-up used the new release `ab32cb488f1f858262e64a4cc530445a7b8b686e340150fc69afcd8d739731b9`. Three slots with a `1,572,864`-token FP8 pool and resident 512/512 chunks were stable at `736` uncached prefill tok/s and `99.8` aggregate decode tok/s. Resident 896 and 1,024-row arms OOMed; no-resident 1,024/512 was stable at `737` prefill and `95.5` aggregate decode. Keep the four-slot resident 256-row profile for full-context capacity unless a later kernel change changes this boundary. Qwen is restored on GPU3/8184, GPU4/8185 and GPU2/8198.

The final winner is release `b533bf4c03d5f2291e6abfbb6531576429299b043d5bc523dba4cc1958e8d272`: three slots, a `1,572,864`-token FP8 pool, no resident projections and peer pipelined prefill. It measured `1,108` tok/s on uncached 12K prompts and `106.5` aggregate decode tok/s for three 192-token requests. A `498,013`-token request returned `OK` at HTTP 200 in `715.6 s`. The multi-slot pipeline change is in `serve_deepseek.rs` and `pipeline.rs`; CPU tests pass 55/65. Qwen is restored and ready on 8184/8185/8198.

The installed shared runtime is `/srv/meshify-work/ampweave-runtime/ampweave`, SHA-256 `1282919fe052859957390b395c0cfe36fe0ea5139fc577d88631a0df2187f0e4`. Qwen loop steering for repeated completed tool calls and long reasoning segments is included in the pushed AmpWeave commit `89253ee`; legitimate polling remains exempt. DeepSeek 2.5/3.4, Qwen4 K8, and Cyber-Frost K6/K8 dashboard profiles use this runtime; the Cyber-Frost NVFP4/vLLM profile remains unchanged.

GPU8 hardware repair is complete: one TPC (two SMs) was disabled on UUID `GPU-412ba3c1-2ab6-fe93-7613-ed8882148df1`. Qwen 8181 is restored on that UUID and is ready on the 48 GiB two-slot tier with the canonical sampler defaults. The readiness receipt is in `../evidence/pex-throughput-20261221/gpu8-repaired-8181-readiness-20261221.json`. The endpoint had live external traffic (68 requests, 23 completed, 2 active, 6 queued, 37 failed at the latest readback); no Xid, CUDA, or OOM error was observed. The live-safe tool/reasoning canary passed under concurrent traffic; do not add GPU-specific UUID logic to AmpWeave.

Mistral 5 Nano has four Meshify native/experimental profiles for FP16, FP8 and
NemoSand variants, all using the installed runtime
`ampweave-mistral5-native-d87deff` (SHA-256
`c660536e5f0047f758c7580b09ca1f1a21a371b15ae17ec824e321be5b4d9365`) from
AmpWeave commit `d87deff`. The public `mistral5-mxfp4-parser` work includes a
native AmpWeave GGUF loader, packed MXFP4/Q2_K/Q8_0 projection path, hybrid
residual, GDP, attention, latent-MoE and dense-FFN forwarder, request state
snapshots, Mistral chat style, and the `serve-mistral5` command. It has no GPU
UUIDs, Meshify paths, or fixed concurrency policy and has no DwarfStar
dependency.
Tekken tokenizer IDs now match the DwarfStar reference for the checked prompts;
Q2_K dispatch, Mistral residual/GDP/MoE equations, Mistral settings markers and
native KV page budgets are fixed. The native path still needs vision/MTP,
GPU-resident batched prefill/decode work, direct greedy parity and throughput
qualification before either Meshify profile is promoted. Current direct GPU0
smoke is functional but far below DwarfStar throughput because the reference
runner synchronizes each projection through the host.
NemoSand sidecar primitives and four disabled experimental Meshify records now
exist, but their donor-tokenizer bridge and benchmark qualification remain
explicitly experimental.

# AmpWeave development handoff

The `SourceHat/AmpWeave` repository provides the `ampweave`,
`ampweave-tools`, and `ampweave-replay` commands. The project license is
still undecided.
For Inkling and the checkpoint converter, see [AmpWeave v1](docs/ampweave-v1.md).

## Current restart point - shared cache and reasoning fixes

The latest shared native runtime is installed at
`/srv/meshify-work/ampweave-runtime/ampweave` with SHA-256
`133fcd6c0563ef81841544cc6ec99d679bf4208b13c918cc5100b1b81491a6f2`.
Twenty installed AmpWeave profiles resolve to that same executable; no
per-profile settings, LiteLLM, routing, or Cyber-Frost jobs were changed.
GLM-5.3 Flash is managed by Meshify job
`glm-5-3-flash-mtp1-tp3-1797567550703671041` on port 8125 and UUIDs
`GPU-9fa6e5f8-29ef-d986-0bf0-4a369234a462`,
`GPU-50e7f231-f4f6-0ffe-fc8e-72abad13cb1c`, and
`GPU-f4618417-2477-e7ad-93f5-73312528df67`. It reports ready with 524,288
context tokens, four slots, and three P2P edges with no host fallback.

The engine now accepts unknown LiteLLM/OpenAI extension fields and maps
`prompt_cache_key` into the cache namespace. Its shared chat renderer keeps
earlier reasoning in follow-up turns. Long recurrent contexts retain one exact
snapshot and one edited-tail anchor; shorter contexts retain two exact
snapshots. This context-sensitive retention fixed an integration regression
that otherwise lost the expected 1,024-token short-context hit.

`meshify-background -- cargo test -p ampweave-core -p ampweave` passes 172
tests (17 ignored), and the locked native release build passes. A guarded
two-call direct-engine smoke accepted LiteLLM extension fields and reused
2,816 of 2,829 prompt tokens on the repeated request. At the latest aggregate
sample there are 239,616 cached and 130,210 computed prompt tokens, three
completed requests, one failed request, and one active request; attribution is
unknown and raw request logs are disabled. The three P2P edges report no host
fallback. The earlier binary showed 681,728 cached prompt tokens over seven
completed aggregate requests before replacement. The actual LiteLLM gateway
route has not been tested separately. See the local receipt and ledger in
`.work/runs/20261218-engine-prefix-reasoning/` before further serving tests.
Do not restart the current job while its request is active.

## Open tool-interruption triage - 2026-12-18

The user reports repeated `[Tool use interrupted]` messages after the engine
update. That literal does not occur in AmpWeave source. `failed_total` is not
reason-coded; it includes abandoned/disconnected streams, admission rejection,
and worker/output failures. Request/response logging is disabled.

Read-only route checks found `http://127.0.0.1:8000/glm/health` returns 200,
but `http://127.0.0.1:8000/health` and port 8104 return 503. HAProxy sends the
default route through the Qwen compatibility proxy. Its root-published
`/run/meshify-model-tool-proxy/upstreams` file contains only port 8123, last
updated Dec 7, and nothing listens there. This is a stale default/Qwen
compatibility route, not evidence that every replica port must be live; do not
point that default route at GLM or rewrite LiteLLM without confirming which
model group and API base the client uses.

At 2026-12-18 04:55:29 UTC, aggregate GLM metrics were 25 requests, 20
completed, 4 failed, 1 active, 2,834,944 cached prompt tokens, and 141,505
computed prompt tokens. No cause/client attribution is available. Leave the
active request and service running. Next isolate whether the affected client
uses the healthy `/glm/` path, the default HAProxy route, or port 8104; then
test one tool-call stream on the correct route only after the active request
drains.

The results below are from the first Qwen CMP session on 2026-11-25. Start with
[status](STATUS.md), [CMP results](CMP_SCREEN.md), the [approved
plan](APPROVED_PLAN.md), and the exact pins in
[`configs/pins.json`](configs/pins.json).

## What is verified

- Native CUDA 13.1 code built for SM80 and SM120. Real AWQ and EXL3 projections
  and paged attention passed on a 64 GiB CMP. The 4B runner passed compact
  retrieval and two-request smoke; the 14B candidate passed 32K retrieval,
  the four-slot wave, native tools, cancellation, and seeded sampling.
- Marlin accelerated the eager reference, but changed a greedy token at
  position 164 on code and 47 on prose. Keep `--projection marlin` opt-in.
  Within that Marlin path, `--gpu-greedy` preserved every traced ID and
  stopping decision in both pairs and raised C1 decode by 5.4-7.3%.
- All three incumbent diagnostics completed 23/23 requests at 0.125 req/s.
  Each had five full warm hits and two partial misses, and missed the
  1.50 s warm p95 TTFT limit. Other GPU activity interrupted the isolated
  vLLM 1,024-row sweep. None of these runs qualifies a competitor win.

## Where the evidence lives

All paths below are relative to `.work/runs/20261125-cmp0/`.

| Evidence | Location |
| --- | --- |
| Device calibration and native checks | `calibration.json`, `probe-awq4.json`, `probe-awq14.json`, `probe-exl3.json`, `marlin-515-probe.json` |
| Whole-model parity and decode pairs | `awq14-trace-cases.jsonl`, `engine-traces/eager-vs-marlin.json`, `engine-traces/marlin-greedy-diff.json`, `engine-traces/marlin-greedy-diff-2.json` |
| Mixed diagnostic receipts | `off-mining/vllm-control/mixed-0125/`, `off-mining/sglang-glibc/diagnostic/awq-dev-0125/`, `off-mining/tabby/diagnostic/exl3-dev-0125/` |
| Native HTTP checks | `gpu1-compact/`, `gpu1-compact-wave/`, `meshify-marlin-greedy/diagnostic/`, `meshify-marlin-greedy/lifecycle.json` |

The `off-mining` directory name does not establish isolation. Read the
workload receipts and the run status. The model snapshots, checksum seals,
fixtures, and staged comparator recipes remain in `.work/`. Git ignores
this machine's `.work/` tree; preserve it for the local restart.

## Restart point

1. Confirm GPU ownership and host isolation. At the final check, ports
   18120, 18121, 18122, and 18125 had no listeners; GPUs 0-1 had no compute
   jobs, GPUs 2-5 were mining with a 180 W cap, and GPU 6 was training.
   Recheck those assignments before scheduling.
2. Rerun the AWQ baseline on one isolated 64 GiB CMP with fresh locked loads.
   Keep the 32,768-token context, four slots, 49,152 physical KV tokens, and
   22 GiB cap. Use the 40,960-token fit fallback only for every arm of a
   affected 14B comparison. AWQ uses BF16 KV; EXL3 uses FP16 KV and 256-token
   pages. Keep the two weight tiers separate.
3. Use the observed warm misses to guide prefix retention work, and use the
   first divergent output IDs to investigate Marlin parity. On this host
   stage SGLang with `--cuda-glibc-shim`. `ampweave-tools sweep` aborts scored runs
   if other GPUs become active; `--diagnostic-peers` produces unscored receipts.

The later [CMP diagnostics](CMP_SCREEN.md#exact-awq-eager-unpacking) are
under `.work/runs/20261125-marlin-parity/`. Vectorized eager AWQ unpacking
passed held-out greedy parity and the 32K/four-slot HTTP smoke.
Full-precision cuBLAS reduction and a larger Marlin decode tile did not
resolve the first differing IDs. The rounded RoPE table did not improve
timing reliably. Keep Marlin opt-in.
The opt-in `--awq-resident-mib 3072` path and idle-tail eviction fix
passed the combined 14B smoke. See `dense-correct-*`,
`prefix-pressure-matched/`, and `resident-http/` under the same run root.
Nsight captures under `profiles/` identify AWQ unpacking as the largest
remaining eager kernel cost.
Native EXL3 now passes retrieval and the four-slot wave at the planned
allocation. The resident EXL3 head passed the held-out traces and the
same HTTP smoke. Check `exl3-head-holdout-comparison.json` and
`exl3-head-http/` in the run root before the next same-pack comparison.
The SM80 `--projection exl3-attention` candidate passed the exact greedy
checks and the same serving smoke. Decode improved in both pairs; cold
prefill remained within drift. The fused MLP and fully fused paths failed
greedy parity. Use `profiles/exl3-attention-kernels.csv` as the starting
point for work on reconstruction.
The original-basis MLP dot path and 1,024-row idle prefill passed their
individual trace checks and kept both gains in the combined EXL3 trace.
See `exl3-single-row-holdout/`, `prefill-chunk-confirm-exl3/`, and
`exl3-stack/`. Read the local `NEXT.md` and worker receipts before
starting another GPU load.
Use `--projection exl3-multi-row` for the opt-in batched MLP on SM80.
The fixed-width and mixed replay receipts are under
`exl3-multirow-confirm-c{2,3,4}/` and `exl3-multirow-mixed-0125-*/`.

The public gates remain open: qualified wins over all three incumbents on the
64 GiB CMP and the RTX 5090, plus separate qualification of the 48 GiB CMP
and RTX 5060 Ti. Neither RTX target has been tested.
