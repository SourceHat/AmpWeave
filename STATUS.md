# Current deployment handoff (2026-12-21)

## DeepSeek Flash four-slot result (2026-12-28)

The current release build (`a9acc7dc0ad240d78f571ef4a2c1711be7a78949675cf91a3ec1468563cbee47`) passed a private four-slot smoke on GPUs 2/3/4 with FP8 KV, a `2,097,152`-token shared pool and a `524,288`-token request ceiling. Four simultaneous 192-token requests all returned HTTP 200 in `5.656 s` (`135.8` aggregate decode tok/s, `34.0` per slot); a one-slot control was `53.5` tok/s. A separate request with `498,010` prompt tokens returned `OK` in `962.4 s` at HTTP 200, exercising the near-500K path. This is a capacity smoke, not a final six-sample speed qualification. The temporary process was stopped and Qwen is ready again on GPU3/8184, GPU4/8185 and GPU2/8198. Full receipt: `.work/runs/20261227-four-slot-2326/receipt.json`.

The later high-batch sweep tested a three-slot, `1,572,864`-token pool. The
stable resident 512/512 arm measured `736` uncached prefill tok/s and `99.8`
aggregate decode tok/s. Resident 1,024 and 896-row arms OOMed; the no-resident
1,024/512 arm measured `737` prefill and `95.5` aggregate decode. The automatic
KV cap now remains fixed at the requested pool even when projections are not
resident, freeing that memory for larger batches. Qwen was restored after all
trials; the sweep details are in `PLAN.md` and `ledger.jsonl`.

The final peer-pipeline arm removes the one-slot restriction. With three slots,
1,572,864 FP8 KV tokens and no resident projections, it measured `1,108`
uncached prefill tok/s on 12,019-token prompts and `106.5` aggregate decode
tok/s across three 192-token requests. A `498,013`-token prompt returned `OK`
at HTTP 200 in `715.6 s`. This is the current winner and passes the requested
short-prefill/decode targets plus the near-500K context gate. Qwen is ready on
8184/8185/8198 after the run.

The installed shared runtime is `/srv/meshify-work/ampweave-runtime/ampweave`, SHA-256 `1282919fe052859957390b395c0cfe36fe0ea5139fc577d88631a0df2187f0e4`. Qwen loop steering for repeated completed tool calls and long reasoning segments is included in the pushed AmpWeave commit `89253ee`; legitimate polling remains exempt. DeepSeek 2.5/3.4, Qwen4 K8, and Cyber-Frost K6/K8 dashboard profiles use this runtime; the Cyber-Frost NVFP4/vLLM profile remains unchanged.

GPU8 hardware repair is complete: one TPC (two SMs) was disabled on UUID `GPU-412ba3c1-2ab6-fe93-7613-ed8882148df1`. Qwen 8181 is restored on that UUID and is ready on the 48 GiB two-slot tier with the canonical sampler defaults. The readiness receipt is in `../evidence/pex-throughput-20261221/gpu8-repaired-8181-readiness-20261221.json`. The endpoint had live external traffic (68 requests, 23 completed, 2 active, 6 queued, 37 failed at the latest readback); no Xid, CUDA, or OOM error was observed. The live-safe tool/reasoning canary passed under concurrent traffic; do not add GPU-specific UUID logic to AmpWeave.

# Implementation status - 2026-11-25

## Current shared-engine update - 2026-12-18

The shared AmpWeave runtime now accepts LiteLLM/OpenAI compatibility fields,
uses `prompt_cache_key` to scope prefix reuse, preserves prior assistant
reasoning in rendered GLM turns, and retains an exact prefix plus a 4,096-token
edited-tail anchor for long recurrent contexts. Short contexts keep two exact
snapshots so generated-turn reuse is not displaced. The installed binary is
`/srv/meshify-work/ampweave-runtime/ampweave`, SHA-256
`133fcd6c0563ef81841544cc6ec99d679bf4208b13c918cc5100b1b81491a6f2`.

The GLM profile is ready on port 8125, using three UUID-selected GPUs, a
524,288-token context, four slots, and the existing P2P transport. A guarded
two-call synthetic smoke accepted the LiteLLM extension fields and reused
2,816 of 2,829 prompt tokens on the warm repeat. The latest aggregate sample
shows 239,616 cached and 130,210 computed prompt tokens, with three completed,
one failed, and one active request. Client attribution is unavailable; request
logs are disabled. The three peer edges have no fallback or host bytes. Before
restart, the previous shared binary recorded 681,728 cached prompt tokens over
seven completed aggregate requests with zero failures. The CPU suite passed
172 tests, with 17 ignored; the release build passed. The evidence and ledger
are local at `.work/runs/20261218-engine-prefix-reasoning/`.

Native execution and the first private serving screens have run on the CMP.
The full baseline tuning, exact Marlin parity and release gates remain open.
See [CMP results](CMP_SCREEN.md) for the measured table and [session
handoff](HANDOFF.md) for the restart point. The raw receipts are in
`.work/runs/20261125-cmp0`.

The repository's build and benchmark tools are now Rust. The native inputs
staged by `ampweave-tools` matched the previous pinned tree byte for byte,
including its notices. The rebuilt server passed the Qwen3-4B projection,
paged attention, and 8K retrieval checks on a 64 GiB CMP. The compact
checkpoint seal matched the previous seal, and all three comparator
dependency receipts matched. A live vLLM diagnostic matched reference
prompt IDs, passed the code and tool requests, rejected scored replay
with peer GPUs active, and shut down cleanly. See `.work/rust-tools-verify`
for the local verification receipts.

- Real 4B AWQ, 14B AWQ and EXL3 projection and FlashInfer attention probes
  passed on the 74-SM 64 GiB CMP at 250 W. Device calibration measured about
  1.59 TB/s of copy read plus write traffic and 172 TFLOP/s of BF16 GEMM.
- The standalone EXL3 server passed 32K retrieval, the four-slot wave,
  and a native function call on the CMP at 49,152 FP16 KV tokens.
  Keeping its output head resident improved decode by 3.2-4.7% in
  two internal pairs and saved 384 MiB at the sampled peak. The
  opt-in single-row attention GEMV raised C1 decode another 15-17% in
  two development pairs and matched the held-out and serving checks.
  Using reconstructed MLP tiles directly in single-row projections
  raised decode another 33% in two integrated pairs and passed
  held-out output and serving checks. An idle chunk of
  1,024 rows raised 8K prefill 30-32% and the combined trace kept both
  gains. The diagnostic mixed-load replays still missed the latency gates.
  The opt-in batched MLP also raised fixed-width decode by 17-26% with
  two to four active requests. Mixed prefill still uses the existing
  projection path.
  The direct Tabby comparison remains open.
- The 4B runner completed exact retrieval at its 8,192-token boundary and
  the two-request smoke. The 14B AWQ Marlin runner with device greedy
  selection passed 32K retrieval, the four-slot wave, native function calls,
  and short cold and warm replays. It drained after a streaming disconnect,
  repeated the same sampled output at a fixed seed, and returned HTTP 400
  for a request over the context limit.
- vLLM and SGLang both allocated 49,152 BF16 KV tokens for four slots and a
  32,768-token context on the same 64 GiB CMP. Their runtime page sizes were
  64 and one token respectively. SGLang needed the process-local CUDA/glibc
  shim. Its native function check passed separately from the rendered timing
  route. Tabby loaded the pinned EXL3 pack with the configured FP16 cache
  and served the 49,152-token capacity and full 32K retrieval. Its live
  metrics showed four active requests, and its native function call passed.
- The three incumbents completed 23/23 in their 0.125 requests/s diagnostics.
  Each observed five full warm hits and two partial misses, and none met
  the warm p95 first-token limit. The isolated vLLM 1,024-row tuning run
  was interrupted by another GPU job and is excluded. These observations
  do not establish a competitor speed ratio.
- On the 2K fixed-step internal traces, the experimental Marlin projection
  raised decode from roughly 3.3 to 67 tokens/s and 8K prefill from roughly
  1,145 to 2,477 tokens/s relative to the eager diagnostic path. The first
  differing greedy IDs were at output positions 164 (code) and 47 (prose).
  The other eight traced cases matched. The eager reference also matched
  vLLM's first 16 IDs on the two decode inputs and all eight on both prefill
  inputs. Marlin stays opt-in.
- On the same experimental Marlin path, GPU greedy selection preserved
  every ID and stopping decision on all ten fixtures across two pairs.
  The C1 decode median per case rose by 5.4% to 7.3%. This is a development
  result; peer GPU activity prevents a release qualification from these loads.

All three snapshot checksums and tensor layouts are sealed. The Qwen 4B
checkpoint uses FP16 AWQ scales; the 14B uses BF16 scales. Transformer
reference checks cover both AWQ fixture sets and the EXL3 mixed set. The
loader rejects overlapping shard spans; the CPU tests cover page
ownership, API behavior and SSE failures. CUDA 13.1 builds the native
kernels for both SM80 and SM120. The RTX targets have not been tested.

In a later CMP screen, vectorized AWQ unpacking preserved the eager path's
greedy tokens and moved 2K C1 decode from about 3.25 to 18.9 tok/s. Cold 8K
prefill moved from 1.1-1.2K to about 3K tok/s. Both matched pairs sampled
the same VRAM peak. Full precision cuBLAS reductions and a different
small-batch tile did not resolve Marlin's greedy differences. See the
[CMP notes](CMP_SCREEN.md) for the measurements and discarded RoPE test.

An opt-in resident AWQ weight budget gave another 8.9-9.8% of C1 decode
in two development pairs at 20,804 MiB sampled peak. The scheduler now
reclaims idle tail pages without dropping the shared prefix head.
A deliberately small pool reproduced the old admission timeout and
served the same requests with the fix. The two changes also passed
held-out traces and the full-budget 32K/four-slot/tool smoke together.
The scheduler also leaves idle prefixes in place when a waiting request
cannot fit even with those pages reclaimed. A live EXL3 test with a
small pool retained 512 tokens for a returning request and returned
the same output. See the cache pressure results in `CMP_SCREEN.md`.

The 14B model uses five query heads per KV head. The regular FlashInfer
decode dispatcher at the pinned revision does not support that group
size. The runner uses its causal paged prefill operator for one-row
decode as well as prefill. The default full runner retains the eager
dequantization and cuBLAS projection path.

Allocated KV alone is 2.25 GiB for compact at 16,384 tokens, and 7.5 GiB for
either 14B lane at 49,152 tokens (6.25 GiB at the shared fit fallback).
These are byte counts from the model geometry. The comparator launchers
retain sampled peak usage and power under their stage directories.
The next performance checks are isolated rate-boundary runs, the warm
prefix retention path and exact fast-path parity. There is no release or
qualified win against vLLM, SGLang, or Tabby.

The CMP runs use locks on the two released GPU UUIDs. Recheck device
ownership and peer activity before starting another run.

Two native EXL3 projection experiments at 258 rows are recorded in
[CMP results](CMP_SCREEN.md#exl3-mixed-projection-probes). Overlapping
reconstruction and GEMM was exact but moved too little of the mixed
turn. Keeping reconstructed tiles in shared memory and multiplying
without split accumulation was exact but slower than cuBLAS.
Larger attention tiles reduced mixed forward time but changed generated
prose. The faster path remains in local diagnostics while the
eligibility and output parity checks continue.
