# AmpWeave development handoff

The engine is AmpWeave, with the `ampweave`, `ampweave-tools`, and
`ampweave-replay` commands. The private repository uses the original
`SourceHat/meshify-engine` URL. The project license is still undecided.
For Inkling and the checkpoint converter, see [AmpWeave v1](docs/ampweave-v1.md).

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
