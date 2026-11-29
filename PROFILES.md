# Private CMP serving profiles

`meshify-engine serve` selects the tested 4 GiB residency recipe for the
pinned 14B AWQ and EXL3 packs on a 64 GiB, 74-SM CMP 170HX. This requires
32,768 context tokens, four slots, 49,152 KV tokens, and a 256-row mixed
chunk. Both recipes stay under the existing 22 GiB cap.

| Pack | Projection | Idle chunk | Resident weight budget |
| --- | --- | ---: | --- |
| Qwen3 14B AWQ | Eager | 512 rows | 4,096 MiB additional BF16 MLP weights |
| Qwen3 14B EXL3 | EXL3 multi-row | 1,024 rows | 4,096 MiB net additional FP16 MLP weights |

Both profiles use device selection for greedy batches. Sampling still uses
the logits path. EXL3 releases packed copies of resident matrices after
reconstruction; `meshify_exl3_resident_prefill_batches_total` counts prefill
batches that use resident weights.

To select either profile, point `serve` at its pinned snapshot and pass
`--max-context 32768 --max-running 4 --kv-tokens 49152` on the released
CMP UUID. Leave the residency flags unset. The profile fills in the tested
projection, idle chunk, and greedy settings. An explicit incompatible
projection or idle chunk, the EXL3 wide prefill option, a different board,
or a smaller profile leaves residency off unless the applicable manual
option is supplied.

Use `--awq-resident-mib 0` or `--exl3-resident-mib 0` to select the
eager reference for the respective pack with other settings omitted.
Explicit budgets and projection options are honored, with the existing
hardware, shape, and memory checks. `trace` remains eager with zero
residency by default. Pin the projection, residency, and chunk settings
in comparison recipes so later default changes cannot change the control.

In the fixed decode comparisons, 4 GiB improved AWQ by 3.2-3.5% and EXL3
by 2.9-3.3% over their 3 GiB controls. The tested residency builds passed
parity and lifecycle checks with sampled peaks of 21,796 and 21,670 MiB.
See [AWQ residency](CMP_SCREEN.md#resident-awq-weights) and
[EXL3 residency](CMP_SCREEN.md#more-net-residency-under-the-memory-cap).
Both automatic profiles on the merged build reproduced the sealed cold
8K reply and shut down cleanly. Sampled peaks were 21,796 MiB for AWQ and
21,668 MiB for EXL3. Local receipts are in
`.work/runs/20261128-residency-defaults/`.
The timing runs were peer-present and unscored. The
[same-pack release gates](APPROVED_PLAN.md#benchmark-and-qualification)
still apply.
