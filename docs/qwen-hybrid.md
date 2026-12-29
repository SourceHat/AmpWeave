# Qwen hybrid text

The experimental runner reads dense Qwen3.5 EXL3 packs, including the
Qwen3.8-27B layouts. It uses the saved projection tiles, an FP32 gated delta
state, and a shared paged Q8 cache. The engine saves recurrent state only
at full cache pages, and restores it before running the remaining prompt.

`ampweave inspect-hybrid --model-dir MODEL` checks each text tensor header
and reports the cache and recurrent state size. Add `--snapshot-lock LOCK`
to verify the payload too. Serving requires that lock, the
`--experimental-hybrid-text` flag, and explicit context, cache and slot
settings. The engine accepts a selected UUID in `--device` or a single UUID
in `CUDA_VISIBLE_DEVICES`. Use `--vram-limit-mib` to bound allocation.

SenseNova Loop checkpoints with 16 query heads, four KV heads, and a head
width of 256 can select packed KV storage with `--hybrid-q6-cache`. Use
this with `--experimental-hybrid-text` and leave `--hybrid-q8-prefill`
unset. Q8 remains the default. The CUDA test verifies causal attention
across shuffled pages and after prefix restore; full model fit depends on
the checkpoint, cache pool, and available VRAM.

For Qwen text, `--stream-weights` hashes the original shards while uploading
weights in file order. The model becomes ready only after every sealed
digest passes and warmup succeeds. The size check includes the packed and
dense vocabulary heads if both coexist briefly during startup.

This runner serves text and uses the pack's embedded draft layer when
started with `--mtp-depth N` (1 through 3). The target verifies every
greedy proposal. Sampled batches use target-only scoring. An alternative
`--mtp-rewind` rejection path saves recurrent checkpoints during
verification, avoiding repeated target passes at the cost of more VRAM.
This experimental path is distinct from the qualified
[Qwen4 MoE runner](serving.md#speculative-decoding). It has no corresponding
end-to-end release result.

For a SenseNova Loop pack with a matching visual tower, add
`--hybrid-vision` to `--experimental-hybrid-text`. The snapshot lock must
include `preprocessor_config.json`. Projection defaults to CPU; use
`--vision-device cuda` to keep the image tower on the GPU. This path
does not enable images for arbitrary dense Qwen packs, and SenseNova Loop
does not use the Qwen MTP head.

Hybrid chat follows the model's reasoning template. Set
`enable_thinking: false` or `reasoning_effort: "none"` for direct answers.
The API returns reasoning separately from visible text and accepts the
Qwen XML tool-call format, converting parameters to the types declared
in the tool schema.

The baseline reconstructs EXL3 projections into one shared scratch
buffer and uses cuBLAS. The opt-in
`--hybrid-mul1-decode` kernel avoids that reconstruction buffer for one-row
Mul1 projections. `--hybrid-packed-head` keeps supported Mul1 vocabulary
weights packed while producing FP32 logits, trading a larger row scratch
buffer for smaller permanent weight allocations. Both options are
experimental; measure them against the dense path at the serving geometry
you intend to use.

`--hybrid-mul1-batched` tries a packed FP16 projection when a forward
pass has two to eight rows and the weight uses the supported Mul1
layout. It reconstructs each tile once for up to four rows and uses
the existing dense workspace for FP32 partial sums. Other shapes keep
their existing path. The option is off by default pending whole-model
correctness and throughput comparisons.

The original dense Qwen3 and Inkling backends remain separate.
