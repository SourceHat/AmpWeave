# Exact text sampling

For startup switches and target-only comparisons by model family, see
[speculative decoding](serving.md#speculative-decoding). The optimization
experiments below use specific weights and workloads. Use the
[hardware results](model-support-matrix.md) for current API coverage.

The sampler validates logits before using them. Greedy selection returns the
first maximum. Positive-temperature sampling orders tokens by descending
logit and then ascending token ID for equal score bits. The reference
computes the weights in FP64 and subtracts them in that order from a single
random draw scaled by the retained mass.

For `top_p=1`, the sparse path can skip evaluating the low-weight tail.
It sorts the head and finds the first crossing at both ends of a range
that bounds the reference total. It uses the result only when both ends
cross at the same token.

The dense path groups weights by the high bits of the same ranking key.
It computes weights with the reference formula, estimates which group
contains the draw, and sorts only the tokens in that group. Grouped sums
can round differently from the reference. The starting interval includes
the rounding error from the grouped and sorted sums, the multiplication
by the draw, and the sequential subtractions before the group. Its
margin is `16 * f64::EPSILON * (vocab + 2) * total`: the weights are
nonnegative, at least one is one, and token IDs fit in 32 bits.

Each subtraction is monotone in the starting point. If the lower bound
is nonnegative on entry to the group, earlier tokens cannot have won.
The sampler then runs the reference subtractions on both interval
endpoints. It accepts only the same first crossing on both ends and
only while the reference is guaranteed to include that token. The
second condition covers totals that stop advancing when the tail is too
small to change the rounded sum.

Too little spread, overly large groups, and ambiguous draws use the
reference. A successful shortcut commits one random draw; on fallback
the reference can replay that draw from the unchanged generator state.
Neither shortcut changes the requested distribution or the seed
sequence.

The sparse nucleus path applies to any text model. On AVX2 it finds
the retained scores eight at a time. A score delta is computed in
FP32 before promotion to FP64, so comparing it with the greatest
FP32 value at or below the cutoff selects exactly the same scores
as the scalar comparison. Both paths retain ID order before sorting.
For an otherwise ambiguous boundary, if every omitted weight rounds
to zero, the sorted head sum gives the exact nucleus boundary.
Rows that cannot be certified use the existing bounded or full sort.

Run the CPU fixture with:

```sh
cargo test --locked --release -p ampweave --lib dense_bucket_cpu_benchmark \
  -- --ignored --nocapture --test-threads=1
```

It compares seeded choices and timings for synthetic score shapes.
It does not measure GPU inference, transfers, or end-to-end throughput.

## Native Qwen4 MTP

When `serve-qwen4` is configured with `--mtp-depth`, positive-temperature
decode can use the original MTP block. The drafter proposes a path
greedily. The target still samples each visited position with the
request's temperature, top-p and generator. On a mismatch, the engine
emits the target sample and rolls the model state back to the accepted
prefix. It does not draw from scores after a mismatch or an end token.
The request can bypass drafting with `speculative_decoding: false`.

Add `--prompt-lookup` alongside `--mtp-depth` to try an exact
eight-token match in each request's own prompt before running
MTP. A miss uses the normal neural draft. The target still
verifies each proposal, and the request's output, context and
page limits still apply. The lookup index keeps several positions
per bucket so collisions lose fewer useful matches. It uses 32 KiB
at 4K prompt tokens, 1 MiB at 128K, and 8 MiB at one million.
The index is allocated only for a request using lookup and is
discarded with that request.
One host helper starts the index after admission, alongside prefill.
If the index is still being built at decode time, the request can
use its normal MTP fallback immediately. Queued work holds weak
references to the prompt and result, so it cannot keep cancelled
requests alive.

In six 128K restore brackets, time spent preparing the first decode
step fell from 1.98 ms to 0.84 us at one request and from 7.88 ms to
2.92 us at four. Every index was ready for the first step. The short
four-request replay gained 1.53% in total decode throughput. An 8K
cold check also matched. All 31,784,960 checked logits, sampled tokens,
and prompt proposal counts matched.

`ampweave_prompt_lookup_proposed_tokens_total` counts the
lookup subset of the existing draft proposal total.
An SM80 HTTP test matched the replies with drafting disabled
for ordinary chat, copied text, four concurrent requests, and
restored prefixes. Closing a stream released its slot, and the
next request matched its control. The separate synthetic 32K
replay measured 9-10% faster single-request decode; the HTTP
test checked behavior and did not measure throughput.

Use `--mtp-depth 2 --prompt-lookup-depth 4` to try more
lookup tokens without raising MTP depth. An eight-token
match stays at the MTP depth; an exact sixteen-token
match at the same position can use the wider verifier.
The worker still fits the actual proposal counts to its
available batch rows and the request's page and output limits.
Against two-token lookup in the synthetic 32K replay,
this gained 14.7-17.9% at one request and 7.5-8.5%
at four, with identical checked logits and generated tokens.

`--mtp-depth 2 --prompt-lookup-depth 8` can use up to eight proposals
after an exact 32-token match. Shorter matches keep the depth-two and
depth-four paths. The target verifies every proposal. The wider path
adds about 1.9 MiB of recurrent replay storage per live request on
Qwen4-35B-A3B, in addition to any larger score buffers.
After a 32K prefix restore, copied-text decode reached 227 tok/s
versus 207 (10.1% paired, six wins). At four requests the paired gain
was 2.3% with three wins in six. Fresh continuations used no wide
rounds and stayed within timing variation. All checked sampled
outputs and logits matched; a separate recurrent probe confirmed
exact rollback at all eight rejection positions. These timings
were measured on SM80 and do not establish a generated-history gain.

When lookup is wider than MTP, the same four-entry buckets keep
distinct longer contexts. Lookup prefers the longest exact match;
the newest occurrence wins ties. The index uses the same memory.
At fixed depth eight after a 32K restore, copied-text decode gained
9.4% for one request and 9.0% for four. Selected cases where a newer
short match hid an older long one gained 17.5% and 15.6%. The fresh
controls stayed within measurement variation. All 66,549,760 checked
logits and 3,685 timed output tokens matched.

In a 128K copied-text replay, the larger index raised single-request
decode from 139 to 179 tok/s (+24.5% paired; six wins). Fresh-text
timings stayed within measurement variation. All 2,340 generated
tokens and 29.8 million checked logits matched. The index took
about 1.6 ms to build for 128K tokens in the standalone CPU test.

Add `--generated-lookup` to also look for exact matches in the current
reply when prompt lookup misses. For example, use
`--mtp-depth 2 --prompt-lookup-depth 4 --generated-lookup`.
The history holds the last 4,096 committed decode tokens and its index,
32 KiB per request. It is released with the request and is never part
of a saved prefix. The history size does not limit reply length.
`ampweave_generated_lookup_proposed_tokens_total` counts these proposals
separately from prompt matches. Both use the normal target verifier.

On intentionally repetitive outputs, an SM80 replay against prompt
lookup alone gained 51.6% at one request and 47.7% at four, with all
sampled outputs matching. Ordinary prompts made no generated proposals
in that replay; those timings were inconclusive.
The serving test matched target-only replies for ordinary chat,
sampled and greedy repetitions, code, four concurrent requests, and
repeated and extended prefix restores. The code example used ten
generated proposals in a 112-token reply. Cancelling a stream with
lookup active released its state and left the next reply unchanged.

The recurrent convolution saves the original inputs for possible
partial acceptance while those inputs are already in use. The saved
values and checkpoint layout stay the same, and rollback replays
only the accepted rows. This avoids separate device copies for
each verification lane in each recurrent layer.

Multiple requests that need to replay accepted draft inputs can
run the recurrent state updates together. This reduced the
isolated eight-request rollback from 1.40 to 0.67 ms. Sampled
decode at eight requests gained 0.52% paired after a 32K prefix
restore, with exact outputs and draft rounds. Single requests
retain the same replay path.

At depth two on the original 5.0 bpw Qwen4-35B-A3B EXL3 checkpoint,
one CMP 170HX went from 27.7 to 52.7 generated tok/s for one request
and 82.2 to 126.2 aggregate tok/s for four at temperature 0.6 and
top-p 0.9. These are short decode medians versus the faster of two
sequential target controls. All 40 sampled lanes across both tested
sampling settings matched their sequential token IDs.

With SM80 prefetch and thin projections enabled, Qwen4 can compute
the shared expert gate in one extra tile of the router projection.
The weights and FP32 accumulation order stay the same. In matched
depth-two sampled replays on the current engine, one request rose
from 110.5 to 122.9 generated tok/s, four from 280.4 to 303.2, and
eight from 399.0 to 433.4 aggregate tok/s. All 78 output lanes and
their draft rounds matched. These short replays used rotated Q8 KV
and took the faster neighboring run as each control.

After restoring a shared 131,072-token prefix into independent
requests, the same option raised decode from 102.6 to 113.6 tok/s
for one request and from 230.9 to 246.8 aggregate tok/s for four.
Each width won six paired brackets. All 7,449,600 continuation
logits checked before sampling, all 30 output lanes, and their
draft rounds matched. The test generated 16 tokens per lane.
The allocated context was 1,048,576 tokens; the restored prompt
was 131,072 tokens.

The SM80 path also batches the dense shared expert's gate and up
projections. For the narrowest and widest eligible panels, it
applies SwiGLU to the same rounded FP16 values in the projection
kernel. With the router optimization enabled in both arms, warmed
sampled decode gained 2.7%, 2.0%, and 1.6% at one, four, and eight
requests respectively. All 78 lanes and draft rounds matched.

SM80 also batches the routed EXL3 gate and up projections
for panels of 5 to 128 rows. Both banks reuse the source
input loads and still apply their own scales and rotations.
The up inputs borrow existing expert scratch. With the
current engine and a shared 32K prefix restore, four requests
rose from 277.6 to 287.3 generated tok/s (3.52% paired). After
warming both arms, eight requests rose from 404.2 to 412.8
aggregate tok/s (2.04% paired; all six brackets). Checked
logits, sampled outputs and draft rounds matched.

For 4 to 128 rows on the same SM80 Qwen4 EXL3 path, the routed
down projection uses a two-stage tile and preserves the original
K32 accumulation order. With a 32K prefix restore and depth-two MTP,
four requests rose from 303.2 to 309.5 aggregate tok/s
(1.97% paired) and eight rose from 449.4 to 460.2
(2.38% paired). Each width won all six brackets.
All checked logits, sampled outputs and draft rounds matched.
The single-request control did not take the new path.
No additional working memory is needed.

For one to three rows on SM80, Qwen4 prepares the gate and up
inputs in the same kernel that groups the routes. After a shared
32K prefix restore with depth-two MTP, single-request sampled
decode rose from 126.41 to 127.67 tok/s (1.03% paired).
Results at two, four and eight requests stayed within 0.3%
paired. All 26,321,920 checked logits, 90 sampled lanes, and
draft decisions matched. Weights and working memory are unchanged.

SM80 also uses one warp per key when reading directly from the
rotated Q8 cache and preserves the order of the FP32 split sum.
After a 128K prefix restore, sampled decode reached 122.94 versus
121.07 tok/s at one request (+1.48% paired) and 271.94 versus
263.77 aggregate at four (+3.26%). The 32K replay showed similar
gains. Every bracket beat its faster neighbor, although neighboring
controls varied. All 60 sampled lanes and draft-round counts matched.
This is a short continuation replay, not a full-context benchmark.

### Qwen4 shared prefill

Independent queued requests can wait for a running prefill's next
checkpoint when their cache scope and prefix tokens match. If their
prompts diverge before that checkpoint, the scheduler can save at the
last shared whole page. It uses the existing checkpoint quota. Each
request restores its own recurrent state and writes separate suffix
pages. Cancelled or paused producers do not hold followers.

For two requests with different suffixes after the same 16,384 tokens,
time to both first logits went from 5.68 to 2.86 seconds in six matched
brackets. Peak live KV pages fell from 130 to 66. One 32,768-token
confirmation went from 11.69 to 5.87 seconds. The unrelated 4K control
reused nothing and stayed flat. All 15,892,480 checked logits matched,
including the next decode step. These timings measure the model and
scheduler before HTTP delivery on one CMP 170HX.

With 8,448 shared tokens and two different 641-token tails, time to
both first logits fell from 3.25 to 1.85 seconds across six brackets.
The 16,640-token branch went from 6.18 to 3.32 seconds in one bracket.
Both splits were inside the normal 2,048-token chunk. All 17,879,040
checked logits matched through the next decode step, including the
aligned split and unrelated-prompt controls.

### Qwen4 precision on Ampere

Ampere can run FP16, BF16, and INT8 on Tensor Cores. It has no native
FP8 or FP4 Tensor Core path. Operand precision, accumulation precision,
and the on-disk weight format are separate choices. Use BF16 where its
wider exponent range is needed; keep the Qwen4 verifier's tested FP16
operands and FP32 accumulation elsewhere. An INT8 weight tile can still
feed a 16-bit multiply after unpacking. Using the integer Tensor Cores
requires quantizing the activations too and accumulating into INT32.

| Component | Precision in AmpWeave |
| --- | --- |
| Target routed experts | Keep the EXL3 weights. Reconstruct tiles as FP16 and accumulate in FP32. |
| Target dense projections and vocabulary head | Keep the existing FP16 operands and FP32 accumulation. |
| Router scores, residuals, recurrent state, and sampling | Keep the existing FP32 values where used by the verifier. |
| Attention cache | Keep the existing rotated Q8 cache. |
| MTP routed experts and proposal vocabulary head | `--int8-draft-experts` and `--int8-draft-head` are independent options. Target verification keeps its original precision. |

The INT8 draft expert bank saves about 765 MiB on Qwen4-35B-A3B.
With the optional INT8 proposal head too, the net saving is about
279 MiB. In a short replay on the current SM80 kernels with the original
FP16 proposal head, INT8 experts reached 125.45 versus 124.05 tok/s with
one request and 286.05 versus 283.64 aggregate tok/s with four. The median
paired gains were 1.00% and 1.11%, with six wins at each width after a
32K prefix restore. All 30 sampled lanes and 7,449,600 prefix
continuation logits matched; the verifier accepted the same number of
draft tokens. This is a small decode gain in a short replay. It does
not establish throughput or quality at the full context limit.

A repeat on a later kernel build restored a real 131,072-token prefix
before decoding. With the FP16 proposal head fixed, INT8 experts reached
128.92 versus 128.24 tok/s for one request and 293.75 versus 290.37
aggregate tok/s for four. Median paired gains were 0.75% and 1.16%.
All 30 sampled lanes, 7,449,600 anchor logits, and proposal and
acceptance counts matched. The gain is small. This measures a 128K
restore and short decode, with no prefill comparison.

Use `--int8-draft-experts` on its own when freeing VRAM for KV is
the priority. The INT8 proposal head adds a second weight allocation
because the verifier still needs the dense head.

The same trade did not pay off in the target. The native INT8
recurrent output projection kept 32 input channels in FP16 and gained
0.85-0.98% on whole-model prefill, with changes to target logits.
Storing the recurrent V/Z weights in INT8 while keeping FP16
activations slowed whole-model decode by 2.68% at one request and
4.80% at four, and changed some seeded continuations. Keep the
original target precision for this checkpoint.

On SM80, `--int8-draft-head` now selects the draft token without
materializing a full score table. It still checks all 248,320
vocabulary entries and uses the existing score allocation for
partial winners. The proposal operation gained 15-25% at one
to four rows. With INT8 draft experts fixed and a 32K prefix
restored, the longer fixed-input replay gained 0.31% for one
request and 0.38% across four versus the previous INT8 head.
All checked logits, sampled outputs, and draft counts matched.

For the 2,048-wide Qwen4 head, two vocabulary tiles now share one
INT8 Tensor Core instruction at one and five through eight rows.
The same weights, accumulation and ranking are used. At one and
eight rows, the proposal operation took 325 and 330 microseconds
instead of 343 and 384. The 32K prefix replay matched all 54 sampled
lanes and 13,409,280 anchor logits. Whole-model decode stayed within
measurement variation at both widths.

Use `--mixed-draft` to keep MTP active for decode requests while
another request prefills. In six SM80 brackets per width, a 4,096-token
prompt in 256-token chunks ran beside one or four active decoders
restored at 16K, with the INT8 expert and proposal banks fixed.
Mixed drafting raised aggregate decode from 10.38 to 28.47 tok/s
at one request and from 40.22 to 105.56 at four. The prompt reached
its first token about 50 ms later at one request and 96 ms later at
four. The p95 gap between delivered batches grew by about 9 ms and
12 ms, respectively. All 522 overlapping sampled tokens and
2,979,840 prompt continuation logits matched. Leave the option off
when prompt time to first token or stream cadence takes precedence.

When mixed drafting is enabled, the native engine budgets verification
rows alongside a full prompt chunk even if the idle chunk is small.
For example, idle 128, mixed 192 and five active slots at MTP depth two
need 204 rows: 192 prompt rows plus up to three for each of four
decoders. The former 196-row limit left no proposal room on full
chunks. In the measured workload, the fix raised concurrent decode
from 65.94 to 148.20 tok/s; the new prompt reached its first token
about 70 ms later. When mixed drafting is off, the row budget stays
the same.

For the same mixed workload with drafting enabled in both arms, the
SM80 routed expert path fuses gate/up and activation. It preserves
the original EXL3 operands and accumulation order. With 256-row chunks,
time to first token fell from 1.574 to 1.431 s beside one decoder and from
1.664 to 1.517 s beside four. Aggregate decode during prefill rose from
28.80 to 31.69 tok/s and from 107.08 to 117.34 tok/s, respectively.
All 1,380 sampled tokens and 10,429,440 follow-up logits matched.

Fusion now starts at 129 rows so it also handles a 128-token chunk
with active decoders. In matched 3,072-token prompt replays it cut
time to first token by 9.3-9.6% and raised concurrent decode by
10.3-10.6% with `--mixed-chunk 128`. All 2,063 sampled tokens and
10,429,440 follow-up logits matched. Compared with `--mixed-chunk 256`,
the tuned 128-token option shortened p95 delivery gaps from about
92-97 ms to 64-70 ms and increased concurrent decode by 40-45%.
The prompt took 42-45% longer. Keep 256 for faster prompts and use
128 when stream cadence is the priority.

Qwen4 accepts any positive `--mixed-chunk` through 1,024 rows.
The scheduler still ends the chunk at a retained prefix boundary.
With one or four active decoders and a 3,589-token prompt,
`--mixed-chunk 192` lowered p95 delivery gaps from 92-97 ms to
75-81 ms and increased concurrent decode throughput by 19-22%.
Time to first token increased 11-12% versus 256, which remains the
default. The depth-two INT8 drafting setup, weights, and cache were
identical. All 2,142 overlapping sampled tokens and 4,469,760 prompt
follow-up logits matched across the 128, 192, and 256 comparisons.

`serve-qwen4 --max-running` can use more than eight request slots.
Active requests and retained prefixes share the recurrent state
budget. The service sizes that allocation before loading. Wider INT8
draft batches fill both halves of the Tensor Core tile, and the
verifier keeps separate rollback state for each request.

Compact verification now processes more than one score panel using
the same workspace. Each request stays in one panel; only retries
and peers that need scores read the full vocabulary. With two draft
tokens and a restored 32K prefix, 16 requests went from 475 to 680
tok/s and 32 went from 544 to 860 tok/s. A mixed batch at 16 gained
29.8% paired. All 240 request outputs, 59,596,800 anchor logits and
draft decisions matched. The eight-request comparison stayed flat.

Sampled requests with no proposals can now use those compact panels
too. When half of 16 requests skipped drafting after a 32K restore,
throughput rose from 413 to 439 tok/s (+6.54% paired, six brackets).
Full score reads fell from 935 to 566 rows. The same replay with one
explicit draft opt-out gained 1.57% paired. Tokens, draft decisions,
and RNG advancement matched on all 208 requests, including a forced
retry test. The checkpoint, target precision, cache, and draft settings
were identical.

Compact sampling also works with MTP disabled. It keeps the same
head projection and uses full scores whenever the compact draw is
uncertain. On the same 32K restore, one sampled request reached 73.64
versus 69.92 tok/s, eight reached 337 versus 271, and 16 requests
including one greedy request reached 467 versus 356. Each comparison
won six brackets and matched tokens and RNG positions. The forced
retry comparison was flat. The compact scratch occupies about 1 MiB
at 32 score rows; neither the target weights nor the KV pool changes.

A target prefill trial derived INT8 gate and up fragments from the same
packed EXL3 banks. It improved cold prompt throughput by 1.5-3.1% at
2K-8K tokens on CMP 170HX, but changed the target logits. Keep the
exact FP16 path as the default. Those short replays do not establish
quality or speed at full context.

Another trial used native INT8 for the recurrent output projection and
kept 32 activation-selected channels in FP16 per layer. At 2,048 rows,
the mixed projection was 1.30x as fast, including activation packing
and the FP16 correction. Whole-model cold prefill gained 0.98% at
4,101 tokens and 0.85% at 16,389 tokens, with different target logits.
The target still uses FP16 operands for those projections.

A decode trial kept recurrent Q/K and the gates in their original
precision and switched only V/Z weights to INT8. It retained FP16
activations and FP32 accumulation. The isolated three-row projection
gained 14% under cache pressure. In sampled decode after restoring a
32K prefix, the same mix was 2.7% slower at one request and 4.8%
slower at four. Some sampled outputs changed. Keep the target
projections in FP16 and use INT8 for the optional proposals.

Replacing the resident EXL3 expert bank with INT8 would roughly double
the active routed weight reads: about 503 MB to 1,007 MB per target
token before reuse, excluding scales and the rest of the model. Prefer
INT8 where it replaces a wider representation, as in the draft bank,
or where measured reuse pays for activation quantization during prefill.

### Qwen4 automatic kernels on SM80

With fixed-order math already selected, the measured Qwen4 text layout
uses narrow projections, wide FP16 projections for prefill and decode,
the recurrent fast path, paired experts, and batched vocabulary
projections automatically. Weight precision, allocation and
MTP options stay fixed. `--no-auto-kernels` keeps the former defaults.
The fused sparse scorer uses the same runtime scale as the reference
scorer. The automatic preset uses wider sparse query groups. The last
pipeline rank can borrow the existing vocabulary buffer; earlier ranks
can use their attention output buffer before the output projection.

Short, single-GPU decode can replay the stateless projections and
expert work from CUDA graphs. Positions, cache writes, and recurrent
state still use the current batch. The expert graph alone raised warm
decode from 161.66 to 167.98 tok/s at one request and from 419.86 to
434.25 tok/s across four, both with depth-two MTP after a 32K restore.
The separate input graph added 0.70% and 0.66% in its matched comparison.
Checked logits and draft decisions matched in both comparisons.
The tested warm graph shapes used 80 MiB and 94 MiB, respectively;
the engine can run a step without capture when GPU memory is tight.

The SM80 gate and up projections use a wider staging tile for
short decode batches with dispersed expert routes. In the same
32K restore setup, this gained 0.97% at four requests and 0.85%
at eight, with six wins at each width and matching logits and
draft decisions. The tile requires at least five rows.

Wide cached attention on the same preset groups blocks by query rows
after 8K, keeping the same selected keys and FP32 reduction order.
At a restored 128K prefix, a 512-token extension went from 3,134 to
3,176 prompt tok/s (+1.26% paired), and a batch with three decode lanes
alongside it gained 1.27%. All 9,932,800 checked logits matched,
including the next decode step. The change uses the existing scratch.

The SM80 fixed-order QSA path also skips splits with no keys. For
2,048 selected keys plus a short tail, 22 of the 32 scheduled splits
can contain keys. The contributing splits still use their original
key boundaries and FP32 sum order. After a 32K restore, a 2,048-token
extension rose from 4,972 to 5,101 prompt tok/s. After a 128K restore,
a 1,024-token extension rose from 4,008 to 4,121 tok/s. Both won all six
brackets. The replay matched 9,932,800 logits through the following
decode step and did not enlarge the KV pool or the workspace.

Aligned SM80 cached attention also reuses each FP16 probability
fragment across value columns and writes native FP32 accumulators
directly. The new value tile raised cold 4,101-token prefill from
5,536 to 5,674 tok/s. A 2,048-token extension after 32K rose from
5,100 to 5,240, and a 1,024-token extension after 128K rose from
4,112 to 4,205. Each shape won six brackets. All 12,912,640 checked
logits matched through the next decode step with the same KV pool.

The same value tile now handles direct rotated Q8 attention during
decode. With depth-two MTP after a 32K restore, four sampled requests
rose from 410.69 to 413.21 tok/s and sixteen rose from 730.31 to
738.23, winning all six brackets at each width. Single-request speed
was flat. Sampled tokens, draft decisions and RNG positions matched.

The paired SM80 EXL3 expert tiles now keep their even and odd K16
accumulations in the same warp through the final FP32 addition.
Cold 4,101-token prefill went from 5,691 to 5,727 tok/s; a 2,048-token
extension after 32K went from 5,279 to 5,303. Both won six brackets,
and all 12,912,640 checked logits matched through the next decode
step. The narrower expert path and KV allocation stay the same.

In the matched depth-two MTP replay on the same checkpoint, cold 4K
prefill improved by 20.73% at 512-row chunks and 23.22% at 2,048.
After restoring those prefixes, one request reached 73.6 versus
38.3 tok/s and four reached 167.7 versus 100.8 aggregate tok/s.
All 8,939,520 checked logits, 30 sampled lanes and draft decisions
matched. The ordinary HTTP command, without manual kernel flags,
matched four concurrent replies and restored 5,120 tokens on both
repeated and extended prefixes.

Adding only the wide prompt projections to the previous automatic
preset raised cold 4K prefill from 2,064 to 3,403 tok/s at 512 rows
and from 2,374 to 4,517 tok/s at 2,048 rows (median of three paired
comparisons each). One 32K comparison at 2,048 rows went from
2,017 to 3,372 tok/s. All arms used the same checkpoint, rotated Q8
KV, INT8 draft options and FP16 target matmuls. All 12,416,000 checked
logits, including restored prefixes and a batch mixing prefill with
decoding, matched bit for bit. All 35 sampled lanes and their draft
decisions matched. Decode was within run-to-run variation at one and
four requests.

Enabling the short projection path separately from compact sparse
attention raised sampled decode after 4K from 70.9 to 135.3 tok/s
at one request and from 155.2 to 248.4 tok/s total at four (six paired
comparisons at each width). One 32K restore went from 70.0 to 126.9 tok/s
and from 125.2 to 189.0 tok/s total. Prefill rose another 9-11% at 4K
and 8% at 32K. This comparison held the Q8 cache, EXL3 target weights
and depth-two INT8 draft fixed. It matched 12,416,000 checked logits,
all 35 sampled continuations and their draft decisions, including
checks on a mixed prefill/decode batch. Resident memory was unchanged.

Using the already allocated vocabulary buffers for wider batches
raised sampled decode from 246 to 305 aggregate tok/s at four
requests and from 326 to 450 at eight after a 4K restore. The
median paired gains were 23.7% and 36.6%, with six wins at each width.
At four requests, compact verification attempted 82 rounds across
the six runs versus 20 with four-row batches. At eight, it attempted
82 versus 19. One-request decode and prefill were within measurement
noise. The 32K mixed greedy, sampled, and draft-disabled comparison
matched too. All 26,321,920 checked logits and 91 continuations
matched, with no extra GPU allocation.

The fused sparse scorer formerly differed by one FP32 step in its
scale, which could change rounded scores. Using the reference kernel's
runtime reciprocal square root restored bit-for-bit parity across
1.36 million operator scores, 54,784 ranking records, and 26.3 million
model logits on SM80. With the corrected compact scorer, cold 4K
prefill gained 4.0-5.6% across six paired comparisons. One 32K prefill
comparison improved from 3,639 to 4,697 tok/s. The 91 checked
continuations, including the mixed 32K batch, matched with the same
weights, Q8 cache, and draft settings.

Wider sparse query groups improved prefill extensions after a real
131,072-token prefix restore on SM80. The 512-token extension went
from 2,864 to 3,252 tok/s (+13.5% paired), and the 2,048-token
extension from 3,647 to 4,275 tok/s (+17.3% paired). All 18 extension
comparisons beat both controls. All 16,389,120 checked logits and
38 continuations matched, including cold and mixed prefill/decode
checks. Decode stayed within run-to-run variation. Both arms used the
same weights, draft settings, Q8 cache and GPU allocation.

The same wider batches use existing buffers on each GPU. In one
two-rank Qwen4 replay on SM80 over host transport, 512-token
extensions after a 128K prefix went from 2,623 to
3,050 tok/s (+16.2% paired),
and 2,048-token extensions from 3,280 to
3,953 tok/s (+20.5% paired).
All checked logits and 38 continuations matched, including mixed
prefill and decode. Neither GPU allocated a new scratch buffer.

### Qwen4 cold prefill chunks


SM80 stages complete FP16 attention windows directly into shared
memory. With 2,048-row chunks and the same rotated Q8 cache, cold
Qwen4 prefill reached 4,021 versus
3,770 tok/s at 4,101 tokens
(+6.66% paired; six wins), and
3,872 versus 3,506 at
16,389 tokens in one bracket. The checked prefill and continuation
logits matched. This path needs no additional workspace.

For partially cached windows and reused pools on SM80, one warp
loads a cached key and value or reconstructs the same words from
Q8. With a restored 96K prefix, a 512-token continuation rose from
2,514 to 2,772 tok/s (+10.24% paired). After a 128K restore it rose
from 2,428 to 2,677 tok/s (+10.41%). Both comparisons won all six
brackets. Logits matched through the following decode step and
in a batch with both prefixes. The existing scratch fits the
change. The model replay did not ingest a 1M-token prompt.

For the automatic SM80 Qwen4 preset, an omitted `--idle-chunk` now
selects 2,048 rows when the larger workspace fits, then 1,024 or 512.
The planner keeps the configured KV pool and the prefix quota that
would fit at the former default; mixed prefill uses its own setting.
An explicit `--idle-chunk` still takes precedence.

In six 4K cold comparisons on one CMP 170HX, the selected 2,048-row
chunk went from 4,046 to 5,640 tok/s versus the former 512-row chunk
(+39.2% paired). One 16K comparison improved from 3,907 to 5,254 tok/s.
The replay kept four retained prefixes and a 1,048,576-token KV pool.
All 3,476,480 checked logits matched, including the first decode
step after restoring each saved prefix.

In an earlier comparison on one CMP 170HX with the 5.0 bpw EXL3 checkpoint, four
slots and rotated Q8, 2,048-token chunks reached 2,802 tok/s versus
2,622 with 1,024-token chunks at 4,101 cold prompt tokens. They beat
both controls in all six brackets. A single 16,389-token bracket
improved from 2,448 to 2,582 tok/s. All 1,738,240 compared logits
matched exactly.

Both timing arms reserved the larger workspace. A separate run at
the smaller allocation used 832 MiB less VRAM at the same cache
size. These measurements cover solitary cold prefill; they do not
establish tail latency for mixed serving traffic.

For longer solitary prompts on the current SM80 kernels, test
`--idle-chunk 4096` if the larger workspace fits. Against 2,048 rows,
4,096 reached 3,688 versus 3,610 tok/s (+2.06% paired, six wins) at
8,197 prompt tokens, and 3,537 versus 3,479 tok/s in one 16,389-token
bracket. All checked logits matched, including one decode step after
prefill. Both arms used the same 4,096-row workspace, four slots,
rotated Q8 and a 1,048,576-token pool (38.34 GiB resident). The test
does not measure the extra workspace over a separately allocated
2,048-row model or the effect on latency during mixed traffic.

SM80 also uses staggered FP16 tiles for the large narrow
residual, key, and indexer projections. The reduction order
and workspace stay the same. With the previous Q8 attention
improvements present in both arms, this raised 4,101-token
cold prefill from 2,868 to 3,283 tok/s over six brackets.
One 16,389-token comparison rose from 2,870 to 3,203 tok/s.
All 2,234,880 checked logits matched, including two prompts
prefilling in the same batch.

On SM80, selected 9-16 row Qwen4 narrow projections stage
weights with four warps while one warp keeps the original
FP16 Tensor Core math and FP32 accumulator order. The
single-request tiles still use one warp. After a 32K
prefix restore, four-request sampled MTP decode went from
288.5 to 290.2 aggregate tok/s (+0.59% paired, five of six
wins). All 7,449,600 anchor logits, 30 sampled lanes and
draft decisions matched. Single-request throughput was flat.

On the same SM80 Qwen4 path, the short router and residual
projections now stage full input tiles without per-load bounds
checks. They use 512-wide tiles through eight rows and keep
the four-warp, 256-wide stage for 9-16 rows. The FP16 operands
and the order of the FP32 sums stay the same. After a 32K prefix
restore with depth-two MTP, sampled decode rose from 150.2 to
163.8 tok/s for one request and from 380.6 to 409.8 aggregate
tok/s for four. Both widths won all six comparisons. Cold
4,101-token prefill stayed within 0.5%. All 8,939,520 checked
logits, 30 sampled continuations and their draft decisions matched.

The same complete input tiles also cover the cache-only K/V
projections, sparse index projection, and shared expert SwiGLU
above eight rows. With a 32K restored prefix and depth-two MTP,
four-request decode rose from 398.6 to 411.9 aggregate tok/s
(+4.82% paired); eight rose from 547.1 to 567.0 (+3.06%).
Both widths beat both controls in all six comparisons. The
one-request result was smaller and varied. Cold 4,101-token
prefill stayed flat. All 20,858,880 checked logits and 78
sampled continuations and draft decisions matched.

The recurrent A/B gates use complete input tiles on SM80 too.
They retain the existing eight output columns per block and
FP32 accumulation. Under cache pressure, one row on the
operator took 11.8 us instead of 22.4 us. In the 32K restored
prefix decode replay, comparison with the faster neighbor
showed gains of 0.76%, 0.56%, and 0.77% at one, four, and eight
requests (five of six wins each). Cold 4K prefill was flat.
All compared logits, sampled continuations and draft decisions
matched. Other architectures use the existing gate projection.

SM80 skips per-load bounds checks on the Qwen4 dense projections
when their FP16 tiles are complete. This keeps the original FP32
accumulation and uses the existing path for partial tiles. With
2,048-row chunks, cold prefill rose from 4,691 to 4,769 tok/s at
4,101 tokens (+1.43% paired) and from 4,456 to 4,515 tok/s at
16,389 tokens (+1.34% paired). All 7,946,240 checked logits matched
through the following decode step. The change uses the same workspace.

On full SM80 prompt tiles, the recurrent QKV, Z, output, and mixer
projections now distribute shared reads across banks and write FP16
or FP32 outputs directly from the tensor core accumulators. They
keep the same FP16 operands and FP32 accumulation order. At 2,048
rows the individual projections gained 4.3-16.8% under cache pressure.
On the full Qwen4 checkpoint, 4,101-token cold prefill rose from
5,165 to 5,248 tok/s and 16,389-token prefill rose from 4,886 to
4,962 tok/s (about 1.6% paired in both cases). All eight comparisons
beat both controls, and all 7,946,240 checked logits matched through
the following decode step. Resident model and workspace sizes stayed
the same. Smaller and partial tiles use the previous kernel.

On SM80, `--paired-expert-projections` also shares the FP16
input reads for the two routed expert rotations on wide
Qwen4 EXL3 prompt batches. It reuses existing scratch and
keeps both rotations and their scales. With the narrow
tiles enabled in both arms, 4,101-token prefill rose from
3,284 to 3,301 tok/s in six paired trials; one 16,389-token
comparison went from 3,211 to 3,246. All checked logits
matched, including parallel prefill.

For SM80 Qwen4 K4 expert panels of 512 rows or more, the
packed projections stage FP16 inputs and K4 weights in a
256-thread block. The block adds the same two FP32 partial
sums and reuses its shared memory for the output rotation.
The 2,048-row expert block took about 19% less time than
the tuned 512-thread kernel. Cold 4,101-token prefill
reached 4,619 versus 4,358 tok/s across six matched runs.
All 6,952,960 checked logits matched, including the next
decode step.

For the same wide panels, gate and up now share a block.
Their FP32 results stay in shared memory until the original
scaling and activation rounding. The down input reuses the
expert workspace. Cold 4,101-token prefill rose from
4,638 to 4,664 tok/s across six comparisons. All 6,952,960
checked logits matched, including the next decode step.

From 1,024 rows, two consecutive groups for the same expert
share each packed gate and up tile and decode it once. Both
groups keep separate accumulators in the original order.
On SM80 with 2,048-row chunks, cold Qwen4-35B-A3B prefill
rose from 4,768 to 5,049 tok/s at 4,101 tokens (+5.88%
paired) and from 4,527 to 4,776 tok/s at 16,389 tokens
(+5.50% paired). All 7,946,240 checked logits matched
through the next decode step. The path uses the same
resident weights and workspace.

The down projection also shares each packed tile across
two groups from 1,024 rows. With gate and up reuse enabled
in both arms, cold prefill rose from 5,049 to 5,160 tok/s
at 4,101 tokens (+2.18% paired) and from 4,781 to 4,884
tok/s at 16,389 tokens (+2.15% paired). All 7,946,240
checked logits matched through the next decode step.
The short-panel operator cases were up to 1.9% slower;
model decode throughput was not measured.

For the SM80 Qwen4 EXL3 prefill path, routing builds one list
of expert pairs and one of tails for all three projections.
At 2,048 rows this lowers the maximum launch count from
51,200 to 17,920 blocks, with the same workspace. On the
current model, cold 4,101-token prefill went from 5,503
to 5,529 tok/s (+0.34% paired), and the 16,389-token case
gained 0.38%. All eight brackets won and all 9,932,800
checked logits matched, including a mixed batch and its
four-request decode. Decode speed was not measured.

The SM80 recurrent scan shares query and key reads across two
adjacent value columns. This keeps the ordered FP32 state updates
and needs no new scratch. With the other paths enabled in both
arms, 4,101-token prefill rose from 3,303 to 3,491 tok/s over six
brackets, and one 16,389-token comparison went from 3,211 to 3,387.
The logits matched in the single and parallel prompt replays.

The SM80 prefetch path also combines the router and shared expert
gate on panels of 65 rows or more. The existing decode dispatch,
weights, and FP32 accumulation stay the same. On the same CMP 170HX,
4,101-token prefill with 1,024-row chunks rose from 3,508 to 3,586
tok/s (2.29% paired; six of six brackets). A single 16,389-token
comparison at 2,048 rows rose from 3,393 to 3,462 tok/s. All
2,234,880 checked logits matched, including two parallel prompts.

For recurrent spans from 1,024 rows, SM80 stores each scan
lane's normalized queries and keys together. The scan loads
four values at a time and keeps the original FP32 update order.
With the router change already enabled, 4,101-token prefill
rose from 3,582 to 3,640 tok/s (1.56% paired; six of six trials).
All 2,234,880 checked logits matched, including parallel prompts.
The scan reuses the same temporary buffer and recurrent state.

The current SM80 scan assigns one warp to sixteen value columns on
this path, retaining the same FP32 update and reduction order.
With 2,048-row chunks on Qwen4-35B-A3B, cold 4,101-token prefill rose
from 4,654 to 4,684 tok/s (0.65% paired across six brackets).
One 16,389-token comparison went from 4,455 to 4,476 tok/s.
All 6,952,960 checked logits matched through the following
decode step. The layout needs no extra memory.

The SM80 warp now stages eight rows of queries, keys, values, and
gates in shared memory while it scans the preceding rows. FP32
state updates and reductions stay in their original order.
With 2,048-row chunks, Qwen4-35B-A3B cold prefill rose from
5,238 to 5,502 tok/s at 4,101 tokens (+4.98% paired) and from
4,973 to 5,194 tok/s at 16,389 tokens (+4.44% paired).
All eight brackets beat both controls, and all 7,946,240 checked
logits matched through the next decode step. Model and workspace
allocations stayed the same.

### Qwen4 sparse attention on SM80

The 640-column index projection uses narrow FP16 tiles for
short batches and staged Tensor Core tiles starting at 81
rows. After a shared 32,768-token restore, the new dispatch
raised sampled decode from 119.0 to 124.2 tok/s for one
request and from 272.1 to 279.7 aggregate tok/s for four.
A 128-token continuation rose from 1,677 to 1,692 tok/s.
All 8,939,520 checked logits and the sampled output matched.

With Qwen4 MoE and the prefetched projection option, sparse attention
can score cache pages directly and rank pool tiles in parallel. It
merges the tile winners by the same rounded score and logical
position as the tiled selector. It uses the existing score and
gather buffers. When the full score and merge data do not fit,
the rank with the vocabulary head can also use that head's output
buffer during the trunk, before any output scores occupy it. This
adds no allocation. Narrow decode and speculative checks can also
rank fewer query rows at a time or reuse the gather buffer for both
scores and ranks. The tiled path still handles selections that do
not fit and borrows contiguous key rows where available.

Matched tests on one CMP 170HX used the same 5.0 bpw EXL3
checkpoint and rotated Q8 cache. Each model arm restored the same
65,536-token prefix and produced identical final logits.

| Measurement | Tiled control | Parallel page path |
| --- | ---: | ---: |
| One-token model forward at 64K | 30.68 ms | 29.82 ms |
| 16-token continuation at 64K | 382 tok/s | 392 tok/s |
| Score and rank one reversed-page query at 475,136 tokens | 913 us | 66 us |

The last row measures only index scoring and ranking. It does
not include attention over the selected keys, model projections,
or sampling. The large-context operator replays matched both
scores and winners. The wide tiled path retains the same cache
capacity and respects the same per-query causal boundary.

At the 1,048,576-token geometry, the narrow path scored and ranked
three queries in 0.13 ms versus 2.03 ms per layer when the existing
output buffer fit all three. Without a head, splitting the queries
took 0.24 ms versus 1.98 ms. All checked ranks matched. These are
synthetic full-size cache tests. A separate 64K model replay with a
forced scratch shortage matched 7,449,600 logits and all 30 sampled
lanes and draft rounds at depth two.

On SM80, short Qwen4 trunk and verification batches update the
queries, pooled keys and rewind ring in one launch per group of
requests. Each request reads its old ring entries before writing
new ones, and the planner already verifies distinct writable
pages. At four requests, the cache update took 7.5 us versus 47.9
us in the operator. In six sampled decode brackets after a 32K
restore, four-request throughput rose from 283.7 to 286.4 tok/s.
Single-request and 128-row continuation timing were effectively
flat. All checked logits, sampled tokens and draft rounds matched.

Reusing output scratch increased 512-token continuation throughput
after a 64K restore from 2,195 to 2,220 tok/s versus the direct
tiled path. The model replay matched all continuation logits. A
mixed prefill and sampled depth-two MTP replay also matched the
sampled tokens and follow-up scores through six forced retries.

At 475,136 visible tokens or more, the paged scorer schedules
four query panels around the same cache page when at least 32
queries are available. It keeps the FP16 score math, causal
mask, and ranking order. After a real 475,136-token prefix
restore, 512-token extension prefill rose from 2,778 to 2,798
tok/s across six comparisons against the faster neighboring
control. The 2,048-token extension rose from 3,502 to 3,527
tok/s across two. All checked logits matched through the next
decode step, including a mixed batch. The million-token
measurement tested the scorer and ranker with synthetic pages.

Qwen4 prefill can also decode a window of rotated Q8 keys and
values into FP16 once per layer and reuse it across query slabs.
The window borrows the existing expert workspace, so the Q8
cache and workspace allocation stay the same. Dense and sparse
operator tests on SM80 matched every output bit. In the full
model, cold prefill rose from 2,624 to 2,864 tok/s at 4,101
tokens across six matched brackets. A single 16,389-token
comparison rose from 2,573 to 2,861 tok/s. All 2,234,880 checked
logits matched, including two prompts prefilling together.

For complete FP16 windows on SM80, two warps split the
query-key product across 32 keys. This keeps the existing
softmax and value reduction. With 2,048-row chunks, cold
4,101-token prefill rose from 4,133 to 4,167 tok/s across
six comparisons. One 16,389-token bracket reached 4,018
versus 3,974 tok/s. All 6,952,960 checked logits matched,
including the next decode step.

With a 65,536-token prefix restored, 512-token continuation
prefill rose from 2,284 to 2,513 tok/s in six matched
comparisons. This used a partial FP16 window and left the
remainder in rotated Q8. The 32K and 64K restores matched
all 7,449,600 checked logits, including two requests sharing
one saved prefix with independent writable pages.

Past the contiguous window's useful range, Qwen4 counts
repeat visits to the selected pools on the GPU. It decodes
reused pools into the same expert workspace when they cover
at least half of the query group's visits. The remaining
keys use the original Q8 path. After a real 131,072-token
restore, this raised 512-token continuation prefill from
2,137 to 2,213 tok/s across six comparisons. Every checked
logit matched. The 1,048,576-token checks exercised the
attention operator with synthetic rankings.

On SM80, each lane can reconstruct eight rotated Q8 values
at once. One stage of the inverse rotation stays within the
lane, and the FP16 rounding stays the same. With a real 128K
prefix, 512-token continuation prefill rose from 2,746 to
2,773 tok/s across six comparisons. All 17,134,080 checked
logits and 30 sampled lanes matched. Decode timing was within
the variation between controls.

The current SM80 kernel reconstructs sixteen Q8 values per lane,
with each half warp owning a key. After a real 128K prefix restore,
512-token continuation prefill rose from 3,137 to 3,241 tok/s
(3.24% paired, six wins). All 17,134,080 checked logits and 30
sampled lanes matched. Workspace and cache size stayed the same.
The million-token check covered the synthetic attention operator;
the full model replay used 128K.

For SM80 partial windows and reused pools, two warps reuse
the FP16 query fragments across key tiles. The Q8 cache and
FP32 accumulation and reduction order stay the same.
A real 128K prefix replay raised 512-token continuation
prefill from 3,217 to 3,237 tok/s (+0.53% paired, six wins).
All 24,583,680 checked logits matched, including two mixed
prefill/decode batches and sampled decode at one and four
requests. Decode does not use this prefill path.

Flash Next and Qwen4 reuse the page ownership check across turns
while the requests keep their immutable page lists and write only
the same or later pages. A new page, request slot, or earlier write
triggers a full check. Draft and cache updates use the same rules.

Qwen4 can attend to up to 128 prompt rows in one launch on
SM80. The reduction borrows the space left in the expert
workspace after the existing window or selected pools. The
split order and memory budget stay the same. In matched
tests, cold 4K prefill rose from 4,163 to 4,322 tok/s. After
a 128K prefix restore, 512-token prefill rose from 2,762
to 2,851 tok/s. All 20,610,560 checked logits and 30
sampled lanes matched.

Sparse attention uses shifts and masks to look up keys in its
power-of-two pools. The lookup preserves the selected keys and
reduction order. On SM80, cold 4,101-token prefill rose from
4,047 to 4,083 tok/s across six matched comparisons. One
16,389-token comparison rose from 3,866 to 3,917 tok/s.
All 31,784,960 logits matched across the cold runs and sampled
decode replays after a real 32K prefix restore. Decode controls
varied more than the measured gain.

The paged selector merges sorted rank lists by finding the cut
once for a run of outputs. It keeps the same score and position
order and uses the original scratch space. For one query with
simulated 475K history, scoring plus ranking fell from about
79 to 69 microseconds on SM80. After a real 128K restore,
17,134,080 model logits matched across continuation prefill and
sampled decode. The whole-model performance change was small.

For wide SM80 prefill panels, the selector reads complete aligned
score tiles in logical order and skips the high bit, which is set
for every score from this writer. It keeps the full score and the
original tie order. Partial or unaligned tiles use the full sort.
With a 1,024-token extension, measured throughput rose from 4,046
to 4,068 tok/s after 240K and from 4,272 to 4,281 tok/s after 128K.
All 29,798,400 checked logits matched. Each of the 18 prefill
comparisons beat both neighbors, but some controls drifted by more
than the gain. The decode comparison did not use this path.

For the four-stream, 2,048-wide residual mixer, the collapse
pass loads two or four features together and computes the
same sigmoid and ordered FP32 sum. Small panels and
unaligned buffers keep the original kernel. On SM80, cold
4,101-token prefill rose from 4,088 to 4,125 tok/s across six
matched comparisons. All 6,952,960 checked logits matched,
including the next decode step.

The SM80 recurrent convolution converts each input tile to
BF16 once before sharing it across the four taps. The output
and saved convolution history use the original arithmetic.
At 2,048 rows the recurrent block took 2.4% less time. On
Qwen4, cold 4,101-token prefill rose from 4,113 to 4,125 tok/s
over six matched comparisons. All checked logits matched.

On the aligned SM80 path, the Q/K convolution
tile also normalizes its rounded BF16 values and prepares the
recurrent gates. The V tile and the fallback keep their
convolution path. At 2,048 rows the recurrent block took 0.9%
less time. Cold 4,101-token prefill reached 4,134 versus
4,121 tok/s for the faster control median. The candidate won
four of six brackets against both controls; all 6,952,960
checked logits matched, including the next decode step.

The staged recurrent scan now starts at 128 prompt rows on SM80
with the supported Qwen4 geometry and aligned buffers. It preserves
the FP32 recurrence and state layout. With a 2,309-token prompt
and depth-two INT8 drafting, time to first token fell from 892 to
854 ms beside one decoder with 192-token chunks, and from 863 to
824 ms beside four decoders with 256-token chunks. Decode during
prefill rose from 40.8 to 42.6 tok/s and from 130.3 to 136.6 tok/s,
respectively. All 932 sampled tokens, 10,429,440 continuation logits,
and draft decisions matched.
