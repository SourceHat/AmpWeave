# AmpWeave v1

`ampweave-v1` is AmpWeave's mixed precision format for routed expert weights.
The initial converter and executor support Inkling 2 Loop on
Linux x86-64 with CUDA 13.1. The bytes do not depend on the GPU, host, or serving
configuration.

## Checkpoint

The directory contains the original tokenizer, chat template, generation and
processor metadata, an Inkling config with
`quantization_config.quant_method: "ampweave-v1"`, and a safetensors index.
`ampweave.json` records the format, source repository and
revision, calibration digest, dimensions, physical layers, and tensor payload
bytes. `snapshot.lock.json` seals the SHA-256 of every member other than itself.
A complete model includes every physical layer exactly once and the original
BF16 and FP32 nonexpert tensors. Speculative draft tensors are omitted.

All numbers use little endian. For layer `L`, the tensors below share the
prefix `model.llm.layers.L.mlp.experts.`. Dimensions: E experts, H hidden width,
I intermediate width, T = 32. H and I are multiples of T and H > T.

| Suffix | dtype | Shape |
| --- | --- | --- |
| `gate_up.q` | I8 | E, 2, I/T, (H-T)/T, T, T |
| `gate_up.scale` | F32 | E, 2, I |
| `gate_up.kept` | BF16 | E, 2, I, T |
| `gate_up.columns` | I32 | H |
| `down.q` | I8 | E, H/T, I/T, T, T |
| `down.scale` | F32 | E, H |

The two gate/up matrices are in order gate, up. Tiles are in row-major order:
output tile, input tile, row in tile, column in tile. A quantized coefficient
decodes as signed byte times that output row's scale. Bytes use the range
[-127, 127]. The final 32 columns in packed order use BF16 instead of INT8.
`gate_up.columns` maps packed columns back to input channels, with each of its
two runs sorted ascending. Down matrices use the original input order.

The converter decodes NVFP4 (E2M1 with FP8 group scales and a per-expert factor)
and MXFP8 (E4M3 with E8M0 group scales) to the reference BF16 weights offline.
For gate/up it scores each input channel by summed squared initial INT8
quantization error times the corresponding expert's routed activation moment.
Each moment is the sum of squared activations times squared route weights over
all visits to the physical layer. Select the top 32, breaking ties by smaller
original column. On the remaining elements, scale each row by max(abs(row))/127
(1 for a zero row), round to nearest with ties to even, and clamp. The converter
recomputes the row scale after dropping the protected columns.

The direct CUDA kernel and BF16 and integer tensor core paths consume the same
bytes. The integer path represents input activations with two ephemeral INT8
digits and preserves the BF16 protected contribution. Both paths accumulate
expert routing in FP32. The Q8 attention cache stores signed bytes and one FP16
scale per 32 K or V elements, with separate global pages and local rings.

## Reproduce

Use a local source snapshot and its seal. `tools/ampweave/moments.py` reduces
routed observations from the reference to an immutable, hashed calibration
receipt. For the initial pack, use observations from all visits across the
pinned reference capture. Derisked weights to convert come from revision
`c352150aacc7d0ca4f6e4f4994cfe39b1077daa8`. The calibration capture used the
BF16 reference at `ed40e7da625f594fc9c4990f5f66be24873c22d7` and Transformers
at `6173a2f679ff4ed393afc499aefc569da7e68bc1`. The seeded recipe (`20261120`)
uses 32 sequences of 256 tokens: eight each from C4, Wikipedia, and code, and
four each from technical and multilingual text. It groups two sequences per
chunk and records every visit, including all three visits to each loop layer.
The original moment payload SHA-256 is
`718c2d309f3cfcfc1f091a1e257cc3b65b1cc4cb6cbaba2d03ecd52aee30f6c9`;
the receipt SHA-256 is
`50b580d63180c10b65c13d9b322047ab919c6c2066e17d270748045c09e03157`.
Use those sealed moments and the pinned weight snapshot for a byte-for-byte
rebuild. The 28,599,923,712-byte tensor payload has snapshot seal SHA-256
`58addf4e321e6942ef2684b1bcd8c4b73f117f50eb903d78aa3bd3c955cd1d3c`.

To collect new moments, use `capture_moments.py` with a local reference,
Transformers checkout, and corpus. It records the corpus digests and writes
aggregated moments only. A different corpus or reference produces a separate
calibration. No calibration data is needed to serve a converted checkpoint.

```sh
cargo build --locked --release -p ampweave-tools
target/release/ampweave-tools ampweave-pack --source ./source --source-lock ./source.lock.json \
  --calibration ./moments --out ./ampweave
python3 tools/ampweave/fixture.py fixtures/ampweave-v1
```

For an expert-only pilot pass `--layer N`. It produces a partial pack that is
not accepted as a whole model. The synthetic fixture has no model weights.
Its independent reader checks each tensor's dtype, shape, byte range, and
values against the synthetic inputs. Pass `--generate-with` and the path to
`ampweave-tools` to reproduce the fixture in a new directory.

Use the standalone native build steps in the main README. Use the CUDA UUID of
the selected visible device. The context, slots and pool are explicit; change
them for your workload. The engine reports weights and cache and workspace
needs before allocating if the optional cap or available VRAM is insufficient.
For Inkling, `serve --gpu-memory-utilization 0.985` treats `--kv-tokens` as
the minimum and fills the remaining budget in 256-token pages at startup.
It leaves 1.5% of device memory free in addition to accounting for existing
allocations and the estimated runtime buffers. `--vram-limit-mib` can lower
that budget further. This grows the shared pool; it keeps the configured
context and request slots. Without the option, `--kv-tokens` stays fixed.
Use `ampweave plan-memory` with the same context, slots, KV, and chunk settings
to see the startup estimate in bytes without opening a device. With
`--vram-limit-mib` it also reports whether that cap fits and the shortfall in
bytes. This checks sealed metadata and shard sizes; `inspect-model` verifies
the complete weight payload, and `serve` checks actual free device memory.
If every output row in a batch uses temperature zero, `--gpu-greedy` selects
one token per request on the device, ignoring padded vocabulary entries.
Batches that need sampling still return full logits. The worker can replay
a single-row CUDA graph once the shape is known. Eager and replay paths use
the same page table for each slot and upload only changed entries.
Chat responses emit model reasoning separately as `reasoning_content` in
JSON and streaming deltas. `content` remains the visible answer. Stop
strings match the visible answer across chunks without cutting reasoning or
tool arguments.
If a client stops reading, its request pauses when the output queue fills.
Other requests can keep running. Reading again resumes the response in order;
disconnecting releases the request after its last GPU batch completes.
For testing follow-up turns, set `AMPWEAVE_CACHE_GENERATED_PREFIXES=1`
on the serving process. The shared text scheduler can retain full pages
from generated output once a full page of new tokens has been committed.
A follow-up can use the retained state only if its encoded tokens and
cache scope match. A recurrent backend saves its local state at the same
boundary, using its existing allocation for prefix snapshots. Some chat
templates rewrite earlier answers or reasoning; those edits still limit
reuse to a matching input prefix. This option is off by default while
native model parity and latency are measured.
Inkling accepts `--mixed-chunk 32` or `64` when testing shorter prefill
slices during another request's decode. Idle prefill width is independent.
The mixed default is 256 rows. Smaller slices can trade long-prompt
throughput for less delay between output tokens; measure both on your workload.
With `--mixed-prefill-target-ms N`, Inkling estimates a slice from recent
forward times. `--mixed-chunk` limits its size and idle prefill keeps its own
chunk size. If the timing estimate exceeds the target, the scheduler chooses
32 rows, limited by the remaining prompt or a cache snapshot boundary.
This gives both requests a turn. The target is an estimate, not a deadline,
and is off by default.
If an image request cannot allocate device memory, it receives HTTP 503.
Other requests keep their slots.

```sh
ampweave inspect-model --model-dir ./ampweave --snapshot-lock ./ampweave/snapshot.lock.json
ampweave plan-memory --model-dir ./ampweave --snapshot-lock ./ampweave/snapshot.lock.json \
  --max-context 524288 --max-running 2 --kv-tokens 1048576 --vram-limit-mib 49152
ampweave serve --model-dir ./ampweave --snapshot-lock ./ampweave/snapshot.lock.json \
  --device "$CUDA_UUID" --max-context 32768 --max-running 2 --kv-tokens 65536
```

Use `benchmark_experts.py` for grouped expert operator comparisons against
the EXL3 control, `benchmark_q8.py` for paged and local-ring attention, and
`smoke_native.py` for native serving. C1/C2 operator results measure an expert
layer only. The Inkling build defaults to SM80, SM86, and SM120. Set
`AMPWEAVE_INKLING_CUDA_ARCHS='80;90;120'` at build time to choose different
targets. Startup checks the selected GPU against the compiled CUDA images.
`ampweave doctor --build-only` lists the CUDA architectures in the binary
without needing a device or `nvidia-smi`.
All builds read the same checkpoint format. Report runtime support separately
from a successful compilation.
The default `AMPWEAVE_Q8_PREFILL=auto` uses register output and padded query,
key, and value tiles in the SM80 CUDA image. Other images keep the original
kernel. Query and key padding preserved final logit bits at the same
256-row chunk while improving full-model prefill throughput by about
5-6% at 32K and 21% for a 4K suffix after a restored 131K prefix. The
reference for those figures already pads the value tile.
Use `legacy` or `register-padded` (value padding only) for comparisons.

For a full-model comparison, use a free GPU selected by UUID and a local
target-only Inkling EXL3 comparator exposing `/health` and `inkling_metrics`.
Pin its server, runtime, and checkpoint revisions. This is the short A/B/A
command. Run once with `--quality-only` for the separately scored checks.
Use `--gpu-greedy` when the candidate's temperature-zero path is under test.

```sh
CUDA_VISIBLE_DEVICES="$CUDA_UUID" python3 -B tools/ampweave/benchmark_native.py \
  --engine ./target/release/ampweave --checkpoint ./ampweave \
  --control-python "$CONTROL_PYTHON" --control-server "$CONTROL_SERVER" \
  --control "$CONTROL_CHECKPOINT" --cuda-lib /usr/local/cuda-13.1/lib64 \
  --control-bpw 8.29 --gpu-greedy --out ./short.json
```

The harness reports actual input, cached and generated tokens, time to first
token, C1 decode after the first token, and C2 throughput from total output
tokens divided by wall time. Generated token counts include reasoning.
The optional `--control-bpw` checks the indexed
tensor payload directly, since a directory or manifest label can be stale.
Check that the control and candidate have the same token counts, cache
precision, and sampling settings. Keep cold and restored prefix figures
separate from operator timings.

For long context, first verify the chat renderers without loading weights. Use
the control's Python environment and pinned Transformers source. This check
compares token identity in memory and writes only lengths and pass flags.

```sh
cargo build --release --locked -p ampweave-core --example inkling_tokens
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 "$CONTROL_PYTHON" -B tools/ampweave/check_long_render.py \
  --checkpoint ./ampweave --control "$CONTROL_CHECKPOINT" \
  --renderer ./target/release/examples/inkling_tokens --retrieval --out ./render.json
```

Run the retrieval panel at 16K first:

```sh
CUDA_VISIBLE_DEVICES="$CUDA_UUID" "$CONTROL_PYTHON" -B tools/ampweave/retrieval_panel.py \
  --engine ./target/release/ampweave --checkpoint ./ampweave \
  --control-python "$CONTROL_PYTHON" --control-server "$CONTROL_SERVER" \
  --control "$CONTROL_CHECKPOINT" --tokens 16384 --render-check ./render.json \
  --out ./retrieval-16k.json
```

When both phases are comparable, rerun with `--tokens 475000` and a fresh
receipt path. This uses two slots, 1,048,576 Q8 cache tokens, and a 48 GiB
VRAM ceiling. The panel measures the first visible answer and completion
latency for two documents with keys at three depths. It reports a
comparison only for correct answers on matched inputs. The restored
phase also requires a near complete cache hit for each document and
overlap in the server's active requests. The two documents have distinct
first pages. Short retrieval answers establish latency and correctness.

For visible decode throughput, use the separate 2K transcript benchmark:

```sh
CUDA_VISIBLE_DEVICES="$CUDA_UUID" HF_HUB_OFFLINE=1 "$CONTROL_PYTHON" -B tools/ampweave/visible_decode.py \
  --engine ./target/release/ampweave --checkpoint ./ampweave \
  --control-python "$CONTROL_PYTHON" --control-server "$CONTROL_SERVER" \
  --control "$CONTROL_CHECKPOINT" --renderer ./target/release/examples/inkling_tokens \
  --out ./visible-2k.json
```

It checks equal rendered inputs, cold cache usage, and complete transcripts.
The single request rate measures visible text after the first frame. The
paired rate counts visible text across the full wall time and requires
overlapping streams. It compares to the faster of two control arms. Use
`--fixtures-only` with the checkpoint, control, renderer, and receipt path
to verify the inputs without loading a GPU.

For cold 32K time to first generated text and mixed prefill, use the same
arguments with `tools/ampweave/benchmark_prefill_http.py`. It tests three
independent cold 32K prompts and three pairs that start a 32K prefill while
a 2K request is streaming. The cold measurement starts at the HTTP client
and counts the first generated SSE text, including reasoning. The mixed
measurement counts visible tokens after the short request's first visible
frame. Both require exact answers and cold cache usage. The mixed result
also requires two active requests and, on AmpWeave, a forward batch with
both prefill and decode. `--idle-chunk` sets the candidate size; pass
`--native-control-chunk` to compare with the same binary and weights at
another size instead of EXL3.
To test the timing target, keep both chunk widths the same across
the AmpWeave arms and set `--mixed-prefill-target-ms` for the candidate.
Compare the gap between visible frames for the short request and time to
first generated text for the long request.

Add `--tokens 475000` and a fresh receipt path for the long single request
decode gate. Each arm prefills one document, then measures six different
transcripts that share an exact 474,880-token prefix. The renderers must agree
on all tokens, and every timed request must report that exact cache hit and
finish with the full expected transcript. The cold request seeds the cache
and is not included in the decode median. The report compares with the faster
control, estimates a paired 95% interval, and flags whether the 30% gate
cleared both control drift and the interval's no-improvement bound. This
measures restored single request throughput; use the retrieval panel for
independent concurrent prefixes.

Code licensing and redistribution of the real source-derived checkpoint are
separate. Do not redistribute the weight pack until its source terms are verified.
