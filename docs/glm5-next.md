# GLM5 Next

AmpWeave reads the original GLM5 Next EXL3 checkpoints. The original
embedding, packed projections, expert codebooks and vocabulary head do
not need a separate conversion. A checkpoint can carry its MTP layer in
the main index or in a separate shard. The image tower can use split EXL3
Q/K/V or dense fused Q/K/V.

For GLM use the complete
[5.3 Flash EXL3 snapshot](https://huggingface.co/turboderp/GLM-5.3-Flash-exl3/tree/2a30229e67012798ba9f0cd832bb78abf4c363d5).
For Apex use its own
[Flash 1 EXL3 snapshot](https://huggingface.co/SloptimistPrime/apex-flash-1-abliterated-EXL3-4bit-DGX-Spark/tree/a4c922dc57dae44a9569ec82a08a2f311636e2a6).
Keep the tokenizer, template, processor and any separate MTP shard with
the selected checkpoint. Set `MODEL` to its directory and `SERVED` to
the model ID for clients.

Inspect the components without opening a CUDA context:

    ampweave inspect-glm5 --model-dir "$MODEL"
    ampweave inspect-glm5 --model-dir "$MODEL" --draft
    ampweave inspect-glm5 --model-dir "$MODEL" --vision

For three peer-connected 64 GiB SM80 cards, set `CUDA_VISIBLE_DEVICES`
to their ordered UUIDs and start with a 524,288-token shared floor:

```sh
export AMPWEAVE_KV_SLOT_THRESHOLDS=524288,1048576,1572864,2097153,2621441,3145729,3670017
ampweave serve-glm5 --model-dir "$MODEL" --served-model-name "$SERVED" \
  --host 127.0.0.1 --port 8000 --max-context 524288 \
  --kv-tokens 524288 --auto-kv --max-running 8 \
  --mtp-depth 1 --vision --vision-device cpu --idle-chunk 512 \
  --transport p2p --vram-limit-mib 63488
```

The ordered GPU UUIDs come from `CUDA_VISIBLE_DEVICES` or repeatable
`--device` arguments. AmpWeave chooses contiguous layer ranges under the
free memory on each selected card and any `--vram-limit-mib` ceiling.
Host transport transfers activations between GPU stages. The KV pools,
recurrent state, and draft carry stay on their owning GPUs. Peer transport
is explicit. It verifies a small transfer and the entire allocated forward
buffer on each adjacent edge. Set `--transport auto` to use host staging on
an edge that cannot pass the peer checks.
Use `/readyz` to wait for model loading; `/v1/models` identifies the served
model while loading as well as after readiness.

Use `--mtp-depth 1` for the checkpoint's one-token MTP head. Both greedy
and sampled requests can propose a token. The target checks them before
returning the result. A rejection rewinds recurrent state to the known
input row; the next step overwrites the uncommitted sparse tail. The draft
shares the target embedding and vocabulary weights and maintains its own
Q8 KV. Full-page prefix snapshots restore the target recurrence and draft
carry together.

Use `--vision` to accept inline PNG or JPEG image parts in chat. The
encoder defaults to CPU. Set `--vision-device cuda` for GPU execution.
Images in a multi-image message receive ordered labels so the model can
refer to each position independently. The image content is part of the
prefix key, so changing the image cannot restore state from another
image. Image embeddings substitute for the
placeholder rows in both the target and draft. Video input is not yet
supported. With `--snapshot-lock`, the lock also needs to cover the
standalone draft shard and processor configuration when those components
are enabled.

## Image accuracy with long prefixes

GLM 5.3 Flash EXL3 misidentified a solid blue 336 x 336 PNG as black in
a 644-token prompt with 462 repeated filler tokens and reasoning disabled.
The short prompt returned blue. The long prompt made the same error in
0.1.1, in 0.2.0 with CPU and CUDA vision, and with MTP disabled. An
independent ExLlamaV3 forward on the same checkpoint and token IDs ranked
black above white and blue. The error also occurred with the whole prompt
processed in one chunk. Moving the image encoder to CUDA or disabling
drafting did not fix it.

With `"reasoning_effort": "high"`, the same checkpoint correctly
identified blue, red, green and black on both fresh and cached requests.
Each repeat reused 512 tokens, including the first 34 image positions.
With reasoning off, the blue miss repeated on both requests; the other
three colors were correct. With the same four color names supplied as
choices, all eight answers were correct even with reasoning off.

The default template also identified blue on both attempts while another
request was ingesting a long prompt. Those 26-token responses each spent
about 26 seconds in decode. Prefix reuse reduced prefill time for the
second request, but did little for decode while the other prompt was
active. For latency-sensitive traffic, test a short response during
prefill as well as on an idle replica. See the
[image results](qualification.md#image-input) for the scope of the checks.

## Historical KV settings

Earlier three-card tests used 1,829,376 shared tokens for GLM and
1,374,976 for Apex. These are historical settings, not the output of the
automatic planner. Check [live capacity](serving.md#memory-and-concurrency)
for each checkpoint and consult the [qualification record](qualification.md)
for release-specific evidence.
