# GLM5 Next

AmpWeave reads the original GLM5 Next EXL3 checkpoints. The original
embedding, packed projections, expert codebooks and vocabulary head do
not need a separate conversion. A checkpoint can carry its MTP layer in
the main index or in a separate shard. The image tower can use split EXL3
Q/K/V or dense fused Q/K/V.

Inspect the components without opening a CUDA context:

    ampweave inspect-glm5 --model-dir "$MODEL"
    ampweave inspect-glm5 --model-dir "$MODEL" --draft
    ampweave inspect-glm5 --model-dir "$MODEL" --vision

The GLM 5.3 Flash check used three peer-connected 64 GiB SM80 cards.
Set `CUDA_VISIBLE_DEVICES` to their ordered UUIDs. For that checkpoint:

    ampweave serve-glm5 --model-dir "$MODEL" --served-model-name "$SERVED" \
        --max-context 524288 --kv-tokens 1829376 --max-running 4 \
        --mtp-depth 1 --vision --vision-device cpu --idle-chunk 512 \
        --transport p2p --vram-limit-mib 63488

The ordered GPU UUIDs come from CUDA_VISIBLE_DEVICES or repeatable
--device arguments. AmpWeave chooses contiguous layer ranges under the
free memory on each selected card and any --vram-limit-mib ceiling.
Host transport transfers activations between GPU stages. The KV pools,
recurrent state, and draft carry stay on their owning GPUs. Peer transport
is explicit. It verifies a small transfer and the entire allocated forward
buffer on each adjacent edge. Set --transport auto to use host staging on
an edge that cannot pass the peer checks.
Use /readyz to wait for model loading; /v1/models identifies the served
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
refer to each position independently. Image
content keys prefix reuse so changing the image cannot restore state
from a different prompt image. Image embeddings substitute for the
placeholder rows in both the target and draft. Video input is not yet
supported. With --snapshot-lock, the lock also needs to cover the
standalone draft shard and processor configuration when those components
are enabled.


Apex Flash 1 was checked independently with the same three-card layout.
Use its own model directory, tokenizer, served ID and KV pool
(1,374,976 tokens in that run). See the [support matrix](model-support-matrix.md)
for the measured lengths and draft checks.
