# Pre-release worktree inventory

This inventory is for the shared AmpWeave checkout while the native Mistral
qualification is in progress. It is a review aid, not a release manifest.

## Shared engine changes

These files are the candidates for the shared API and capability review:

- `crates/engine/src/http.rs`
- `crates/engine/src/http/responses.rs`
- `crates/engine/src/protocol.rs`
- `crates/engine/src/worker.rs`
- `crates/core/src/qwen_hybrid/vision.rs`
- `crates/cuda/src/native/qwen_hybrid/vision.rs`
- `crates/cuda/src/native/deepseek/host_relay.rs`
- `crates/cuda/src/native/deepseek/pipeline.rs`
- `crates/cuda/src/native/deepseek/pipeline/prefill.rs`
- `crates/cuda/src/native/deepseek/pipeline/verification_trace.rs`
- `crates/engine/src/serve_deepseek.rs`
- `crates/cuda/src/native/gguf.rs`
- `crates/cuda/build.rs`
- `docs/serving.md`
- `README.md`

These still need file-level review against the intended API, scheduler, and
vision changes before they can be split into commits.

## Mistral-only changes to keep isolated

Do not fold these files into the shared API change while the parallel Mistral
work is active:

- `crates/core/src/chat.rs`
- `crates/core/src/gguf/mistral5.rs`
- `crates/core/src/model.rs`
- `crates/cuda/src/native/mistral5.rs`
- `crates/cuda/src/native/mistral5_device.rs`
- `crates/cuda/src/native/nemosand.rs`
- `crates/engine/src/main.rs`
- `crates/engine/src/serve_mistral5.rs`
- `docs/mistral5-native.md`
- `native/abi.h`
- `native/gguf.cu`
- `native/mistral5_gpu.cu`

Some shared files contain small Mistral conditionals. Those hunks must be
reviewed separately from the shared API work rather than copied wholesale.

## Local-only material

The ignored `.work/` receipts, `target/` directories, model snapshots, and
GPU-specific launch records remain local qualification material. They are not
source inputs and must not be copied into a public tree.

## Current checks

The no-CUDA engine test target passes 60 library tests, 5 binary tests, and 7
integration tests, with 10 CPU benchmark tests ignored. The new capability scan covers Chat and
Responses content containers, rejects unsupported video and text-model image
input with explicit errors, and ignores image-shaped tool schemas. Native
compilation and GPU qualification remain separate checks.

## Vision inspection result

The local DeepSeek V4.1 Flash checkpoint is multimodal at the model level: its
configuration declares `deepseek_v41_vision`, 32 vision blocks, a 14-pixel
patch, and a 1,024-token image budget. Its index contains `vision.patch_embed`,
`vision.blocks.*`, `vision.norm`, and `VISION.in.*` aligner tensors. It has no
processor configuration file and AmpWeave has no DeepSeek vision runner yet.
The remaining adapter work is therefore concrete: reproduce the upstream
image resize/normalization and marker layout, load the dense vision tower and
aligner, insert image embeddings into the DeepSeek prompt, and account for
image KV/pages in batching, cancellation, and peer transport before advertising
the capability.

## Security checks completed

- Non-loopback text and media servers require an API token or an explicit
  `--allow-unauthenticated` flag.
- Image chat accepts only inline PNG/JPEG data URLs; it does not fetch remote
  URLs, so the new content path does not add an SSRF route.
- Existing body limits, image patch/pixel budgets, path-sealed model loading,
  constant-time token comparison, and disconnect cleanup remain active.
- Integration coverage now sends image content to both Chat and Responses on a
  text-only model and verifies an explicit HTTP 400 capability error.
