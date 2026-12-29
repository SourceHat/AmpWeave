# Open Source Release Plan

This is the execution record for the AmpWeave public source release.
Publication remains a separate operator action after archive review.

## Execution status

- Steps 1-3 are implemented: the support matrix/API contract is documented,
  shared JSON streaming/schema tests pass, `/v1/models` now reports capability
  flags, and unsupported image/video parts return explicit 400 errors.
- Step 4 is complete on `main`: the Mistral native path and shared API work are
  integrated in the release commit.
- Step 5 passes: `cargo check --workspace --all-targets --locked --offline`,
  `cargo test --workspace --locked --offline`, and the native CUDA release
  build. The suite includes 60 engine, 115 core, 2 FITQ, and all other
  workspace tests; 10 CPU benchmark tests remain intentionally ignored.
- Step 6 is staged: Apache-2.0 metadata, native notices, a reproducible
  release archive, SBOM, and container context are generated from `main`.
  Model weights, local Meshify profiles, credentials, and GPU identifiers stay
  outside the public source tree.
- The 2026-12-29 local-profile audit does not promote every implemented path:
  Qwen4 K8, native Mistral FP16/FP8, and DeepSeek FITQ target-only have
  qualification evidence; Cyber-Frost, GLM5, and Inkling EXL3 have smoke
  evidence but still need full promotion gates; DeepSeek EXL3 failed runtime
  smoke; Apex, Clef, and RLCD now have current bounded receipts but still need
  long-context/soak promotion gates; missing or external workloads remain
  blocked/external. The private qualification ledger enumerates all 33 profile
  files and records the 24 AmpWeave profiles plus explicit missing-family
  entries.

## 1. Freeze the support matrix and API contract

Publish one support table in `docs/serving.md` and the README. Each row must
name the command, checkpoint family, text support, JSON support, image support,
video support, tools, and qualification status.

Current matrix:

| Backend | Text | JSON API | Image chat | Video chat | Status |
| --- | --- | --- | --- | --- | --- |
| Qwen4 / Flash Next | yes | shared layer | yes with `--vision` | no | Qwen4 K8 qualified; Flash Next unqualified |
| GLM5 Next | yes | shared layer | yes | no | valid 32x32 image smoke-tested; full gates pending |
| MiMo V2 | yes | shared layer | unqualified | no | no local qualification |
| Inkling vision GGUF | yes | shared layer | checkpoint-dependent | no | EXL3 smoke-tested; GGUF Q3/Q4 failed |
| DeepSeek V4.1 Flash vision | yes | shared layer | missing | missing | implement adapter |
| Qwen hybrid/Qwen3.5 vision | yes | shared layer | incomplete | missing | implement or mark deferred |
| Mistral 5 native | text path | shared layer | text-only | missing | native FP16/FP8 qualified; NemoSand unqualified |
| HY4 | yes | shared layer | no adapter | no adapter | document text-only |

Clef and SourceHat RLCD expose `POST /v1/systemone` instead of chat
completions; their bounded SystemOne contract receipts are private because
they contain local model and hardware details.

The API contract must state that `json_object` and `json_schema` are accepted
by Chat Completions, Completions, and Responses. It must also state whether
JSON is grammar-constrained or normalized after generation. Unsupported image
or video parts must return HTTP 400 with a model-specific capability message.

## 2. Finish JSON and high-value image work

### JSON

1. Keep the shared parser and wire format handling in `protocol.rs`.
2. Add tests for object, schema, text, malformed schema, streaming, Responses,
   `n > 1`, and tool-call continuations.
3. Run the same request matrix against every text backend.
4. Decide whether post-generation normalization is acceptable for release. If
   strict structured output is required, add tokenizer-level constrained
   decoding instead of returning fallback-shaped JSON.

### Image chat

1. Keep the existing Qwen4, Flash Next, GLM5, and MiMo adapters as the first
   qualified set.
2. Implement DeepSeek vision only after inspecting its vision tensor names,
   processor config, image marker IDs, patch geometry, and checkpoint license.
   Add a vision runner, image embeddings, KV accounting, batching, cancellation,
   and peer-rank transport.
3. Finish Qwen hybrid vision by loading the dense visual projections, connecting
   them to the recurrent text runner, and adding image-state cache keys.
4. Inspect the Mistral 5 checkpoint. If it is text-only, remove it from the
   multimodal roadmap. If it has a tower, add a separate native vision adapter.
5. Do not claim video until temporal frame transport and model-specific temporal
   embeddings are implemented.

## 3. Make unsupported capabilities explicit

The HTTP layer now rejects image parts for text-only reasoning models with a
clear 400. Extend the same policy to video, audio, unsupported image formats,
and model commands without a vision processor. Avoid silently flattening an
image content array into text.

Add capability metadata to `GET /v1/models` or a documented capability endpoint
so clients can discover `text`, `image`, `video`, `tools`, and `json_schema`
support before sending a request.

## 4. Clean and split the worktree

The current branch has a large dirty worktree from several model experiments.
Do not discard it. First inventory each changed file, then split changes into
reviewable commits:

1. shared API and JSON contract;
2. image/content parsing and explicit capability errors;
3. model-specific vision adapters;
4. scheduler/runtime changes;
5. tests and documentation;
6. release metadata and notices.

Keep experiment receipts and local model paths out of published source unless
they are intentionally sanitized reproduction fixtures. No weights or private
GPU identifiers belong in the release tree.

## 5. Run the release acceptance suite

Run CPU tests and `cargo clippy` with warnings denied on the clean review tree.
Run GPU smoke tests for every claimed backend: readiness, text, streaming,
tools, JSON object, JSON schema, cancellation, context rejection, and metrics.
For each image backend, test one image, two ordered images, image plus tools,
streaming, malformed input, and device-memory rejection. Test video separately
only after its adapter exists.

Run security checks for unauthenticated binds, SSRF-prone image URLs, image
pixel limits, path traversal, oversized JSON, request cancellation, and
credential/log redaction. Record exact GPU, driver, CUDA, Rust, dependency, and
checkpoint revisions in receipts.

## 6. Release build and publication

Build from this clean candidate, generate checksums/SBOM/notices and container
artifacts, then publish only after the archive and remote review are complete.
The engine source is Apache-2.0; model weights and external runtime profiles
remain separate artifacts.

## License gate

AmpWeave's own source is Apache-2.0. Contributor ownership and dependency
provenance are recorded in `NOTICE`, `THIRD_PARTY.md`, and the packaged native
notice directory. Each model and external vLLM profile keeps its upstream
license.

