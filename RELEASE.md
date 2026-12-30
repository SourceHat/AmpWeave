# AmpWeave 0.2.0

This release targets Linux x86-64 and CUDA 13.1. The
[prebuilt archive](https://github.com/SourceHat/AmpWeave/releases/download/v0.2.0/ampweave-0.2.0-linux-x86_64-cuda13.1.tar.gz)
contains the native server, replay and checkpoint tools, a small synthetic
fixture, documentation, benchmarks and dependency notices. Download the
[matching source](https://github.com/SourceHat/AmpWeave/releases/download/v0.2.0/ampweave-0.2.0-source.tar.gz)
or see the [qualification report](docs/qualification.md) for measured results.

## Migrating from 0.1.1

1. Install the archive in a new directory. Verify its outer checksum before
   extraction and the internal checksums afterwards. Keep the previous
   installation and launch arguments available until the replacement is ready.
2. Keep your checkpoint, tokenizer, aliases and compatible draft weights
   together. See the [recipes](docs/model-recipes.md) for image companions,
   draft switches and memory settings. No checkpoint conversion is needed
   to upgrade the runtime.
3. Check the per-request limit in `/v1/models`. Read `ampweave_kv_budget_tokens`
   and `ampweave_max_running_requests` after readiness. Old capacity figures
   are not safe configuration inputs: state, prefill scratch and growth
   reservations now affect the available pool.
4. Stop sending new requests to the previous worker. Let active and queued
   counts reach zero, stop it, and start the new executable. Check readiness,
   run the [API smoke test](docs/serving.md#local-check) and check a real
   request before restoring traffic. To roll back, drain again and use the
   previous executable and arguments. In-memory prefixes do not survive restarts.

## Changes for operators

- **Memory:** Nano counts recurrent heads once and charges retained or copied
  histories and temporary growth. DeepSeek sizes the shared pool against each
  rank, including draft and compressed-attention state. Qwen4 budgets for
  page tables and temporary cache allocations.
- **Concurrency:** optional `AMPWEAVE_KV_SLOT_THRESHOLDS` caps admission by
  live KV capacity. Omit it to keep the configured slot policy. Forward
  timing counters cover up to eight concurrent decode lanes.
- **Images:** the CPU encoder has separate bounded admission. A malformed
  image returns 400, a full encoder queue returns 429, and an unavailable
  encoder returns 503. Clients can retry overload with backoff. Image
  geometry, position and content participate in prefix identity.
- **Drafts:** sustained prompt prefill could leave DSpark with no eligible
  decode turns. The worker now interleaves bounded verification turns
  with prompt processing. Keep the model-specific drafter enabled. Use
  `"speculative_decoding": false` to check a request against its target.
  Draft acceptance is workload-dependent.
- **DeepSeek copy lookup:** with one slot and `--copy-draft`, the server
  previously rejected a five-token DSpark5 proposal after a lookup miss.
  Copy hits still propose three tokens. A miss now keeps the full neural
  proposal within the request's remaining budget. See the
  [combined lookup and fallback check](docs/serving.md#deepseek-placement).
- **Scope:** [support status](docs/model-support-matrix.md) applies to the
  listed hardware and weights. Native HY4 accepts text only. Chat does not
  accept video or audio. MiMo and Flash Next lack qualifying checkpoints.

## Install and verify

See the [build instructions](README.md#build) for a native CUDA build and
the [quick start](README.md#quick-start) for a pinned Qwen4 example. For a
binary archive, extract it, change into the extracted `ampweave` directory
and run:

```sh
sha256sum -c SHA256SUMS
./bin/ampweave --version
./bin/ampweave doctor --build-only
python3 -B tools/ampweave/fixture.py fixtures/ampweave-v1
```

The diagnostic should report `native_build: true`. It does not allocate a
GPU. After loading a chat model, run the [local API check](docs/serving.md#local-check).
The [release checks](docs/open-source-release-plan.md) explain the coverage
and how to reproduce the packaging steps.

AmpWeave source is Apache-2.0. The [SPDX inventory](SBOM.spdx.json)
describes the locked workspace and selected native sources. Weights,
tokenizers, NVIDIA drivers and third-party service images are separate.
See [third-party notices](THIRD_PARTY.md) for redistribution details.
