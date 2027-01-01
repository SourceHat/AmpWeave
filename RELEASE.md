# AmpWeave 0.2.1

This patch reduces repeated work in long Qwen4 conversations. It targets
Linux x86-64 with CUDA 13.1. Download the [native archive](https://github.com/SourceHat/AmpWeave/releases/download/v0.2.1/ampweave-0.2.1-linux-x86_64-cuda13.1.tar.gz)
or [matching source](https://github.com/SourceHat/AmpWeave/releases/download/v0.2.1/ampweave-0.2.1-source.tar.gz).
See the [qualification record](docs/qualification.md) for the measured scope.

## Changes for Qwen4

- When recurrent checkpoints fill, an advancing conversation preferentially
  replaces a shorter checkpoint along an already retained branch. Exact
  checkpoints and edited-tail anchors keep separate limits. A short follow-up
  keeps its matching edit anchor recent even when it creates no new checkpoint.
  The scheduler still requires a complete matching history at the restore boundary.
- Each worker can reuse up to 16 successful CPU image projections, with
  a 64 MiB limit. A hit requires the same cache scope, image bytes, position
  and geometry. Replays read hits before inserting misses so a long history
  cannot evict every match on the way through. Decoder order is unchanged.
- Compare `ampweave_cpu_vision_cache_hits_total` with
  `ampweave_cpu_vision_images_total` to distinguish reuse from new work.
  Image decoding still runs. Prefix hits and image cache hits are independent.

## Upgrading from 0.2.0

Keep your model, tokenizer, draft weights, context and launch flags. No
conversion or new service is needed. The CPU projection cache is automatic.
Cache state is local to a process; a restart, different worker, earlier edit
or memory pressure can still cause a cold request.

Install alongside the old version. Verify the checksums, stop new placements
on one worker and let active, queued and CPU image work drain before replacing
it. Check readiness, a real request and the slot and KV gauges before returning
it to rotation. To roll back, drain the worker again and launch the old
executable with its original arguments.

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
