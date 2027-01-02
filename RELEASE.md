# AmpWeave 0.2.2

This patch fixes long image histories on Linux x86-64 with CUDA 13.1.
Download the [native archive](https://github.com/SourceHat/AmpWeave/releases/download/v0.2.2/ampweave-0.2.2-linux-x86_64-cuda13.1.tar.gz)
or [matching source](https://github.com/SourceHat/AmpWeave/releases/download/v0.2.2/ampweave-0.2.2-source.tar.gz).
See the [qualification record](docs/qualification.md) for the measured scope.

## Image input and cache reuse

- Chat Completions and Responses now apply each vision processor's budget
  to each image separately. Previously, a later screenshot could cause a
  400 even when the prompt had plenty of room. All turns, image positions,
  tool results and reasoning stay in order.
- Vision chat accepts up to 256 MiB of JSON, including inline PNG or JPEG
  data. Models can reduce resolution to fit their input grids. Inkling
  now scales large images to fit instead of rejecting them. See the
  [serving guide](docs/serving.md#screenshot-resolution-and-limits).
- CPU vision checks the full layout before projection. It expands one
  uncached image at a time and reuses successful projections on all CPU
  vision backends. Each worker keeps at most 16 entries and 64 MiB, keyed
  by cache scope, image digest, position and geometry.
- Recurrent decoders prefer evicting redundant checkpoints on an advancing
  branch and refresh the matching edit anchor on an exact hit. Existing
  snapshot quotas, scope boundaries and restore checks remain in effect.

## Upgrading from 0.2.1

Keep your launch flags, model, tokenizer and weights. Verify the request
limit on any proxy in front of AmpWeave. The CPU cache is process-local;
cold image encoding can still take time, particularly on large frames.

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
