# AmpWeave 0.1.1

This release fixes multi-row verification on DeepSeek FITQ, adds CPU image
encoding, and makes malformed structured output an explicit error. See
[the hardware results](docs/model-support-matrix.md) before choosing a
checkpoint, card count, context budget or draft mode.

## Changes for operators

- **Vision:** enabled image towers run on CPU by default. Set
  `--vision-device cuda` to prioritize latency over KV capacity. The
  [image guide](docs/serving.md#image-input) includes measured tradeoffs.
- **Speculation:** the [startup switches](docs/serving.md#speculative-decoding)
  are model-specific. The FITQ recipe uses a matching EXL3 donor and DSpark5.
  The dense CUDA projection now covers every column of a multi-row tile.
  Inkling supports verified prompt lookup and no longer repeats a direct
  answer after the first completed message.
- **Structured output:** valid object and schema responses work with streaming,
  tools and continuations. Invalid generated content returns HTTP 422 or a
  stream failure instead of a synthetic answer. Clients should handle
  `invalid_model_output` and avoid assuming a 200 stream always completes.
- **Mistral:** the embedded Tekken tokenizer groups digits from the right.
  `--request-context` caps prompt plus output independently of the internal
  cache ceiling. Both Balanced cache modes were checked with MTP.
- **Metadata:** image and video generation report engine-specific metadata
  under `ampweave`. Check `/v1/models` for chat capabilities and `/metrics`
  for the live KV budget and draft counters.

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
