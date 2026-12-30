# Contributing to AmpWeave

Start from `main`. For a new architecture or a change to the serving API,
open an issue describing the workload and expected behavior before writing a
large patch. For a defect, include a minimal synthetic example. For private
reports, follow the [security policy](SECURITY.md).

## Run the CPU checks

Use Rustup to install the toolchain pinned in the checkout. The default
workspace builds without CUDA. Use Python 3.11 or later for the release tools.

```sh
cargo fetch --locked
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo test --workspace --locked --offline
python3 -B -m unittest discover -s tools/ampweave -p 'test_*.py'
python3 -B -m unittest discover -s tools -p 'test_stage_release.py'
```

For native changes, follow the [build guide](README.md#build) and run a
focused regression on an allocated GPU. If hardware or weights are missing,
state which checks remain unrun. Keep the [hardware matrix](docs/model-support-matrix.md)
specific to the exact model, precision and hardware tested.

## Make the result reproducible

- Explain the failing case and the change in behavior. Include a regression
  test or a brief explanation of how to verify the change.
- For performance claims, give the baseline and candidate revisions, model
  revision, GPU type and count, power cap, sampling, draft settings, cache
  precision, prompt size and concurrency. Report prefill and decode
  separately, and distinguish per-request from aggregate throughput.
- Keep trained weights, credentials, private requests, local paths and
  machine identifiers out of the patch and its attachments. Use a small
  synthetic example or a public, pinned download instead.
- Changes to a dependency or native source pin must include the corresponding
  lockfile, notices and [SPDX inventory](SBOM.spdx.json) updates. See
  [release checks](docs/open-source-release-plan.md).

Contributions are covered by the project's [Apache-2.0 license](LICENSE).
Identify the origin and license of any third-party material.
