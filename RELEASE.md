# AmpWeave 0.1.0 Release Candidate

This candidate contains the standalone Rust/CUDA engine, replay harness,
converter tools, tests, dependency notices, and a container recipe. It does
not contain model weights, Meshify profiles, credentials, GPU identifiers, or
local qualification logs.

## Build

- Source branch: `production-open-source-20261228`
- Mistral integration: `cb07e7e` (`a8bca1e` in this candidate)
- CUDA toolkit: 13.1
- Native targets: SM80 and SM120 kernels; SM86 engine compatibility
- Rust toolchain: 1.97.1
- License: Apache-2.0 for AmpWeave source
- Release binary SHA-256: `a3465316fff339e9d3d01ec4e75d539b6ec957ac07bf2a77e0d99bec1901f253`

Reproduce the native build with:

```sh
cargo run --release --locked -p ampweave-tools -- prepare-native
cargo build --release --locked -p ampweave --features native
```

## Verification

- `cargo check --workspace --all-targets --locked --offline`
- `cargo test --workspace --locked --offline`
- Native CUDA release build completed successfully
- Container `doctor --build-only` passed with `native_build: true`
- Release archive `SHA256SUMS` verified after extraction

The CPU suite includes JSON object/schema streaming, multimodal capability
errors, FITQ fixtures, scheduler lifecycle tests, and Mistral geometry tests.
The Mistral native qualification report is retained separately at
`/srv/meshify-work/projects/mistral5-nano-qualification-20261221/native-20261228/RESULTS.md`;
its model weights and receipts are not part of this source release.

## Supported variants

See [the model support matrix](docs/model-support-matrix.md). Qwen4 EXL3 and
Cyber-Frost EXL3 use native AmpWeave Qwen serving. Cyber-Frost NVFP4 remains a
separate pinned vLLM deployment profile and is not bundled into this engine.

## Distribution

The final archive is staged under `/srv/meshify-work/releases/` with SHA-256
`0eff4573c587836c246626cffcb916ec88c118b21063ada916d8eb23dc7ec6ab`.
The final OCI image has digest
`sha256:383c72cc96fffa97bc0abd23a4ab3243fe8951c5fd6c9e7df35d3efae2a3a3bc`;
the saved image tar has SHA-256
`b89f24aa8e2702a06f2c137fb0462530950107306d55ddcb652dc56cfb65c854`.
Publish only the archive, source tree, and container digest after the remote
repository review. Keep model checkpoints and external runtime images in
their own repositories under their upstream licenses.
