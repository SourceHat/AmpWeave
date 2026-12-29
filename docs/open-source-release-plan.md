# Release checks

The [support matrix](model-support-matrix.md) records what ran on hardware.
A backend is qualified for the listed checkpoint, precision, card layout
and test scope. A command appearing in `--help`, a successful file inspection
or a passing synthetic kernel test is insufficient by itself.

## 0.1.1 results

- The clean workspace passed formatting, strict CPU Clippy, 208 Rust tests
  and 18 Python tests. The default Rust run skipped 18 explicit benchmarks
  or tests requiring local checkpoints. The native build was checked with
  CUDA 13.1. The hardware runs used SM80; compiling a kernel for another
  architecture does not qualify it there.
- Across the release candidates, 35 native launches passed 786 checks.
  These include repeated configurations, precision variants, and a CPU
  versus CUDA vision comparison. They are not 35 distinct architectures.
  Each run recorded its executable digest, checkpoint identity, actual
  placement, readiness, API results and owner shutdown. The final build
  reran the affected Inkling paths, FITQ, the public Qwen4 quick start
  and the three-card HY4 variant. Earlier results are not presented as
  reruns of every model on the final binary.
- Every qualified chat configuration accepted speculative tokens in both
  greedy and sampled requests. The same prompts were run with drafting
  disabled. The checks require exact visible answers, not just HTTP 200.
  Decision, image generation and video generation endpoints use different
  checks; they are not autoregressive chat services.
- Only the two main Nano cache configurations had hour-long mixed-load
  checks. API results and bounded retrieval do not certify arbitrary
  prompts, peak concurrency, model quality or a public service SLO.

## Reproduce

Use the [locked build](../README.md#build) and
[CPU checks](../README.md#verification-and-release). For a native run,
record command arguments, toolchain, model revision and hardware. Use
an idle endpoint and the [portable smoke check](serving.md#local-check)
before a workload-specific test. For GPU examples that require an
allocation, select the reserved UUIDs in `CUDA_VISIBLE_DEVICES` and set
`AMPWEAVE_JOB_ID` to a nonempty allocation label. The label does not
reserve devices.

Build the binary distribution from a clean checkout with the full
native inputs staged. The packaging tools require Python 3.11 or later.
The examples use Cargo's default target directory.

```sh
cargo build --workspace --release --locked --features ampweave/native --bins --example inkling_tokens
cargo metadata --format-version 1 --locked --offline --features ampweave/native > target/metadata.json
python3 -B tools/stage-release.py --source . --target-dir target \
  --native-deps .work/native-input --cargo-metadata target/metadata.json \
  --out target/ampweave-linux-amd64.tar.gz
```

The packager checks the SPDX inventory against the lockfile, resolved
dependencies and pinned CUDA revisions. It requires a fresh output path.
Extract the archive, verify every checksum, run `doctor --build-only` and
rebuild the synthetic fixture as described in `BINARY.md`. The
[container build](serving.md#containers) uses the same native executable
and dependency notices. Check the image digest, entrypoint and non-root
user before deployment.

The source is [Apache-2.0](../LICENSE). The distribution includes notices
and a small synthetic format fixture. It excludes trained weights, local
deployment files, host identifiers, request logs and credentials.
