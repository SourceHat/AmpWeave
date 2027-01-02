# Release checks

The [support matrix](model-support-matrix.md) records what ran on hardware.
A backend is qualified for the listed checkpoint, precision, card layout
and test scope. A command appearing in `--help`, a successful file inspection
or a passing synthetic kernel test is insufficient by itself.

## Reading the results

Start with the [qualification report](qualification.md). Match the server
SHA-256 in the section for your version to `sha256sum bin/ampweave` in the
extracted distribution. The 0.2.2 patch covers multi-image planning, CPU projection reuse and
recurrent checkpoint retention. The 0.2.1 replay is historical. The earlier hardware matrix remains labeled 0.2.0.
The release manifest records the source commit, binary digests, build targets
and runtime dependencies. A compiled CUDA target is not a hardware result.
The report covers SM80. It separates automatic capacity measurements from
short comparisons with 0.1.1 at matched settings.

| Evidence | What to compare |
| --- | --- |
| [Chat](model-support-matrix.md#qualified-chat-paths) | Checkpoint, GPU count and memory, draft mode, request limit, shared KV, active slots and largest successful retrieval |
| [Images](qualification.md#image-input) | Encoder placement, first and repeated image requests, and overlapping text |
| [Mixed traffic](qualification.md#mixed-traffic) | Elapsed time and completed cases for each long run; a case can include multiple requests |
| [Throughput](qualification.md#matched-performance) | Actual prompt lengths, batch width, power cap, median and variability; compare versions within a row |
| [Decisions and media](model-support-matrix.md#other-endpoints) | Score repeatability, input handling and generated file validity, rather than chat token rates |

## Acceptance rules

1. Check the locked CPU workspace, Python tools, formatting and strict
   Clippy. Build the native commands, then run the applicable opt-in CUDA
   and checkpoint checks. The default CPU test run excludes hardware tests.
2. Match each launch to its executable, checkpoint and devices. Require
   readiness, correct API responses, cancellation recovery, and clean
   shutdown. Reject nonfinite results, CUDA errors, out-of-memory failures,
   stale pages and answers leaking across requests. A changed executable
   requires fresh evidence for the affected paths.
3. Compare controlled greedy and seeded sampled answers with speculation
   on and off. Require accepted proposals. Use isolated cache namespaces
   for uncached benchmarks and change exactly one image in cache tests.
   Recheck throughput losses above 5% and latency increases above 10%.
4. Build the archives twice and compare their bytes. Verify the source
   tree, binary identities, library requirements, notices, SPDX inventory
   and synthetic fixture. Test the downloaded binary with the
   [quick start](../README.md#quick-start) on hardware.

The tests exercise specific checkpoints and bounded inputs. They do not
certify answer quality on other prompts or guarantee a latency target.

## Reproduce

Use the [locked build](../README.md#build) and
[CPU checks](../CONTRIBUTING.md#run-the-cpu-checks). For a native run,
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
