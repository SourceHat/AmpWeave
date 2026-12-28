# Production merge audit

This branch is the production candidate created from committed AmpWeave
ancestry at `fb93e7d`. The source worktrees remain untouched while their dirty
changes are reviewed.

## Candidate base

- Branch: `production-open-source-20261228`
- Base: `deepseek-v41-flash-1214` and `fitq-support-20261226` at the same commit
- Included history: the main AmpWeave line, DeepSeek 1214 serving work, the
  peer-prefill/perf work, Qwen API compatibility changes, and committed Mistral
  native commits through `fb93e7d`
- The native release build and Apache-2.0 metadata are now on this branch. No
  model weights are copied into the public tree.

## Dirty source worktrees

### Shared AmpWeave main

`/srv/meshify-work/projects/ampweave-v1/engine` is on `main` with uncommitted
changes to the shared protocol/API, GLM/EXL3 kernels, tests, serving docs, and
handoff. These changes must be compared with the candidate before applying;
they are not committed source history.

### DeepSeek/Mistral worktree

`/srv/meshify-work/projects/deepseek-v41-flash-1214-20261214/ampweave` is on
`deepseek-v41-flash-1214` with uncommitted shared API, DeepSeek, vision, and
Mistral changes. Mistral-specific files and the parallel agent's unfinished
work stay isolated until their tests and ownership are clear.

### FITQ worktree

`/srv/meshify-work/projects/deepseek-v41-flash-1214-20261214/ampweave-fitq` is
on `fitq-support-20261226` with uncommitted FITQ loader, codec, CUDA, tests,
fixtures, and documentation. It contains local test weights and fixtures that
must be audited for redistribution before entering a public source tree.

### Mistral qualification project

`/srv/meshify-work/projects/mistral5-nano-qualification-20261221` is a
qualification/evidence directory, not a Git worktree. Its profiles, reports,
and deployed backups are evidence inputs; they are not source to merge.

## Registered worktrees and branch policy

The repository also has many Cyber-Frost/Qwen loop experiments, text-unified
diagnostics, and detached release baselines. They remain experiment evidence.
They are not merged into production automatically. The `perf/1214-*`,
`perf/qwen4-replay-20261221`, and `text-unified-closeout` histories are already
ancestors of the candidate base.

### Qwen and Cyber-Frost model variants

Qwen4 NVFP4 and Cyber-Frost are model/runtime variants, not separate engine
families. Cyber-Frost is the abliterated Qwen-compatible checkpoint and can use
the same Qwen4 serving path when served from its EXL3 K6/K8 packs. The managed
Cyber-Frost K6/K8 profiles point at AmpWeave and share the Qwen4 replica pool;
their weights and profile metadata stay model-specific.

The currently active replicas are Qwen4 EXL3 K8 on the AmpWeave runtime. The
Cyber-Frost NVFP4 profile points at the released `/srv` checkpoint and a vLLM
launcher, but is manual (`production_routing: false`, `start_at_boot: false`)
and was not running during this audit. It must not be described as the active
Qwen deployment.

The `qwen4-nvfp4-kv-20261214` branch contains an opt-in NVFP4 K/V cache patch,
but it is based on an older tree and does not apply cleanly to this candidate.
It remains an isolated implementation reference until the patch is rebased,
reviewed, and covered by the current Qwen tests; no NVFP4 cache behavior is
claimed by this production branch yet.

## Merge gates

1. Snapshot and classify each dirty diff without changing its owner worktree.
2. Apply shared API and documentation hunks to this candidate, resolving
   duplicate edits against the candidate base.
3. Apply FITQ source and tests only after its fixture/license audit passes.
4. Apply Mistral changes only after the parallel agent marks the source stable,
   then run parity, native build, and lifecycle checks.
5. Run the complete CPU/native test matrix and strict lint on the candidate.
6. Release metadata, Apache-2.0 notices, SBOMs, and the container context are
   generated only from this candidate; publication remains the final reviewed
   action.
