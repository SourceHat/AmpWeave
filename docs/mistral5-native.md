# Native Mistral 5

AmpWeave can load the embedded Mistral 5 Nano GGUF directly. The native path
does not invoke another serving engine and does not contain host-specific GPU
selection or Meshify policy.

```sh
ampweave serve-mistral5 \
  --model-file /srv/meshify/models/mistral5-nano/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-Q2_K.gguf \
  --device GPU-<uuid> --max-context 524288 --kv-tokens 2230000 \
  --max-running 5 --cache-mode fp8-kv-fp16-dsa \
  --served-model-name mistral-5-nano --host 0.0.0.0 --port 8210
```

Use `--cache-mode f16` and `--max-running 3` for the FP16 K/V profile. The
tokenizer is read from the GGUF automatically; `--tokenizer-dir` is optional
when an external tokenizer snapshot is preferred.

The two Meshify profiles remain separate deployment records. Promotion requires
direct greedy parity, vision and MTP checks, and the 16K/65K/490K plus five- or
three-request concurrency probes. Until those checks are run on an admitted
card, the profiles must not claim native qualification.

The native executor now includes the Mistral DSA index path on the device:
index-key layer normalization and cache append, per-token index scoring,
parallel radix top-k selection, and sparse MQA over the selected positions.
The routed path also keeps router top-k selection and expert weights on the GPU,
and the expert kernels use device-side route parallelism. The MXFP4 expert-up
kernel covers the complete expert hidden vector.

The implementation still requires a fresh model qualification before promotion.
The previous matched warm screen measured `28.31 tok/s` median against a
`28.51 tok/s` native control, while the installed DwarfStar FP16 reference
measured `47.71 tok/s` on its streaming probe. Direct greedy parity, long-context
retrieval, vision/MTP, and the throughput target must be rerun with the current
binary. The first-token route parity check now passes with eager CUDA MoE
execution; full multi-token greedy parity, vision/MTP and the throughput target
remain open, so the profiles stay unqualified.

The current release reuses a request's token-ID device buffer and gathers the
embedding directly into the normalized activation buffer. A direct GPU0 check
measured 16.66 tok/s on a 64-token decode probe and 15.63 tok/s on a 128-token
probe; these measurements do not beat the DwarfStar reference and are retained
as diagnostics only.

`AMPWEAVE_MMQ_FUSE_QKV=1` remains an unqualified diagnostic. On the same GPU0
probe it measured 18.25 tok/s (64 tokens) and 17.23 tok/s (128 tokens), about
10% above the default control, but a matched deterministic continuation
diverged at character 84. It is not enabled in a profile.

MoE graph replay is experimental and opt-in through
`AMPWEAVE_MISTRAL_MOE_GRAPHS=1`. It currently fails the route-state parity check;
the eager CUDA tail is the correctness default until graph updates are fixed.

## NemoSand experiment

The experimental profiles `mistral5-nano-nemosand-fp8` and
`mistral5-nano-nemosand-fp16` are installed as disabled qualification records.
They accept the published sidecar metadata, token map, Q8_0 Engram file and
M4-Sparse adapter directory through `--nemosand-meta`, `--nemosand-token-map`,
`--nemosand-engram` and `--nemosand-adapter-dir`, with `true-hash` and
`shuffled-hash` controls. The sidecar is read-only and adapter injection is
opt-in; these profiles are experimental and unqualified until the donor
tokenizer bridge, sidecar availability, greedy parity and benchmark checks pass.
