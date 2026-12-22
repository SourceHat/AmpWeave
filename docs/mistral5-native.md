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

## NemoSand experiment

The experimental profiles `mistral5-nano-nemosand-fp8` and
`mistral5-nano-nemosand-fp16` are installed as disabled qualification records.
They accept the published sidecar metadata, token map, Q8_0 Engram file and
M4-Sparse adapter directory through `--nemosand-meta`, `--nemosand-token-map`,
`--nemosand-engram` and `--nemosand-adapter-dir`, with `true-hash` and
`shuffled-hash` controls. The sidecar is read-only and adapter injection is
opt-in; these profiles are experimental and unqualified until the donor
tokenizer bridge, sidecar availability, greedy parity and benchmark checks pass.
