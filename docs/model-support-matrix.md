# Model support matrix

AmpWeave publishes the engine separately from model weights and external
runtime images. Each row identifies the serving path and the evidence needed
before a Meshify profile is allowed to route production traffic.

| Variant | Checkpoint format | Serving path | Public release status | Meshify routing |
| --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | EXL3 K8 | AmpWeave `serve-qwen4` | Production-qualified on the current SM80 Qwen pool | Active |
| Cyber-Frost-35B | EXL3 K6/K8 | AmpWeave `serve-qwen4` | Supported Qwen-compatible abliterated variant; qualify each pack before promotion | Manual/opt-in |
| Cyber-Frost-35B | NVFP4 safetensors | Pinned external vLLM profile | Artifact and basic CUDA/tool-loop checks pass; retrieval/geometry qualification remains open | Disabled until gate passes |

Cyber-Frost is an abliterated Qwen-compatible model family. Its EXL3 packs
share the Qwen4 API and native engine path, but remain separate model
checkpoints with their own tokenizer, revision, and quality receipts.

The NVFP4 row is intentionally a separate deployment path. AmpWeave does not
bundle vLLM, Python, or the model weights. The operator profile must keep the
NVFP4 checkpoint on `/srv`, use the pinned launcher/image, and retain its
upstream license notices. The current receipt records successful CUDA startup
and tool-loop checks, but the one-million-token geometry check reported
`retrieval_matched: false`; therefore the profile stays non-routed until that
failure is reproduced and fixed, followed by a clean long-context and soak
qualification.

## Promotion gates

1. Verify the immutable checkpoint, tokenizer code, launcher/image digest, and
   GPU/driver selection.
2. Pass readiness, deterministic text, tools, JSON, and long-prefix retrieval
   checks on the target SM80 card.
3. Pass the configured context/slot geometry and a mixed-session soak without
   OOM, stale cache pages, or API failures.
4. Record the receipt and then enable `production_routing`; never promote a
   profile merely because the model loads.
