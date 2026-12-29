# Model support matrix

AmpWeave publishes the engine separately from model weights and external
runtime images. Each row identifies the serving path and the evidence needed
before a Meshify profile is allowed to route production traffic.

| Variant | Checkpoint format | Serving path | Text/tools/JSON | Image/video chat | Public release status |
| --- | --- | --- | --- | --- | --- |
| Qwen4 / Flash Next | EXL3 | AmpWeave `serve-qwen4` / `serve-flash-next` | yes / yes / yes | image where `--vision` is supported / no | Qwen4 K8 is qualified; Flash Next remains unqualified |
| Cyber-Frost-35B | EXL3 K6/K8 | AmpWeave `serve-qwen4` | smoke-tested / smoke-tested / smoke-tested | checkpoint-dependent / no | K6/K8 load and basic API smoke pass; full promotion gates remain |
| Cyber-Frost-35B | NVFP4 safetensors | External pinned vLLM profile | external runtime | external runtime | Separate artifact; not bundled in AmpWeave |
| Apex Flash 1 abliterated | EXL3 | AmpWeave `serve-glm5` | prior profile evidence only | prior image path; not audited here | Implemented but unqualified in the 2026-12-29 audit |
| Cloudflare Clef | GGUF | AmpWeave `serve-clef` | implemented, no current receipt | no | Implemented but unqualified in the 2026-12-29 audit |
| DeepSeek V4.1 Flash 1214 | EXL3 or FITQ | AmpWeave `serve-deepseek` | FITQ target-only qualified; EXL3 failed current smoke / yes / yes | no / no | FITQ uses one-row prefill; DSpark and EXL3 promotion remain blocked |
| GLM5 Next | EXL3 | AmpWeave `serve-glm5` | smoke-tested / smoke-tested / smoke-tested | valid image smoke passed / no | Full promotion gates remain |
| MiMo V2 | EXL3 | AmpWeave `serve-mimo` | unqualified | unqualified / no | No local checkpoint/profile qualification receipt |
| Mistral 5 Nano | GGUF | AmpWeave `serve-mistral5` | qualified for native FP16/FP8 arms; NemoSand unqualified / yes / yes | text-only checkpoint / no | Native long-context qualification exists; variants retain separate status |
| Inkling | GGUF/EXL3 | AmpWeave `serve-gguf` / `serve` | EXL3 smoke-tested; GGUF Q3/Q4 failed / partial / no | checkpoint-dependent / no | Full promotion gates remain |
| SourceHat RLCD-27B | GGUF | AmpWeave `serve-clef` | implemented, no current receipt | no | Implemented but unqualified in the 2026-12-29 audit |
| Qwen Image / MiniMax H3 | Native image checkpoint | Dedicated image command | n/a | image generation/editing / no chat video | Image endpoints |
| Wan | Native video checkpoint | `serve-wan` | n/a | image-to-video and text-to-video | Video generation endpoint |

Cyber-Frost is an abliterated Qwen-compatible model family. Its EXL3 packs
share the Qwen4 API and native engine path, but remain separate model
checkpoints with their own tokenizer, revision, and quality receipts.

The NVFP4 row is intentionally a separate deployment path. AmpWeave does not
bundle vLLM, Python, or model weights. Operators selecting that variant must
use its pinned external launcher and retain the upstream license notices.

## Promotion gates

1. Verify the immutable checkpoint, tokenizer code, launcher/image digest, and
   GPU/driver selection.
2. Pass readiness, deterministic text, tools, JSON, and long-prefix retrieval
   checks on the target SM80 card.
3. Pass the configured context/slot geometry and a mixed-session soak without
   OOM, stale cache pages, or API failures.
4. Record the receipt and then enable `production_routing`; never promote a
   profile merely because the model loads.
