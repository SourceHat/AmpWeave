# Model support matrix

AmpWeave publishes the engine separately from model weights and external
runtime images. Each row identifies the serving path and the evidence needed
before a Meshify profile is allowed to route production traffic.

| Variant | Checkpoint format | Serving path | Text/tools/JSON | Image/video chat | Public release status |
| --- | --- | --- | --- | --- | --- |
| Qwen4 / Flash Next | EXL3 | AmpWeave `serve-qwen4` / `serve-flash-next` | yes / yes / yes | image where `--vision` is supported / no | Native path; qualify each checkpoint |
| Cyber-Frost-35B | EXL3 K6/K8 | AmpWeave `serve-qwen4` | yes / yes / yes | checkpoint-dependent / no | Qwen-compatible abliterated variant; manual promotion |
| Cyber-Frost-35B | NVFP4 safetensors | External pinned vLLM profile | external runtime | external runtime | Separate artifact; not bundled in AmpWeave |
| DeepSeek V4.1 Flash 1214 | EXL3 or FITQ | AmpWeave `serve-deepseek` | yes / yes / yes | no / no | Native text path with FP8 KV and peer pipelines |
| GLM5 Next | EXL3 | AmpWeave `serve-glm5` | yes / yes / yes | yes with `--vision` / no | Native path |
| MiMo V2 | EXL3 | AmpWeave `serve-mimo` | yes / yes / yes | supported image packs / no | Native path |
| Mistral 5 Nano | GGUF | AmpWeave `serve-mistral5` | yes / yes / yes | text-only checkpoint / no | Native text path |
| Inkling | GGUF | AmpWeave `serve-gguf` | yes / model-dependent / no | model-dependent / no | Checkpoint-dependent |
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
