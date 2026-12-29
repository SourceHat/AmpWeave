# Model support and measured limits

These are hardware-specific checks of the 0.1.1 release candidates on NVIDIA
SM80 cards with CUDA 13.1. They describe the listed checkpoint and
configuration. A successful load alone is not qualification. The engine,
model weights and external runtime images are distributed separately.

- **Qualified:** passed the applicable API panel, output checks and shutdown
  on the hardware shown. A requested context limit is not a retrieval result.
- **Implemented but unqualified:** code exists, but the complete serving path
  has not passed this panel.
- **Blocked:** a matching checkpoint or adapter was unavailable for a run.
- **External:** another runtime owns this deployment.

## Qualified chat paths

Cards are count x GiB per GPU. The context column is the maximum per request,
including generated tokens. Retrieval is the size of a real prompt that
returned the exact buried value. Multiple requests draw from one shared KV
pool. The last two columns are accepted/proposed tokens on a short counting
or copy task, with greedy sampling and with temperature 0.6. Each response
matched its draft-disabled control on that task. These ratios do not estimate
acceptance on general workloads.

| Checkpoint / mode | Command | Cards | Slots | Context | Retrieval | Greedy | Sampled |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 35B K8, public quick start | serve-qwen4 | 1 x 64 | 1 | 32,768 | 29,273 | 46/48 | 45/48 |
| Qwen4 35B K8 | serve-qwen4 | 1 x 64 | 4 | 1,048,576 | 93,597 | 54/54 | 51/54 |
| Qwen4 35B K8, CPU vision | serve-qwen4 | 1 x 48 | 2 | 706,048 | 93,597 | 54/54 | 51/54 |
| Qwen4 35B K8, CUDA vision | serve-qwen4 | 1 x 48 | 2 | 359,680 | 46,277 | 54/54 | 51/54 |
| Cyber-Frost K6 | serve-qwen4 | 1 x 48 | 3 | 1,048,576 | 46,277 | 54/54 | 51/54 |
| Cyber-Frost K8 | serve-qwen4 | 1 x 48 | 2 | 706,048 | 46,277 | 54/54 | 51/54 |
| DeepSeek 1214 EXL3 2.5 | serve-deepseek | 3 x 64 | 3 | 524,288 | 33,619 | 49/50 | 48/50 |
| DeepSeek 1214 EXL3 3.4 | serve-deepseek | 4 x 64 | 1 | 524,288 | 33,619 | 49/50 | 48/50 |
| DeepSeek 1214 FITQ 2.60 | serve-deepseek | 3 x 64 | 1 | 524,288 | 33,632 | 49/50 | 48/50 |
| GLM 5.3 Flash | serve-glm5 | 3 x 64 | 4 | 524,288 | 35,837 | 29/29 | 29/29 |
| Apex Flash 1 | serve-glm5 | 3 x 64 | 4 | 524,288 | 35,837 | 29/29 | 29/29 |
| HY4 Flash 4.875 | serve-hy4 | 2 x 64 | 2 | 524,288 | 16,450 | 48/48 | 48/48 |
| HY4 Flash 8.0 | serve-hy4 | 3 x 64 | 2 | 524,288 | 16,450 | 48/48 | 48/48 |
| Inkling 2 Mini EXL3 8.6 (small pool) | serve | 1 x 64 | 2 | 1,007,360 | 37,283 | 41/43 | 41/43 |
| Inkling 2 Mini EXL3 8.6 | serve | 1 x 64 | 4 | 1,048,576 | 37,283 | 41/43 | 41/43 |
| Inkling Derisked EXL3 | serve | 1 x 64 | 2 | 1,048,576 | 37,283 | 41/43 | 41/43 |
| Inkling abliterated EXL3 (small pool) | serve | 1 x 64 | 4 | 393,216 | 18,263 | 41/43 | 41/43 |
| Inkling abliterated EXL3 | serve | 1 x 64 | 4 | 1,048,576 | 37,283 | 41/43 | 41/43 |
| Inkling Derisked GGUF Q3 | serve-gguf | 1 x 64 | 2 | 524,288 | 127,394 | 41/43 | 41/43 |
| Inkling Derisked GGUF Q4 | serve-gguf | 1 x 64 | 2 | 524,288 | 37,283 | 41/43 | 41/43 |
| Mistral 5 Nano FP16 | serve-mistral5 | 1 x 64 | 3 | 500,000 | 33,630 | 29/30 | 29/30 |
| Mistral 5 Nano FP8 KV | serve-mistral5 | 1 x 64 | 5 | 500,000 | 33,630 | 29/30 | 29/30 |
| Nano Balanced, FP16 | serve-mistral5 | 1 x 64 | 3 | 500,000 | 33,630 | 29/30 | 29/30 |
| Nano FP16 KV alternate | serve-mistral5 | 1 x 64 | 3 | 500,000 | 68,210 | 29/30 | 29/30 |
| Nano FP8 KV alternate | serve-mistral5 | 1 x 64 | 5 | 500,000 | 68,210 | 29/30 | 29/30 |
| Nano NemoSand FP16 | serve-mistral5 | 1 x 64 | 3 | 500,000 | 8,240 | 29/30 | 29/30 |
| Nano NemoSand FP8 KV | serve-mistral5 | 1 x 64 | 5 | 500,000 | 8,240 | 29/30 | 29/30 |

The standard panel checks readiness, model metadata, non-streaming and
streaming text, JSON objects and schemas, Responses output, a function call
and its continuation, a disconnected stream and recovery, concurrent requests,
over-limit rejection, prefix reuse, and clean shutdown. Vision checks add two
image orders, an image-guided tool call, malformed bytes, and a request over
the image budget. Text-only configurations reject images. All chat paths
reject audio and video parts. Run the [local check](serving.md#local-check)
on an idle server for a portable subset.

- **Qwen4, Cyber-Frost, GLM, Apex, and Inkling EXL3** passed image input on
  CPU. Qwen4 K8 also passed with CUDA vision. Enable image input explicitly
  where required by the [serving guide](serving.md#image-input).
- The [Qwen4 quick start](../README.md#quick-start) uses the published
  8.68 bpw snapshot, including its original MTP weights. Other Qwen4 rows
  use the same target with the upstream draft refreshed from revision
  `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`.
- **Mistral Nano, DeepSeek 1214, HY4, and Inkling GGUF** were tested as text
  services. The Nano rows represent separate launches of the same Balanced
  weights. NemoSand passed the API panel; an improvement in answer quality
  has not been established.
- The smaller Inkling allocations are memory budgets. The hardware column
  records physical devices. A budget cap does not turn a larger GPU into
  qualification on a smaller card.
- The [Mistral cache tests](mistral5-native.md) add an hour of capacity and
  mixed traffic per mode, including two FP16 and four FP8 requests near 500K.
  A separate [FITQ](fitq.md) run retrieved a value from 495,950 uncached tokens.
  These longer runs are separate from the shorter comparison panel.

## Other endpoints

- **Cloudflare Clef Q8_0: qualified** on one 48 GiB card using `serve-clef`. A 65,866-token request returned the expected routing decision.
- **SourceHat RLCD-27B Q8_0: qualified** on one 48 GiB card using `serve-clef`. A 65,877-token request returned the expected routing decision.

The decision endpoint is `POST /v1/systemone`. It scores choices and returns
zero generated tokens. It does not expose chat or use a draft decoder. Tests
also covered model discovery, invalid input, cancellation and recovery.

| Service | Status | Verified output |
| --- | --- | --- |
| Qwen Image 2.1 BF16, `serve-qwen-image` | Qualified | Generation and reference edit: distinct, nonempty 512 x 512 PNGs |
| MiniMax H3 Image INT8 ConvRot, `serve-minimax-h3-image` | Qualified | Generation and reference edit: distinct, nonempty 512 x 512 PNGs |
| Wan 2.2 A14B, `serve-wan` | Qualified | Text and first-frame conditioning: decodable 320 x 192 MP4, nine changing frames |
| LTX 2.5 and MiniMax H3 Video | Implemented but unqualified components | No complete native HTTP service in this release |
| Dense hybrid text and SenseNova Loop image path | Implemented but unqualified | Experimental `serve` options; see [hybrid serving](qwen-hybrid.md) |
| MiMo V2.6 Flash EXL3 and DFlash | Blocked | Matching weights unavailable. Synthetic encoder parity is not end-to-end proof. |
| Qwen3.8 Flash Next EXL3 | Blocked | Matching weights unavailable, including extended-context variants |
| Cyber-Frost NVFP4 | External | vLLM deployment; separate from the native K6/K8 packs |

Image and video checks verify the wire format, dimensions, invalid-size
rejection and nonempty output. They do not judge aesthetic quality or imply
support for arbitrary resolutions. Video encoding requires an external FFmpeg
with libx264. No checkpoints, external launchers or runtime credentials are
included.
