# Model support and measured limits

Use the [deployment recipes](model-recipes.md) for loader arguments,
draft weights and companion encoders. The [qualification record](qualification.md)
lists exact test coverage, timings, memory and limitations. The tables
below are the v0.2.0 baseline. The [v0.2.1 replay](qualification.md#qwen4-cache-replay)
covers the original Qwen4 cache changes. See [0.2.2 qualification](qualification.md#multi-image-chat)
for the shared vision and checkpoint changes.

## Qualified chat paths

Each row is a separate native SM80 launch. KV is the measured shared
pool in tokens. The request limit includes the prompt and generated output.
The largest retrieval column records actual input tokens with the expected
answer. Greedy and sampled are accepted/proposed speculative tokens from
two short controlled requests, each compared with drafting off.

| Configuration | GPUs x GiB | KV positions | Slots | Request limit | Largest retrieval | Greedy | Sampled |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen4 K8, original MTP (quick start) | 1 x 64 | 32,768 | 1 | 32,768 | 31,967 | 46/48 | 45/48 |
| Qwen4 K8, CPU vision (48 GiB) | 1 x 48 | 691,456 | 2 | 691,456 | 129,852 | 54/54 | 51/54 |
| Qwen4 K8, CUDA vision (48 GiB) | 1 x 48 | 345,344 | 1 | 345,344 | 31,967 | 54/54 | 51/54 |
| Qwen4 K8, CPU vision (64 GiB) | 1 x 64 | 1,947,904 | 4 | 1,048,576 | 1,038,293 | 54/54 | 51/54 |
| Cyber-Frost EXL3 K6 | 1 x 48 | 1,287,424 | 3 | 1,048,576 | 31,967 | 54/54 | 51/54 |
| Cyber-Frost EXL3 K8 | 1 x 48 | 691,456 | 2 | 691,456 | 31,967 | 54/54 | 51/54 |
| DeepSeek 1214 EXL3 2.5 | 3 x 64 | 4,488,192 | 8 | 524,288 | 130,440 | 49/50 | 48/50 |
| DeepSeek 1214 EXL3 3.4 | 4 x 64 | 2,093,312 | 4 | 524,288 | 32,088 | 49/50 | 48/50 |
| DeepSeek 1214 FITQ 2.60 | 3 x 64 | 1,957,120 | 4 | 524,288 | 497,604 | 49/50 | 48/50 |
| GLM 5.3 Flash | 3 x 64 | 2,987,520 | 6 | 524,288 | 492,845 | 29/29 | 29/29 |
| Apex Flash 1 | 3 x 64 | 1,904,640 | 4 | 524,288 | 31,925 | 29/29 | 29/29 |
| HY4 Flash EXL3 4.875 | 2 x 64 | 1,048,576 | 2 | 524,288 | 130,440 | 48/48 | 48/48 |
| HY4 Flash EXL3 8.0 | 3 x 64 | 1,048,576 | 2 | 524,288 | 32,088 | 48/48 | 48/48 |
| Inkling 2 Mini EXL3 8.6, smaller context | 1 x 48 | 1,216,768 | 3 | 1,007,360 | 32,100 | 41/43 | 41/43 |
| Inkling 2 Mini EXL3 8.6 | 1 x 64 | 2,172,416 | 5 | 1,048,576 | 1,042,601 | 41/43 | 41/43 |
| Inkling Derisked EXL3 | 1 x 48 | 1,204,992 | 3 | 1,048,576 | 32,100 | 41/43 | 41/43 |
| Inkling Derisked EXL3 (64 GiB) | 1 x 64 | 2,160,896 | 5 | 1,048,576 | 32,100 | 41/43 | 41/43 |
| Inkling abliterated EXL3, smaller context | 1 x 48 | 1,216,768 | 3 | 393,216 | 32,100 | 41/43 | 41/43 |
| Inkling abliterated EXL3 | 1 x 48 | 1,216,768 | 3 | 1,048,576 | 32,100 | 41/43 | 41/43 |
| Inkling Derisked GGUF Q3 | 1 x 64 | 2,915,584 | 6 | 524,288 | 130,460 | 41/43 | 41/43 |
| Inkling Derisked GGUF Q4 | 1 x 64 | 2,703,616 | 6 | 524,288 | 32,100 | 41/43 | 41/43 |
| Nano Balanced, FP16 | 1 x 64 | 1,431,040 | 3 | 500,000 | 494,615 | 29/30 | 29/30 |
| Nano Balanced, FP8 KV | 1 x 64 | 2,398,976 | 5 | 500,000 | 494,615 | 29/30 | 29/30 |
| Nano Balanced, FP16 repeat B | 1 x 64 | 1,431,040 | 3 | 500,000 | 32,087 | 29/30 | 29/30 |
| Nano Balanced, FP16 repeat A | 1 x 64 | 1,431,040 | 3 | 500,000 | 32,087 | 29/30 | 29/30 |
| Nano Balanced, FP8 KV repeat | 1 x 64 | 2,398,976 | 5 | 500,000 | 32,087 | 29/30 | 29/30 |
| Nano NemoSand, FP16 | 1 x 64 | 1,535,744 | 3 | 500,000 | 32,087 | 29/30 | 29/30 |
| Nano NemoSand, FP8 KV | 1 x 64 | 2,572,032 | 5 | 500,000 | 32,087 | 29/30 | 29/30 |

- The [quick start](../README.md#quick-start) uses the original MTP block
  in the published Qwen4 pack. The other Qwen4 rows use the same target
  with a [refreshed draft](model-recipes.md#reproduce-the-qwen4-benchmarks) from revision
  `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`.
- All chat rows except native HY4 passed ordered image input, including
  tool use. The encoder runs on CPU except for the explicit Qwen4 CUDA
  comparison. [FITQ](fitq.md) and Inkling GGUF require a matching dense
  companion. A text-only pack cannot acquire vision from a flag.
- GLM 5.3 Flash [misidentified a blue image after a long prefix](glm5-next.md#image-accuracy-with-long-prefixes).
  The image endpoint tests do not guarantee recognition accuracy.
- The [Nano](mistral5-native.md) entries use the same Balanced weights.
  FP8 describes raw K/V only; the DSA index stays FP16. Repeated rows
  exercise independent starts under different served names. The
  NemoSand option is experimental and its
  effect on answer quality has not been established.
- Slots bound simultaneous activity. They do not guarantee that every
  request can grow to the request limit at the same time.

## Other endpoints

These configurations passed endpoint-specific checks. They do not use
chat speculation. Clef and RLCD score typed questions through
`POST /v1/systemone` and return zero generated tokens.

| Configuration | GPUs x GiB | Verified behavior |
| --- | --- | --- |
| Clef 27B Q8 | 1 x 48 | SystemOne, 33,100 input tokens, maximum repeated probability difference 0 |
| RLCD 27B Q8 | 1 x 48 | SystemOne, 33,111 input tokens, maximum repeated probability difference 0 |
| Qwen Image 2.1 BF16 | 1 x 48 | Generation and edit, distinct 512 x 512 PNG images |
| MiniMax H3 Image INT8 ConvRot | 1 x 64 | Generation and edit, distinct 512 x 512 PNG images |
| Wan 2.2 A14B | 1 x 48 | Text and image conditioning, decodable 320 x 192 MP4, nine frames with motion |

Checks for generated media verify the response, dimensions, invalid-size
rejection and nonempty output. They do not judge aesthetic quality.
Video encoding requires an external FFmpeg with libx264.

## Outside the qualified set

| Path | Status | Reason |
| --- | --- | --- |
| LTX 2.5 and MiniMax H3 Video | Implemented but unqualified components | No complete native HTTP service in this release |
| Dense hybrid text and SenseNova Loop image path | Implemented but unqualified | Experimental [hybrid serving](qwen-hybrid.md) options |
| MiMo V2.6 Flash EXL3 and DFlash | Blocked | Matching checkpoint dependencies unavailable; synthetic checks only |
| Qwen3.8 Flash Next EXL3 | Blocked | Missing matching weights, including extended-context variants |
| Cyber-Frost NVFP4 | External | Separate vLLM deployment, distinct from the native EXL3 K6/K8 paths |

No trained weights or third-party serving engines are bundled.
