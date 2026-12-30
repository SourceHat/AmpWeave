# Native dependency provenance

AmpWeave's own code uses the [Apache License 2.0](LICENSE).
Third-party components and model weights keep their own licenses. The
[source inventory](SBOM.spdx.json) covers Cargo packages and selected CUDA
sources, not system libraries or the contents of a container base image.

## CUDA distribution

The native engine links NVIDIA's CUDA 13.1 Runtime (`libcudart_static.a`)
into the executable. The [CUDA Toolkit license](https://docs.nvidia.com/cuda/archive/13.1.1/eula/index.html)
lists this component in Attachment A. Redistribution is subject to its
distribution requirements (section 1.1.2). The runtime is part of the
application and is not offered separately or relicensed under Apache-2.0.
The native archive does not include the NVIDIA driver, cuBLAS, cuBLASLt
or cuDNN. A container based on NVIDIA's CUDA runtime image also inherits
the base image's separate licenses and notices.

## Source dependencies

The Rust command `ampweave-tools prepare-native` stages sources by Git object ID and
preserves upstream license and notice files in `.work/native-input/licenses`.

Binary distributions also include `notices/cargo-dependencies.json` and the
corresponding Rust notices. The jsonschema subcrates share their release's
MIT license. The [Nugine SIMD license](third_party/simd-MIT.txt) covers
`uuid-simd` and `vsimd` 0.8.0 at upstream revision
`d74c030d9dc4f3cae02146d1f497ff62726ef09a`. Bundled SentencePiece components
retain their individual notices. When a crate offers Apache-2.0 and omits a
separate license file, its inventory entry points to the shared Apache text.

| Component | Pin | Source used | License |
| --- | --- | --- | --- |
| vLLM | `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` (`v0.34.0`) | `csrc/quantization/marlin` device headers and AWQ repack kernel, `csrc/core/scalar_type.hpp`; the scale and zero point permutations in `crates/cuda/src/probes.rs` follow `marlin_utils.py`. | Apache-2.0 |
| FlashInfer | `61f84d72101563f78f51598dc4d9d82c24197055` (`v0.7.5.post1`) | `include/flashinfer` headers; `native/attention.cu` instantiates dense and paged attention kernels. | Apache-2.0 for the used attention headers |
| FlashAttention | `14c377950125c70b7a9dabf9c561fca53715ac7d` | Optional inference-only BF16 forward kernel. The stager replaces Torch error and launch checks; `native/reference_flash.cu` supplies the runtime interface. | BSD-3-Clause |
| CUTLASS | `e05f953a5b3d38adc240df2ff928e0421c2abba3` | Optional headers used to compile that FlashAttention kernel. | BSD-3-Clause |
| PyTorch memory-efficient attention | `08187d9e0fba026dc8217405802ab5381dc88d90` | Optional forward template for masked conditioning and wide VAE attention. The stager supplies local launch checks and an unused inference RNG parameter type; there is no Torch runtime linkage. | BSD-3-Clause |
| Comfy Kitchen INT8 attention | `cbc44a5b7cc3b8f910ef76ae5251c94971eb05d1` (`v0.2.41`) | CUDA INT8 Q/K/V quantizers and SageAttention forward launcher for MiniMax H3 Image. The stager makes the launcher's device cache thread-local and carries the upstream notices, including SageAttention attribution. | Apache-2.0 |
| ExLlamaV3 | `8c593e4e5c88da76a4aaf8f1b1838bb7c1fce4e0` (`v1.6.7`) | CUDA device code in `exllamav3/exllamav3_ext/quant/reconstruct.cu` and its headers, and the unmodified `exl3_gemv_kernel.cuh`, `exl3_gemm_inner.cuh`, and `exl3_kernel_map.cuh`. The stager strips the Torch host interfaces and derives `reconstruct_dot.cuh` and `reconstruct_dot_rows.cuh` from the pinned original-basis tile transform. `native/exl3_fixed.cu` adapts that transform to consume the tile directly in shared memory. | MIT |
| cudarc | `0.19.10` | CUDA driver bindings from crates.io, resolved in `Cargo.lock`. | MIT OR Apache-2.0 |
| libloading | `0.9.1` | Runtime loading of NVIDIA's cuDNN library for the LTX latent upscaler. | ISC |
| sentencepiece / sentencepiece-sys | `0.14.0` | Rust bindings and bundled upstream SentencePiece, used for the vocabulary embedded in Wan's original UMT5 safetensors. | MIT OR Apache-2.0 for the bindings; Apache-2.0 for SentencePiece |
| zerocopy | `0.8.64` | Safe byte views into typed host weight buffers. The existing workspace dependency is now used directly by the loader. | BSD-2-Clause OR Apache-2.0 OR MIT |
| half | `2.7.1` | BF16 conversion in the AmpWeave checkpoint packer. | MIT OR Apache-2.0 |
| base64 | `0.22.1` | Inline image input and image response encoding. | MIT OR Apache-2.0 |
| image | `0.25.10` | Image decoding, resizing and PNG encoding. | MIT OR Apache-2.0 |
| png | `0.18.1` | PNG encoder and decoder used through image. | MIT OR Apache-2.0 |
| zune-jpeg | `0.5.15` | JPEG decoder used through image. | MIT OR Apache-2.0 OR Zlib |
| image-webp | `0.2.5` | WebP decoding used through image. | MIT OR Apache-2.0 |
| multer | `3.1.0` | Multipart image uploads parsed through Axum. | MIT |

TabbyAPI is an external comparator at
`47281587fafbd69e50aaf77c7626f390811126b6`. Its application source is not
part of the Rust workspace or linked to the engine.

The FITQ 2.0 implementation follows [FITQ by Morrowmake](https://github.com/Morrowmake/fitq/tree/d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8)
(Copyright 2026 Morrowmake). The format specification and synthetic test
vectors are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The single and sharded fixtures are included with reduced expected hashes.
The upstream Apache-2.0 reader is an independent comparator only.

The DeepSeek V4.1 Engram reader implements the checkpoint's n-gram
addressing rules and is tested against vLLM's Apache-2.0 reference.
Its seed expansion and PCG64 output are compatible with NumPy's
BSD-3-Clause random generator. Neither NumPy nor vLLM is required
at runtime for Engram lookups.

The native DeepSeek V4.1 DSpark implementation is checked against the
Apache-2.0 vLLM formulation and the checkpoint's original EXL3 layers.
The independent test reconstructs projections with the existing EXL3
reference; neither vLLM nor PyTorch is linked into native serving.

The DeepSeek V4.1 text formatter in `crates/core/src/chat/deepseek41.rs`
follows vLLM's Apache-2.0 `vllm/tokenizers/deepseek_v41_encoding.py` and
retains its tool instructions and attribution.

MiniMax INT8 ConvRot compatibility is compared against Comfy Kitchen
`v0.2.41` (Apache-2.0), including the BF16 activation rounding in its
CUDA INT8 reference. Only the selected CUDA INT8 attention sources are
compiled into the engine. They do not use the upstream Python bindings.

The optional FlashAttention and CUTLASS pins match the source links in
the reference Torch build at `08187d9e0fba026dc8217405802ab5381dc88d90`.
The native path uses the same separate multiply and add in the softmax.
It does not link against Torch.

The Wan 2.1 BF16 video decoder is compared against ComfyUI's Wan VAE,
which credits the Alibaba Wan Team implementation. The native decoder
uses the original checkpoint layout and does not load ComfyUI or Torch.
Video serving uses FFmpeg and its libx264 encoder as a separate
executable over pipes. They are not linked into the Rust engine.

The native LTX and MiniMax H3 audio decoders share a Rust and CUDA
implementation of NVIDIA BigVGAN's AMP1 generator and alias-free
SnakeBeta activation. The LTX comparison uses the external ComfyUI
vocoder, including its bandwidth extension. No BigVGAN Python code,
ComfyUI, or Torch is linked into native audio serving.

LTX video playback compares its tile order and blend against the pinned
external ComfyUI worker. The pixel noise kernel uses NVIDIA cuRAND's
Philox normals in the order of PyTorch's CUDA distribution kernel at
`08187d9e0fba026dc8217405802ab5381dc88d90`. It does not link PyTorch.

The LTX latent upscaler uses cuDNN 9 for BF16 convolution. Obtain cuDNN
separately under NVIDIA's license; it is not bundled. The native group
normalization uses the reduction and rounding order checked against
ATen in the pinned PyTorch release.

## DwarfStar reference

The Mistral 5 Nano vision path implements the embedded GGUF layout,
Pixtral preprocessing, spatial rotary positions and patch merging described
in [DwarfStar's ds4.c](https://github.com/antirez/ds4/blob/dd23541a2df726dae82fbba1cbb4fb233a6e5f02/ds4.c).
AmpWeave uses its own Rust and CUDA execution paths and does not need a
DwarfStar process. The upstream notice follows:

```text
MIT License

Copyright (c) 2026 The ds4.c authors
Copyright (c) 2023-2026 The ggml authors
Copyright (c) 2023 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
