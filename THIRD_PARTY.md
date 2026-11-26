# Native dependency provenance

The engine source and artifacts are private. The engine license is pending.
The Rust command `meshify-tools prepare-native` stages sources by Git object ID and
preserves upstream license and notice files in `.work/native-input/licenses`.

| Component | Pin | Source used | License |
| --- | --- | --- | --- |
| vLLM | `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` (`v0.34.0`) | `csrc/quantization/marlin` device headers and AWQ repack kernel, `csrc/core/scalar_type.hpp`; the scale and zero point permutations in `crates/cuda/src/probes.rs` follow `marlin_utils.py`. | Apache-2.0 |
| FlashInfer | `61f84d72101563f78f51598dc4d9d82c24197055` (`v0.7.5.post1`) | `include/flashinfer` headers; `native/attention.cu` instantiates the paged prefill kernel with a causal mask. | Apache-2.0 for the used paged attention headers |
| ExLlamaV3 | `8c593e4e5c88da76a4aaf8f1b1838bb7c1fce4e0` (`v1.6.7`) | CUDA device code in `exllamav3/exllamav3_ext/quant/reconstruct.cu` and its headers, and the unmodified `exl3_gemv_kernel.cuh` and `exl3_kernel_map.cuh`. The stager strips the Torch host interfaces and derives `reconstruct_dot.cuh` and `reconstruct_dot_rows.cuh` from the pinned original-basis tile transform with Meshify's dot product epilogues. | MIT |
| cudarc | `0.19.10` | CUDA driver bindings from crates.io, resolved in `Cargo.lock`. | MIT OR Apache-2.0 |
| zerocopy | `0.8.64` | Safe byte views into typed host weight buffers. The existing workspace dependency is now used directly by the loader. | BSD-2-Clause OR Apache-2.0 OR MIT |

TabbyAPI is an external comparator at
`47281587fafbd69e50aaf77c7626f390811126b6`. Its application source is not
part of the Rust workspace or linked to the engine.
