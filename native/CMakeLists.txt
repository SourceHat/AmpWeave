cmake_minimum_required(VERSION 3.24)
execute_process(COMMAND getconf GNU_LIBC_VERSION OUTPUT_VARIABLE AMPWEAVE_LIBC
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(AMPWEAVE_LIBC MATCHES "^glibc ([0-9.]+)$" AND CMAKE_MATCH_1 VERSION_GREATER_EQUAL "2.42")
    # Compiler identification prefers CUDAFLAGS over CMAKE_CUDA_FLAGS_INIT.
    # Preserve caller flags and include the shim during the initial probe too.
    set(ENV{CUDAFLAGS}
        "$ENV{CUDAFLAGS} -U_GNU_SOURCE -D_DEFAULT_SOURCE -include \"${CMAKE_CURRENT_LIST_DIR}/cuda_glibc_compat.h\"")
endif()
project(ampweave_native LANGUAGES CXX CUDA)
find_package(CUDAToolkit 13.1 REQUIRED)
if(NOT CUDAToolkit_VERSION MATCHES "^13[.]1[.]")
    message(FATAL_ERROR "AmpWeave native kernels require CUDA toolkit 13.1")
endif()
if(NOT EXISTS "${AMPWEAVE_NATIVE_DEPS}/revisions.txt")
    message(FATAL_ERROR "Run cargo run --release --locked -p ampweave-tools -- prepare-native")
endif()
add_library(ampweave_native STATIC awq.cu attention.cu exl3.cu exl3_resident.cu exl3_span.cu
    exl3_moe.cu exl3_router.cu exl3_fixed.cu)
# FlashInfer includes __FILE__ in diagnostics. Keep the header name, not the
# absolute directory where the builder prepared the pinned dependencies.
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux")
    set_property(SOURCE attention.cu APPEND PROPERTY COMPILE_OPTIONS
        "-Xcompiler=-ffile-prefix-map=${AMPWEAVE_NATIVE_DEPS}/include=include")
endif()
add_library(ampweave_inkling OBJECT ampweave.cu inkling_attention.cu inkling_ops.cu inkling_vision.cu stock_inkling.cu)
add_library(ampweave_eager OBJECT eager.cu gguf.cu stable_gemm.cu prefetch_gemm.cu thin_gemm.cu convrot.cu
    mistral5_gpu.cu ltx.cu ltx_gemma4.cu ltx_modulation.cu ltx_sampling.cu ltx_text.cu ltx_video_vae.cu ltx_audio_vae.cu
    ltx_video_playback.cu ltx_upscale.cu
    wan.cu wan_sampling.cu wan_text.cu wan_vae.cu)
add_library(ampweave_qwen_hybrid OBJECT qwen_gdn.cu qwen_attention.cu flash_next.cu draft_head.cu qsa.cu sensenova.cu sensenova_vision.cu clef.cu glm5_sparse.cu glm5_residual.cu glm5_vision.cu hy4.cu deepseek_engram.cu)
target_sources(ampweave_qwen_hybrid PRIVATE qwen_image.cu deepseek_compress.cu deepseek_latent_pages.cu score_compact.cu)
target_sources(ampweave_qwen_hybrid PRIVATE qwen_image_vae.cu)
target_sources(ampweave_qwen_hybrid PRIVATE qwen3vl_vision.cu)
target_sources(ampweave_qwen_hybrid PRIVATE minimax_h3.cu minimax_h3_vae.cu
    minimax_h3_audio.cu minimax_h3_encode.cu)
target_sources(ampweave_qwen_hybrid PRIVATE deepseek_index.cu)
target_sources(ampweave_qwen_hybrid PRIVATE deepseek_attention.cu)
target_sources(ampweave_qwen_hybrid PRIVATE fitq.cu)
target_sources(ampweave_qwen_hybrid PRIVATE hy4_attention.cu hy4_index.cu hy4_engram.cu hy4_draft.cu)
set(AMPWEAVE_INKLING_CUDA_ARCHS "80-real;86-real;120-real" CACHE STRING
    "CUDA code images for the Inkling backend")
set(AMPWEAVE_SHARED_CUDA_ARCHS 80-real 120-real ${AMPWEAVE_INKLING_CUDA_ARCHS})
list(REMOVE_DUPLICATES AMPWEAVE_SHARED_CUDA_ARCHS)
if(NOT AMPWEAVE_REFERENCE_FLASH_DEPS)
    set(AMPWEAVE_REFERENCE_FLASH_DEPS "${AMPWEAVE_NATIVE_DEPS}")
endif()
if(EXISTS "${AMPWEAVE_REFERENCE_FLASH_DEPS}/reference-flash/flash_fwd_launch_template.h")
    add_library(ampweave_reference_flash OBJECT reference_flash.cu)
    set_target_properties(ampweave_reference_flash PROPERTIES
        CUDA_ARCHITECTURES "80"
        CUDA_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
    target_include_directories(ampweave_reference_flash PRIVATE
        "${AMPWEAVE_REFERENCE_FLASH_DEPS}/reference-flash"
        "${AMPWEAVE_REFERENCE_FLASH_DEPS}/cutlass/include")
    target_compile_definitions(ampweave_reference_flash PRIVATE
        FLASH_NAMESPACE=ampweave_fa UNFUSE_FMA FLASHATTENTION_DISABLE_DROPOUT
        FLASHATTENTION_DISABLE_ALIBI FLASHATTENTION_DISABLE_SOFTCAP FLASHATTENTION_DISABLE_LOCAL)
    target_compile_options(ampweave_reference_flash PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--extended-lambda>")
    if(EXISTS "${AMPWEAVE_REFERENCE_FLASH_DEPS}/reference-efficient/ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h")
        target_sources(ampweave_reference_flash PRIVATE reference_efficient.cu)
        target_include_directories(ampweave_reference_flash PRIVATE
            "${AMPWEAVE_REFERENCE_FLASH_DEPS}/reference-efficient")
    endif()
    target_sources(ampweave_native PRIVATE $<TARGET_OBJECTS:ampweave_reference_flash>)
endif()
if(NOT AMPWEAVE_COMFY_INT8_DEPS)
    set(AMPWEAVE_COMFY_INT8_DEPS "${AMPWEAVE_NATIVE_DEPS}")
endif()
set(COMFY_INT8_DIR "${AMPWEAVE_COMFY_INT8_DEPS}/comfy-int8")
if(EXISTS "${COMFY_INT8_DIR}/sage_attn_launcher.cu")
    add_library(ampweave_comfy_int8 OBJECT minimax_h3_int8.cu
        "${COMFY_INT8_DIR}/quant_qk_int8.cu" "${COMFY_INT8_DIR}/quant_v_int8.cu"
        "${COMFY_INT8_DIR}/sage_attn_launcher.cu")
    set_target_properties(ampweave_comfy_int8 PROPERTIES
        CUDA_ARCHITECTURES "${AMPWEAVE_SHARED_CUDA_ARCHS}"
        CUDA_STANDARD 17 POSITION_INDEPENDENT_CODE ON)
    target_compile_options(ampweave_comfy_int8 PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math;--expt-relaxed-constexpr;--extended-lambda>")
    target_sources(ampweave_native PRIVATE $<TARGET_OBJECTS:ampweave_comfy_int8>)
endif()
set_target_properties(ampweave_inkling PROPERTIES
    CUDA_ARCHITECTURES "${AMPWEAVE_INKLING_CUDA_ARCHS}"
    CUDA_STANDARD 17
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(ampweave_inkling PRIVATE "${AMPWEAVE_NATIVE_DEPS}/exl3")
target_compile_options(ampweave_inkling PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--extended-lambda>"
)
set(AMPWEAVE_Q8_PREFILL "auto" CACHE STRING "Global Inkling Q8 prefill kernel")
if(AMPWEAVE_Q8_PREFILL STREQUAL "auto" OR AMPWEAVE_Q8_PREFILL STREQUAL "register-padded")
    set(INKLING_PREFILL_DEFINITIONS AMPWEAVE_Q8_REG_PREFILL AMPWEAVE_Q8_PAD_VALUES)
    if(AMPWEAVE_Q8_PREFILL STREQUAL "auto")
        list(APPEND INKLING_PREFILL_DEFINITIONS AMPWEAVE_Q8_PREFILL_AUTO AMPWEAVE_Q8_PAD_QK)
    endif()
    set_source_files_properties(inkling_attention.cu PROPERTIES
        COMPILE_DEFINITIONS "${INKLING_PREFILL_DEFINITIONS}")
elseif(NOT AMPWEAVE_Q8_PREFILL STREQUAL "legacy")
    message(FATAL_ERROR "AMPWEAVE_Q8_PREFILL must be auto, legacy, or register-padded")
endif()
set_target_properties(ampweave_eager PROPERTIES
    CUDA_ARCHITECTURES "${AMPWEAVE_SHARED_CUDA_ARCHS}"
    CUDA_STANDARD 17
    POSITION_INDEPENDENT_CODE ON
)
set_target_properties(ampweave_qwen_hybrid PROPERTIES
    CUDA_ARCHITECTURES "${AMPWEAVE_SHARED_CUDA_ARCHS}"
    CUDA_STANDARD 17
    POSITION_INDEPENDENT_CODE ON
)
target_compile_options(ampweave_eager PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--extended-lambda>"
)
target_link_libraries(ampweave_eager PRIVATE CUDA::cudart CUDA::cublas)
target_sources(ampweave_native PRIVATE $<TARGET_OBJECTS:ampweave_inkling> $<TARGET_OBJECTS:ampweave_eager>)
target_sources(ampweave_native PRIVATE $<TARGET_OBJECTS:ampweave_qwen_hybrid>)
set_target_properties(ampweave_native PROPERTIES
    CUDA_ARCHITECTURES "80-real;120-real"
    CUDA_STANDARD 17
    POSITION_INDEPENDENT_CODE ON
)
target_compile_options(ampweave_native PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--extended-lambda>"
)
target_include_directories(ampweave_native PRIVATE
    "${AMPWEAVE_NATIVE_DEPS}/marlin"
    "${AMPWEAVE_NATIVE_DEPS}/exl3"
    "${AMPWEAVE_NATIVE_DEPS}/include"
)
target_link_libraries(ampweave_native PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt)
