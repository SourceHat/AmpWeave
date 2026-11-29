cmake_minimum_required(VERSION 3.24)
execute_process(COMMAND getconf GNU_LIBC_VERSION OUTPUT_VARIABLE MESHIFY_LIBC
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(MESHIFY_LIBC MATCHES "^glibc ([0-9.]+)$" AND CMAKE_MATCH_1 VERSION_GREATER_EQUAL "2.42")
    string(APPEND CMAKE_CUDA_FLAGS_INIT
        " -U_GNU_SOURCE -D_DEFAULT_SOURCE -include \"${CMAKE_CURRENT_LIST_DIR}/cuda_glibc_compat.h\"")
endif()
project(meshify_native LANGUAGES CXX CUDA)
find_package(CUDAToolkit 13.1 REQUIRED)
if(NOT CUDAToolkit_VERSION MATCHES "^13[.]1[.]")
    message(FATAL_ERROR "Meshify native kernels require CUDA toolkit 13.1")
endif()
if(NOT EXISTS "${MESHIFY_NATIVE_DEPS}/revisions.txt")
    message(FATAL_ERROR "Run cargo run --release --locked -p meshify-tools -- prepare-native")
endif()
add_library(meshify_native STATIC awq.cu attention.cu exl3.cu exl3_resident.cu eager.cu)
set_target_properties(meshify_native PROPERTIES
    CUDA_ARCHITECTURES "80-real;120-real"
    CUDA_STANDARD 17
    POSITION_INDEPENDENT_CODE ON
)
target_compile_options(meshify_native PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--extended-lambda>"
)
target_include_directories(meshify_native PRIVATE
    "${MESHIFY_NATIVE_DEPS}/marlin"
    "${MESHIFY_NATIVE_DEPS}/exl3"
    "${MESHIFY_NATIVE_DEPS}/include"
)
target_link_libraries(meshify_native PRIVATE CUDA::cudart CUDA::cublas)
