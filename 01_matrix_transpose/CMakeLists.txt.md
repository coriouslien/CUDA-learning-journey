<pre>
cmake_minimum_required(VERSION 3.18)

project(01_matrix_transpose LANGUAGES CXX CUDA)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# NVIDIA RTX 5080 (Blackwell)
set(CMAKE_CUDA_ARCHITECTURES 120)

find_package(CUDAToolkit REQUIRED)

set(SOURCES
    src/transpose_shared_padded.cu
)
target_include_directories(transpose_shared_padded PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
add_executable(transpose_shared_padded ${SOURCES})

target_compile_options(transpose_shared_padded PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-warn-spills>
)

target_link_libraries(transpose_shared_padded PRIVATE
    CUDA::cudart
)
# --cache-control none does not enable L2 cache reuse. It prevents Nsight Compute 
# from explicitly flushing the caches during profiling.
#cmake --build build --target profile_warm
# Warm-cache profiling
add_custom_target(profile_warm
    COMMAND ncu
        --cache-control none
        $<TARGET_FILE:transpose_shared_padded>
    DEPENDS transpose_shared_padded
    USES_TERMINAL
)

# cmake --build build --target profile_warm
# Cold-cache profiling
add_custom_target(profile_cold
    COMMAND ncu
        --cache-control all
        $<TARGET_FILE:transpose_shared_padded>
    DEPENDS transpose_shared_padded
    USES_TERMINAL
)
</pre>
