cmake_minimum_required(VERSION 3.18)
project(fibo2-ncnn-vulkan LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build" FORCE)
endif()

find_package(Threads REQUIRED)
find_package(PNG REQUIRED)
find_package(JPEG REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(WEBP REQUIRED libwebp)

# Build bundled ncnn with Vulkan + BF16 + INT8 cooperative matrix support
set(NCNN_INSTALL_SDK OFF CACHE BOOL "" FORCE)
set(NCNN_PIXEL_ROTATE OFF CACHE BOOL "" FORCE)
set(NCNN_PIXEL_AFFINE OFF CACHE BOOL "" FORCE)
set(NCNN_PIXEL_DRAWING OFF CACHE BOOL "" FORCE)
set(NCNN_VULKAN ON CACHE BOOL "" FORCE)
set(NCNN_SYSTEM_GLSLANG ON CACHE BOOL "" FORCE)
set(NCNN_SIMPLEVK ON CACHE BOOL "" FORCE)
set(NCNN_BUILD_BENCHMARK OFF CACHE BOOL "" FORCE)
set(NCNN_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(NCNN_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(NCNN_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(NCNN_DISABLE_RTTI ON CACHE BOOL "" FORCE)
set(NCNN_DISABLE_EXCEPTION ON CACHE BOOL "" FORCE)
set(NCNN_INT8 ON CACHE BOOL "" FORCE)
set(NCNN_BF16 ON CACHE BOOL "" FORCE)

# Enable only required ncnn layers for fast builds and small binary
foreach(_layer
    absval argmax batchnorm bias bnll deconvolution dropout eltwise elu exp
    innerproduct log lrn mvn pooling power prelu proposal reduction relu
    roipooling sigmoid spp threshold tile rnn lstm convolutiondepthwise
    priorbox detectionoutput deconvolutiondepthwise shufflechannel instancenorm
    reorg yolodetectionoutput yolov3detectionoutput psroipooling roialign
    hardsigmoid selu hardswish noop pixelshuffle deepcopy mish
    statisticspooling softplus gru multiheadattention convolution1d pooling1d
    convolutiondepthwise1d convolution3d convolutiondepthwise3d pooling3d
    matmul deconvolution1d deconvolutiondepthwise1d deconvolution3d
    deconvolutiondepthwise3d einsum deformableconv2d glu fold unfold
    gridsample cumulativesum copyto erf diag celu shrink spectrogram
    inversespectrogram flip
)
    set(WITH_LAYER_${_layer} OFF CACHE BOOL "" FORCE)
endforeach()

foreach(_layer
    concat convolution crop embed flatten input memorydata reshape scale slice
    softmax split tanh binaryop unaryop padding squeeze expanddims normalize
    permute interp clip packing cast swish gemm groupnorm layernorm gelu
    rmsnorm sdpa rotaryembed quantize dequantize requantize
)
    set(WITH_LAYER_${_layer} ON CACHE BOOL "" FORCE)
endforeach()

# Automatically apply our L1-cached 16x32 INT8 weight repack patch to bundled ncnn if not yet applied
set(NCNN_PATCH_FILE "${CMAKE_CURRENT_SOURCE_DIR}/patches/ncnn-fast-int8-repack.patch")
if(EXISTS "${NCNN_PATCH_FILE}" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ncnn/src/layer/vulkan/gemm_vulkan.cpp")
    find_package(Git QUIET)
    if(GIT_FOUND)
        execute_process(
            COMMAND ${GIT_EXECUTABLE} apply --check "${NCNN_PATCH_FILE}"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ncnn"
            RESULT_VARIABLE _ncnn_patch_applicable
            OUTPUT_QUIET ERROR_QUIET
        )
        if(_ncnn_patch_applicable EQUAL 0)
            message(STATUS "Applying ncnn fast INT8 repack patch...")
            execute_process(
                COMMAND ${GIT_EXECUTABLE} apply "${NCNN_PATCH_FILE}"
                WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ncnn"
                RESULT_VARIABLE _ncnn_patch_rc
            )
            if(NOT _ncnn_patch_rc EQUAL 0)
                message(WARNING "Failed to apply ${NCNN_PATCH_FILE}")
            endif()
        endif()
    endif()
endif()

add_subdirectory(third_party/ncnn)

set(GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${GENERATED_DIR}")
set(UI_HTML_HEADER "${GENERATED_DIR}/ui_html.h")
add_custom_command(
    OUTPUT "${UI_HTML_HEADER}"
    COMMAND ${CMAKE_COMMAND}
        -DINPUT_FILE=${CMAKE_CURRENT_SOURCE_DIR}/ui/index.html
        -DOUTPUT_FILE=${UI_HTML_HEADER}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_ui.cmake
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/ui/index.html ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_ui.cmake
    COMMENT "Embedding ui/index.html into ui_html.h"
)

add_library(fibo2_core STATIC
    src/custom_layers.cpp
    src/fibo_fast_layers.cpp
    src/json.cpp
    src/safetensors.cpp
    src/graph_builder.cpp
    src/runtime.cpp
    src/image_io.cpp
    src/tokenizer.cpp
    src/fibo2_prompt.cpp
    src/qwen3vl.cpp
    src/prompt_enhancer.cpp
    src/flux2_vae.cpp
    src/lora.cpp
    src/scheduler.cpp
    src/fibo2_dit.cpp
    src/pipeline.cpp
    src/ui_server.cpp
    ${UI_HTML_HEADER}
)
target_include_directories(fibo2_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${GENERATED_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ncnn/src
    ${WEBP_INCLUDE_DIRS}
)
target_link_libraries(fibo2_core PUBLIC
    ncnn
    PNG::PNG
    JPEG::JPEG
    ${WEBP_LIBRARIES}
    Threads::Threads
)

add_executable(fibo2-ncnn-vulkan src/main.cpp)
target_link_libraries(fibo2-ncnn-vulkan PRIVATE fibo2_core)

add_executable(test_ops tests/test_ops.cpp)
target_link_libraries(test_ops PRIVATE fibo2_core)

add_executable(test_te_vae tests/test_te_vae.cpp)
target_link_libraries(test_te_vae PRIVATE fibo2_core)

add_executable(bench_block tests/bench_block.cpp)
target_link_libraries(bench_block PRIVATE fibo2_core)
