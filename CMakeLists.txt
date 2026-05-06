cmake_minimum_required(VERSION 3.18)
project(NeuralC++ VERSION 0.1 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

find_package(CUDAToolkit REQUIRED)
find_package(CUDNN)
find_package(LLVM REQUIRED CONFIG)

message(STATUS "Found CUDA: ${CUDAToolkit_VERSION}")
message(STATUS "Found cuDNN: ${CUDNN_VERSION}")
message(STATUS "Found LLVM: ${LLVM_PACKAGE_VERSION}")

enable_language(CUDA)
enable_testing()

option(NEURALC_BUILD_TESTS "Build unit tests" ON)
option(NEURALC_BUILD_EXAMPLES "Build examples" ON)

set(NEURALC_SOURCES
    src/core/device.cpp
    src/core/tensor.cpp
    src/memory/allocator.cpp
    src/autograd/engine.cpp
    src/autograd/tape.cpp
    src/autograd/dispatcher.cpp
    src/ops/cpu/basic_ops.cpp
    src/jit/ir/graph.cpp
    src/jit/passes/optimizer.cpp
    src/jit/codegen/llvm_codegen.cpp
)

add_library(NeuralC++ ${NEURALC_SOURCES})
target_include_directories(NeuralC++ PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(NeuralC++ PUBLIC
    CUDA::cudart
    CUDA::cublas
    ${CUDNN_LIBRARY}
    LLVM::Core
    LLVM::ExecutionEngine
    LLVM::Target
    LLVM::Analysis
)

target_compile_definitions(NeuralC++ PRIVATE
    $<$<CONFIG:Debug>:NEURALC_DEBUG>
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
)

if(NEURALC_BUILD_TESTS)
    add_subdirectory(tests)
endif()

if(NEURALC_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

install(TARGETS NeuralC++ EXPORT NeuralC++Targets)
install(DIRECTORY src/ DESTINATION include)
