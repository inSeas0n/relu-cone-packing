cmake_minimum_required(VERSION 3.24)
project(relu_cone_packing VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(RELU_CONE_BUILD_PYTHON "Build nanobind Python extension _relu_cone_ext" OFF)
option(RELU_CONE_BUILD_TESTS "Build C++20 parity tests and CPU microbenchmarks" ON)

add_library(relu_cone_headers INTERFACE)
target_include_directories(relu_cone_headers INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_compile_features(relu_cone_headers INTERFACE cxx_std_20)

if(RELU_CONE_BUILD_TESTS)
    include(CTest)
    enable_testing()

    add_executable(test_relu_cone
        cpp/test_relu_cone.cpp
        cpp/isa_scalar.cpp
        cpp/isa_avx2.cpp
        cpp/isa_avx512.cpp
    )
    target_link_libraries(test_relu_cone PRIVATE relu_cone_headers)

    add_executable(bench_cpu
        cpp/bench_cpu.cpp
        cpp/isa_scalar.cpp
        cpp/isa_avx2.cpp
        cpp/isa_avx512.cpp
    )
    target_link_libraries(bench_cpu PRIVATE relu_cone_headers)

    if(MSVC)
        target_compile_options(test_relu_cone PRIVATE /W3 /O2 /fp:precise /EHsc)
        target_compile_options(bench_cpu PRIVATE /W3 /O2 /fp:precise /EHsc)
        set_source_files_properties(cpp/isa_scalar.cpp PROPERTIES COMPILE_OPTIONS "/O2;/fp:precise")
        set_source_files_properties(cpp/isa_avx2.cpp PROPERTIES COMPILE_OPTIONS "/O2;/fp:precise;/arch:AVX2")
        set_source_files_properties(cpp/isa_avx512.cpp PROPERTIES COMPILE_OPTIONS "/O2;/fp:precise;/arch:AVX512")
    else()
        target_compile_options(test_relu_cone PRIVATE -Wall -Wextra -O3 -ffp-contract=off)
        target_compile_options(bench_cpu PRIVATE -Wall -Wextra -O3 -ffp-contract=off)
        set_source_files_properties(cpp/isa_scalar.cpp PROPERTIES COMPILE_OPTIONS "-O3;-ffp-contract=off;-fno-tree-vectorize")
        set_source_files_properties(cpp/isa_avx2.cpp PROPERTIES COMPILE_OPTIONS "-O3;-ffp-contract=off;-mavx2")
        set_source_files_properties(cpp/isa_avx512.cpp PROPERTIES COMPILE_OPTIONS "-O3;-ffp-contract=off;-mavx512f;-mavx512vl;-mavx512dq;-mavx512bw")
    endif()

    add_test(NAME relu_cone_cpp_parity COMMAND test_relu_cone)
endif()

if(RELU_CONE_BUILD_PYTHON)
    find_package(Python 3.14 COMPONENTS Interpreter Development.Module REQUIRED)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE nanobind_ROOT
        RESULT_VARIABLE nanobind_RC
    )
    if(NOT nanobind_RC EQUAL 0)
        message(FATAL_ERROR "Failed to locate nanobind cmake_dir via ${Python_EXECUTABLE}")
    endif()
    find_package(nanobind CONFIG REQUIRED)

    nanobind_add_module(_relu_cone_ext
        cpp/bindings.cpp
        cpp/isa_scalar.cpp
        cpp/isa_avx2.cpp
        cpp/isa_avx512.cpp
    )
    target_link_libraries(_relu_cone_ext PRIVATE relu_cone_headers)
    if(MSVC)
        target_compile_options(_relu_cone_ext PRIVATE /W3 /O2 /fp:precise /EHsc)
        set_source_files_properties(cpp/isa_scalar.cpp PROPERTIES COMPILE_OPTIONS "/O2;/fp:precise")
        set_source_files_properties(cpp/isa_avx2.cpp PROPERTIES COMPILE_OPTIONS "/O2;/fp:precise;/arch:AVX2")
        set_source_files_properties(cpp/isa_avx512.cpp PROPERTIES COMPILE_OPTIONS "/O2;/fp:precise;/arch:AVX512")
    else()
        target_compile_options(_relu_cone_ext PRIVATE -Wall -Wextra -O3 -ffp-contract=off)
        set_source_files_properties(cpp/isa_scalar.cpp PROPERTIES COMPILE_OPTIONS "-O3;-ffp-contract=off;-fno-tree-vectorize")
        set_source_files_properties(cpp/isa_avx2.cpp PROPERTIES COMPILE_OPTIONS "-O3;-ffp-contract=off;-mavx2")
        set_source_files_properties(cpp/isa_avx512.cpp PROPERTIES COMPILE_OPTIONS "-O3;-ffp-contract=off;-mavx512f;-mavx512vl;-mavx512dq;-mavx512bw")
    endif()
endif()
