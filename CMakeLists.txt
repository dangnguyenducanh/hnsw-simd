cmake_minimum_required(VERSION 3.24)
project(hnsw_simd CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(HNSW_NATIVE "compile everything with -march=native (the owner's prompt); default is portable x86-64-v2 + runtime dispatch" OFF)
option(HNSW_SANITIZE "ASan + UBSan, -O1" OFF)
# A second build (HNSW_NATIVE=ON in another build directory) is given another module name and directory, so it can be
# imported next to the portable one and timed in the same process.
set(HNSW_MODULE_NAME _hnswcpp CACHE STRING "name of the Python extension module")
set(HNSW_MODULE_DIR ${CMAKE_SOURCE_DIR} CACHE PATH "where the extension module is written")

# Portable baseline: no AVX in anything but the two AVX2 translation units. Release adds -O3 by itself,
# but spell it out so it does not depend on the build type.
if(HNSW_NATIVE)
  set(BASE_FLAGS -O3 -march=native)
elseif(HNSW_SANITIZE)
  set(BASE_FLAGS -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -march=x86-64-v2)
  add_link_options(-fsanitize=address,undefined)
else()
  set(BASE_FLAGS -O3 -march=x86-64-v2)
endif()
add_compile_options(${BASE_FLAGS} -Wall -Wextra)
# conda-forge's GoogleTest/Benchmark are built with a newer libstdc++ than the g++ 13 that links us
# (needs CXXABI_1.3.15). Link the environment's own libstdc++ by full path so the symbol versions resolve.
if(CMAKE_PREFIX_PATH)
  list(GET CMAKE_PREFIX_PATH 0 _prefix)
  if(EXISTS ${_prefix}/lib/libstdc++.so.6)
    add_link_options(-Wl,-rpath,${_prefix}/lib)
    link_libraries(${_prefix}/lib/libstdc++.so.6)
  endif()
endif()

find_package(pybind11 CONFIG REQUIRED)
include(FetchContent)
find_package(GTest CONFIG QUIET)
if(NOT GTest_FOUND)  # fallback not exercised on the build host (GoogleTest is installed there)
  FetchContent_Declare(googletest URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz)
  FetchContent_MakeAvailable(googletest)
endif()
find_package(benchmark CONFIG QUIET)
if(NOT benchmark_FOUND)  # likewise not exercised
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(benchmark URL https://github.com/google/benchmark/archive/refs/tags/v1.9.4.tar.gz)
  FetchContent_MakeAvailable(benchmark)
endif()

# --- kernels: three object libraries so the ISA check can look at each object file on its own ------
add_library(k_scalar OBJECT cpp/kernels_scalar.cpp)                 # baseline flags only
add_library(k_avx2 OBJECT cpp/kernels_avx2.cpp)
target_compile_options(k_avx2 PRIVATE -mavx2 -mfma)
add_library(k_misc OBJECT cpp/cpu.cpp cpp/kernels_vnni.cpp)         # cpu.cpp: baseline; vnni: AVX2 + VNNI-INT8
set_source_files_properties(cpp/kernels_vnni.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mavxvnniint8")
# the search (search_impl.h) is instantiated once per ISA, each in its own translation unit and namespace
add_library(s_scalar OBJECT cpp/search_scalar.cpp)
add_library(s_avx2 OBJECT cpp/search_avx2.cpp)
target_compile_options(s_avx2 PRIVATE -mavx2 -mfma)
foreach(t k_scalar k_avx2 k_misc s_scalar s_avx2)
  target_include_directories(${t} PUBLIC cpp)
endforeach()

# --- the Python module, written next to hnsw.py so `import _hnswcpp` works from the repo root -------
pybind11_add_module(${HNSW_MODULE_NAME} cpp/module.cpp)
target_compile_definitions(${HNSW_MODULE_NAME} PRIVATE HNSW_MODULE_NAME=${HNSW_MODULE_NAME})
target_link_libraries(${HNSW_MODULE_NAME} PRIVATE k_scalar k_avx2 k_misc s_scalar s_avx2)
set_target_properties(${HNSW_MODULE_NAME} PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${HNSW_MODULE_DIR})

# --- tests -----------------------------------------------------------------------------------------
enable_testing()
add_executable(test_kernels cpp/test_kernels.cpp)
target_link_libraries(test_kernels PRIVATE k_scalar k_avx2 k_misc GTest::gtest GTest::gtest_main)
add_test(NAME kernels COMMAND test_kernels)

# objdump from the same toolchain as the compiler
get_filename_component(CXX_DIR ${CMAKE_CXX_COMPILER} DIRECTORY)
string(REGEX REPLACE "g\\+\\+$|c\\+\\+$" "objdump" OBJDUMP_NAME ${CMAKE_CXX_COMPILER})
find_program(OBJDUMP NAMES ${OBJDUMP_NAME} objdump)
if(OBJDUMP AND NOT HNSW_NATIVE)  # with -march=native the scalar TU may legally use ymm
  add_test(NAME isa_scalar_has_no_ymm COMMAND ${CMAKE_SOURCE_DIR}/cpp/check_isa.sh ${OBJDUMP} $<TARGET_OBJECTS:k_scalar> none)
  add_test(NAME isa_avx2_has_ymm COMMAND ${CMAKE_SOURCE_DIR}/cpp/check_isa.sh ${OBJDUMP} $<TARGET_OBJECTS:k_avx2> some)
  add_test(NAME isa_scalar_search_has_no_ymm COMMAND ${CMAKE_SOURCE_DIR}/cpp/check_isa.sh ${OBJDUMP} $<TARGET_OBJECTS:s_scalar> none)
  add_test(NAME isa_avx2_search_has_ymm COMMAND ${CMAKE_SOURCE_DIR}/cpp/check_isa.sh ${OBJDUMP} $<TARGET_OBJECTS:s_avx2> some)
endif()

# --- kernel benchmark ------------------------------------------------------------------------------
add_executable(bench_kernels cpp/bench_kernels.cpp cpp/bench_simsimd.cpp)
target_link_libraries(bench_kernels PRIVATE k_scalar k_avx2 k_misc benchmark::benchmark)
# SimSIMD enables its Sierra (AVX-VNNI) path only if __AVX2_VNNI__ is defined (clang's name); GCC defines
# __AVXVNNI__ instead, so define it by hand.
set_source_files_properties(cpp/bench_simsimd.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mavxvnni;-mavxvnniint8;-D__AVX2_VNNI__=1")
# NumKong is SimSIMD's new name; v6.5.16 is the last tag that still ships include/simsimd/. Header-only.
# SOURCE_SUBDIR points at a directory without CMakeLists.txt, so only the download happens.
FetchContent_Declare(simsimd
  URL https://github.com/ashvardanian/NumKong/archive/refs/tags/v6.5.16.tar.gz
  URL_HASH SHA256=3aafa5a5e51b0959b2296ff575fa34bb42f4dac9578c6a52dd613f98fc4846fb
  SOURCE_SUBDIR include)
FetchContent_MakeAvailable(simsimd)
target_include_directories(bench_kernels PRIVATE ${simsimd_SOURCE_DIR}/include)
