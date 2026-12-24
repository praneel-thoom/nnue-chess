cmake_minimum_required(VERSION 3.24)
project(nnue_chess LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(NNUE_SANITIZE "Build with ASan and UBSan" OFF)
option(NNUE_WERROR "Treat warnings in our targets as errors" OFF)
option(NNUE_BUILD_TESTS "Build GoogleTest suites" ON)
option(NNUE_BUILD_BENCH "Build Google Benchmark microbenches" OFF)
set(NNUE_SIMD "AUTO" CACHE STRING "SIMD path: AUTO, SCALAR, NEON, AVX2")
set_property(CACHE NNUE_SIMD PROPERTY STRINGS AUTO SCALAR NEON AVX2)

include(cmake/Warnings.cmake)

if(NNUE_SIMD STREQUAL "AUTO")
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    set(NNUE_SIMD_RESOLVED "NEON")
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(NNUE_SIMD_RESOLVED "AVX2")
  else()
    set(NNUE_SIMD_RESOLVED "SCALAR")
  endif()
else()
  set(NNUE_SIMD_RESOLVED "${NNUE_SIMD}")
endif()
message(STATUS "NNUE SIMD path: ${NNUE_SIMD_RESOLVED}")

# Must come before the first target: add_compile_options only affects targets created after it,
# so a later position would silently build engine_core without the sanitizers.
if(NNUE_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
  # A Debug build has no optimization (-O0): small accessors are real calls and small struct
  # copies often become calls to the sanitizer's memcpy interceptor, so search-heavy tests run many
  # times slower than needed. The sanitizers still report at -O1 (clang's AddressSanitizer
  # documentation recommends -O1 or higher for reasonable performance), though -O1 can remove some
  # undefined behavior that -O0 would execute (D-024). Debug keeps assertions on (no NDEBUG).
  # Compile options follow CMAKE_CXX_FLAGS_DEBUG on the command line, so -O1 replaces the default
  # level. Only Debug: a Release sanitizer build keeps its own level.
  add_compile_options($<$<CONFIG:Debug>:-O1>)
  add_link_options(-fsanitize=address,undefined)
endif()

add_library(
  engine_core STATIC
  src/bench/bench.cpp
  src/board/perft.cpp
  src/board/position.cpp
  src/datagen/check.cpp
  src/datagen/filter.cpp
  src/datagen/format.cpp
  src/datagen/game.cpp
  src/datagen/run.cpp
  src/datagen/writer.cpp
  src/eval/evaluate.cpp
  src/eval/hce/hce.cpp
  src/eval/material.cpp
  src/search/move_order.cpp
  src/search/search.cpp
  src/search/tt.cpp
  src/uci/perft_command.cpp
  src/uci/uci.cpp
  src/uci/uci_text.cpp)
target_include_directories(engine_core PUBLIC src)
# The UCI loop uses std::thread, which needs an explicit thread library with GCC on Linux.
find_package(Threads REQUIRED)
target_link_libraries(engine_core PUBLIC Threads::Threads)
# SYSTEM keeps warnings from the vendored header out of our -Werror builds.
target_include_directories(engine_core SYSTEM PUBLIC third_party)
target_compile_definitions(engine_core PUBLIC NNUE_SIMD_${NNUE_SIMD_RESOLVED}=1)
if(NNUE_SIMD_RESOLVED STREQUAL "AVX2")
  target_compile_options(engine_core PUBLIC -mavx2 -mbmi2 -mpopcnt)
endif()
nnue_set_warnings(engine_core)

add_executable(engine src/main.cpp)
target_link_libraries(engine PRIVATE engine_core)
nnue_set_warnings(engine)

if(NNUE_BUILD_TESTS)
  enable_testing()
  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
  include(GoogleTest)
  add_subdirectory(tests)
endif()

if(NNUE_BUILD_BENCH)
  add_subdirectory(bench)
endif()
