cmake_minimum_required(VERSION 3.20)
project(binomial_pricer LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag(-march=native HAS_MARCH_NATIVE)

add_library(pricer_cpu src/cpu_pricer.cpp src/workload.cpp)
target_include_directories(pricer_cpu PUBLIC src)
target_link_libraries(pricer_cpu PUBLIC Threads::Threads)
target_compile_options(pricer_cpu PRIVATE -Wall -Wextra -O3
  $<$<BOOL:${HAS_MARCH_NATIVE}>:-march=native>)

enable_testing()
add_executable(test_cpu tests/test_cpu.cpp)
target_link_libraries(test_cpu PRIVATE pricer_cpu)
add_test(NAME cpu COMMAND test_cpu)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME overlap
  COMMAND Python3::Interpreter ${CMAKE_SOURCE_DIR}/tests/test_overlap.py)
add_test(NAME summary
  COMMAND Python3::Interpreter ${CMAKE_SOURCE_DIR}/tests/test_summary.py)
add_test(NAME pick_fastest
  COMMAND Python3::Interpreter ${CMAKE_SOURCE_DIR}/tests/test_pick_fastest.py)
add_test(NAME run_on_gpu
  COMMAND Python3::Interpreter ${CMAKE_SOURCE_DIR}/tests/test_run_on_gpu.py)

# The GPU targets are skipped on machines without CUDA, such as a Mac.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)  # T4
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)

  add_library(pricer_gpu src/gpu_pricer.cu src/gpu_context.cu)
  target_include_directories(pricer_gpu PUBLIC src)

  add_executable(test_gpu tests/test_gpu.cu)
  target_link_libraries(test_gpu PRIVATE pricer_gpu pricer_cpu)
  add_test(NAME gpu COMMAND test_gpu)

  add_executable(bench src/bench.cu)
  target_link_libraries(bench PRIVATE pricer_gpu pricer_cpu ${CMAKE_DL_LIBS})
  add_test(NAME bench
    COMMAND Python3::Interpreter ${CMAKE_SOURCE_DIR}/tests/test_bench.py $<TARGET_FILE:bench>)

  add_executable(race_check tools/race_check.cu)
  target_link_libraries(race_check PRIVATE pricer_gpu pricer_cpu)
else()
  message(STATUS "No CUDA compiler found: building the CPU targets only")
endif()
