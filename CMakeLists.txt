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
