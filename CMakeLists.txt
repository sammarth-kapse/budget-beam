cmake_minimum_required(VERSION 3.18)
project(budget_beam LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# build/compile_commands.json for clangd; changes no compile or link flag.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Tune for the build machine. Apple Silicon wants -mcpu, x86 wants -march.
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag(-march=native HAS_MARCH_NATIVE)
check_cxx_compiler_flag(-mcpu=native HAS_MCPU_NATIVE)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64" AND HAS_MCPU_NATIVE)
  add_compile_options(-mcpu=native)
elseif(HAS_MARCH_NATIVE)
  add_compile_options(-march=native)
endif()
# Lets the compiler vectorize float sums without the unsafe parts of -ffast-math.
add_compile_options(-fno-math-errno -fno-trapping-math -fno-signed-zeros -fassociative-math)

# Use the project's interpreter to configure the Python extension.
set(Python_EXECUTABLE "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python")
if(NOT EXISTS "${Python_EXECUTABLE}" OR NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.venv/pyvenv.cfg")
  message(FATAL_ERROR "Budget Beam requires .venv/bin/python. See README.md.")
endif()
set(PYBIND11_FINDPYTHON ON)
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)

# Dependencies: use a local checkout if given, otherwise download.
include(FetchContent)
set(BB_HNSWLIB_DIR "" CACHE PATH "Path to an hnswlib checkout (optional)")
set(BB_PYBIND11_DIR "" CACHE PATH "Path to a pybind11 checkout (optional)")
if(BB_PYBIND11_DIR)
  add_subdirectory(${BB_PYBIND11_DIR} pybind11)
else()
  FetchContent_Declare(pybind11 GIT_REPOSITORY https://github.com/pybind/pybind11.git GIT_TAG v2.13.6)
  FetchContent_MakeAvailable(pybind11)
endif()
if(NOT BB_HNSWLIB_DIR)
  # Header-only: fetch the sources but do not run hnswlib's own CMake project.
  FetchContent_Declare(hnswlib GIT_REPOSITORY https://github.com/nmslib/hnswlib.git
                       GIT_TAG v0.8.0 SOURCE_SUBDIR _headers_only)
  FetchContent_MakeAvailable(hnswlib)
  set(BB_HNSWLIB_DIR ${hnswlib_SOURCE_DIR})
endif()

find_package(Threads REQUIRED)

add_library(bb_core STATIC
  cpp/src/searcher.cpp
  cpp/src/pile.cpp
  cpp/src/features.cpp
  cpp/src/frontier_ext.cpp
  cpp/src/policy.cpp
  cpp/src/runner.cpp
  cpp/src/probed_query.cpp
  cpp/src/server.cpp
  cpp/src/serve_closed.cpp
  cpp/src/hnsw_builder.cpp
  cpp/src/vamana_builder.cpp
  cpp/src/ssd_reader.cpp
  cpp/src/ssd_searcher.cpp
  cpp/src/ssd_query.cpp
  cpp/src/ssd_timed_search.cpp
  cpp/src/list_curves.cpp
  cpp/src/timed_search.cpp
  cpp/src/timed_search_each.cpp
  cpp/src/timed_search_stages.cpp
  cpp/src/walk.cpp)
target_include_directories(bb_core PUBLIC cpp/include)
target_include_directories(bb_core SYSTEM PRIVATE ${BB_HNSWLIB_DIR})
target_link_libraries(bb_core PUBLIC Threads::Threads)
target_compile_options(bb_core PRIVATE -Wall -Wextra)

pybind11_add_module(_core cpp/bindings/module.cpp cpp/bindings/vamana.cpp
                    cpp/bindings/disk.cpp cpp/bindings/timing.cpp cpp/bindings/hnsw.cpp
                    cpp/bindings/kernel.cpp cpp/bindings/walk.cpp
                    cpp/bindings/serve_closed.cpp)
target_link_libraries(_core PRIVATE bb_core)
# Build the extension straight into the Python package.
set_target_properties(_core PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/python/budget_beam)
