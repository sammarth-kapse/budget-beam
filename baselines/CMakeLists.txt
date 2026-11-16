# Builds the authors' DARTH repository (its Faiss fork, darth_pipeline, laet_pipeline)
# and our driver against it, outside Budget Beam's core. Configured by
# scripts/build_baselines.sh, which pins and checks the sources.
cmake_minimum_required(VERSION 3.24)
project(bb_baselines LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(DARTH_SOURCE "" CACHE PATH "DARTH checkout at the pinned commit")
if(NOT EXISTS "${DARTH_SOURCE}/darth-runners/darth_pipeline.cpp")
  message(FATAL_ERROR "DARTH_SOURCE must point to the DARTH repository")
endif()

add_subdirectory(${DARTH_SOURCE} darth)

add_executable(bb_official_driver driver/official_driver.cpp
               ${DARTH_SOURCE}/common/VectorDataLoader.cpp)
target_include_directories(bb_official_driver PRIVATE ${DARTH_SOURCE})
target_link_libraries(bb_official_driver PRIVATE faiss)
