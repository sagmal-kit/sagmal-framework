# The SAGMAL framework: it runs and checks the programming project of the
# course SAGMAL (docs/architecture.md). Build it with a preset of
# CMakePresets.json, for example:
#
#   cmake --preset host-debug
#   cmake --build --preset host-debug
#   ctest --preset host-debug

# ADR-007, point 2: CMake 3.24 as the minimum. FIND_PACKAGE_ARGS of
# FetchContent_Declare (ADR-001) needs it.
cmake_minimum_required(VERSION 3.24...4.2)

# The version of the framework and of its student-facing interface. It is the
# one place for the version: CMake writes it into sagmal/version.hpp.
# Versions are 0.x before the hand-out and 1.0.0 at the hand-out
# (docs/architecture.md, section 7).
project(sagmal
  VERSION 0.2.0
  DESCRIPTION "Framework that runs and checks the programming project of the course SAGMAL"
  LANGUAGES CXX)

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")

if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  message(STATUS "[INFO] No build type given. The build type is Release.")
endif()

# ADR-007, point 1: C++20 without compiler extensions, also for the
# dependencies that the build downloads.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(SagmalDependencies)
include(SagmalBuildOptions)
include(SagmalKokkos)
include(SagmalKokkosKernels)
# The build data: version, commit, compiler (docs/architecture.md, 13.12).
include(SagmalBuildInfo)
# The function sagmal_add_runner (docs/architecture.md, 10.9 and 13.8).
include(SagmalRunner)

# The version header of the module core (docs/architecture.md, section 3).
configure_file(include/sagmal/version.hpp.in
  "${PROJECT_BINARY_DIR}/include/sagmal/version.hpp" @ONLY)

# The libraries of the Kokkos forms: Kokkos, and Kokkos Kernels with LAPACK
# and BLAS (ADR-001, points 4 and 6). Each target of the framework and of a
# student that uses Kokkos links this target, also each runner program
# (docs/architecture.md, 10.9).
add_library(sagmal_kokkos INTERFACE)
add_library(sagmal::kokkos ALIAS sagmal_kokkos)
target_link_libraries(sagmal_kokkos INTERFACE Kokkos::kokkos Kokkos::kokkoskernels)

# The graph problems of this source tree (docs/architecture.md, section 3).
# The public version can leave out the files of a problem until all students
# get the parts of the graph algorithms at the same time (ADR-014). The
# build then has no code, no skeleton and no test of that problem.
set(SAGMAL_PROBLEMS)
foreach(problem IN ITEMS cc)
  if(EXISTS "${PROJECT_SOURCE_DIR}/src/problems/${problem}")
    list(APPEND SAGMAL_PROBLEMS ${problem})
  endif()
endforeach()

# The libraries of the modules (src/CMakeLists.txt).
add_subdirectory(src)

# The tools of the graph suite (tools/): the converter. A project that uses
# the framework as a dependency does not build them by default.
option(SAGMAL_BUILD_TOOLS "Build the tools of the graph suite" ${PROJECT_IS_TOP_LEVEL})
if(SAGMAL_BUILD_TOOLS)
  add_subdirectory(tools)
endif()

# The tests of the framework. A project that uses the framework as a
# dependency does not build them by default.
option(SAGMAL_BUILD_TESTS "Build the tests of the framework" ${PROJECT_IS_TOP_LEVEL})
if(SAGMAL_BUILD_TESTS)
  enable_testing()
  include(SagmalGoogleTest)
  add_subdirectory(tests)
endif()

# ADR-006, point 1: the hidden material is in the folder hidden/. The build
# adds it only if it exists. The public version has no such folder.
if(EXISTS "${PROJECT_SOURCE_DIR}/hidden/CMakeLists.txt")
  add_subdirectory(hidden)
endif()
