# Downloads, builds and installs Kokkos and then Kokkos Kernels into the same
# folder (docs/decisions.md, ADR-001, point 4). The Dockerfile of the course
# image (ADR-007, point 6) and the cache of CI use this script.
#
# Use (CMake script mode):
#
#   cmake -DPREFIX=<dir> -DBACKENDS="SERIAL;OPENMP" [-DCUDA_ARCH=<arch>]
#         [-DWORK_DIR=<dir>] [-DJOBS=<n>] -P cmake/install_kokkos.cmake
#
# PREFIX     The install folder. It must not exist or must be empty.
# BACKENDS   The Kokkos backends: SERIAL, OPENMP, CUDA. SERIAL is required.
# CUDA_ARCH  The Kokkos architecture of the GPU, only with CUDA. The default is
#            SAGMAL_DEFAULT_CUDA_ARCH of SagmalDependencies.cmake.
# WORK_DIR   A folder for the download and the build. It must not exist. The
#            script makes it and removes it at the end. The default is
#            <PREFIX>.work.
# JOBS       The number of parallel build jobs. The default is the number of
#            processor cores.
#
# The versions, the addresses, the SHA-256 hashes and the options of the two
# libraries come from SagmalDependencies.cmake, as for the download in the
# build. The C++ compiler comes from the environment variable CXX, as in each
# CMake build. With CUDA, the compiler of the two libraries is nvcc_wrapper.
# Its host compiler comes from the environment variable
# NVCC_WRAPPER_DEFAULT_COMPILER. Kokkos Kernels needs LAPACK and BLAS
# (ADR-001, point 6), for example from the package liblapack-dev of Ubuntu.
#
# Exit codes: 0 success, 1 failure, 2 wrong use (with CMake 3.29 or newer;
# older versions of CMake give 1).

cmake_minimum_required(VERSION 3.24...4.2)

include("${CMAKE_CURRENT_LIST_DIR}/SagmalDependencies.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/SagmalScripts.cmake")

set(_use "cmake -DPREFIX=<dir> -DBACKENDS=\"SERIAL;OPENMP[;CUDA]\" [-DCUDA_ARCH=<arch>] \
[-DWORK_DIR=<dir>] [-DJOBS=<n>] -P install_kokkos.cmake")

function(_sagmal_usage_error text)
  sagmal_script_usage_error(install_kokkos.cmake "${_use}" "${text}")
endfunction()

# Runs a command and stops with [FAIL] if it fails. WORK_DIR stays for the
# analysis of the failure. PREFIX can have files: the copy of nvcc_wrapper,
# or a part of the installation. The caller can remove both folders, because
# the script accepts only an empty PREFIX and a WORK_DIR that does not exist.
function(_sagmal_run description)
  execute_process(COMMAND ${ARGN} RESULT_VARIABLE result)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR
      "[FAIL] ${description} failed (result: ${result}). The folders WORK_DIR and "
      "PREFIX stay. Remove both before the next run.")
  endif()
endfunction()

# Configures, builds and installs the library <name> from the folder <folder>
# in WORK_DIR. The other arguments go to the configuration.
function(_sagmal_install name folder)
  set(build_dir "${WORK_DIR}/${folder}-build")
  _sagmal_run("The configuration of ${name}"
    "${CMAKE_COMMAND}" -S "${WORK_DIR}/${folder}" -B "${build_dir}" -G Ninja
    -DCMAKE_BUILD_TYPE=Release
    "-DCMAKE_INSTALL_PREFIX=${PREFIX}"
    -DCMAKE_CXX_STANDARD=20
    -DCMAKE_CXX_EXTENSIONS=OFF
    ${ARGN})
  _sagmal_run("The build of ${name}" "${CMAKE_COMMAND}" --build "${build_dir}" --parallel ${JOBS})
  _sagmal_run("The installation of ${name}" "${CMAKE_COMMAND}" --install "${build_dir}")
endfunction()

# The arguments.
if(NOT PREFIX)
  _sagmal_usage_error("PREFIX is not set.")
endif()
if(NOT BACKENDS)
  _sagmal_usage_error("BACKENDS is not set.")
endif()
if(NOT CUDA_ARCH)
  set(CUDA_ARCH ${SAGMAL_DEFAULT_CUDA_ARCH})
endif()
if(NOT WORK_DIR)
  set(WORK_DIR "${PREFIX}.work")
endif()
if(NOT JOBS)
  cmake_host_system_information(RESULT JOBS QUERY NUMBER_OF_PHYSICAL_CORES)
elseif(NOT JOBS MATCHES "^[1-9][0-9]*$")
  _sagmal_usage_error("JOBS must be a positive number.")
endif()
sagmal_check_kokkos_backends(backend_error BACKENDS ${BACKENDS} CUDA_ARCH ${CUDA_ARCH})
if(NOT backend_error STREQUAL "")
  _sagmal_usage_error("${backend_error}")
endif()
cmake_path(ABSOLUTE_PATH PREFIX BASE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" NORMALIZE)
cmake_path(ABSOLUTE_PATH WORK_DIR BASE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" NORMALIZE)

if(EXISTS "${PREFIX}")
  file(GLOB _prefix_content "${PREFIX}/*")
  if(_prefix_content)
    _sagmal_usage_error("PREFIX is not empty. Select a new folder.")
  endif()
endif()
# The script removes WORK_DIR at the end. Thus it uses only a folder that it
# made itself.
if(EXISTS "${WORK_DIR}")
  _sagmal_usage_error("WORK_DIR exists. Select a folder that does not exist.")
endif()

sagmal_kokkos_options(kokkos_options BACKENDS ${BACKENDS} CUDA_ARCH ${CUDA_ARCH})
list(TRANSFORM kokkos_options PREPEND "-D" OUTPUT_VARIABLE kokkos_arguments)
sagmal_kokkos_kernels_options(kokkos_kernels_options)
list(TRANSFORM kokkos_kernels_options PREPEND "-D" OUTPUT_VARIABLE kokkos_kernels_arguments)

message(NOTICE
  "[INFO] Kokkos ${SAGMAL_KOKKOS_VERSION} and Kokkos Kernels ${SAGMAL_KOKKOS_KERNELS_VERSION}: "
  "install with the backends ${BACKENDS} and ${JOBS} build jobs")

file(MAKE_DIRECTORY "${WORK_DIR}")
set(kokkos_folder "kokkos-${SAGMAL_KOKKOS_VERSION}")
set(kokkos_kernels_folder "kokkos-kernels-${SAGMAL_KOKKOS_KERNELS_VERSION}")
sagmal_download_sources("${SAGMAL_KOKKOS_URL}" "${SAGMAL_KOKKOS_SHA256}"
  "${WORK_DIR}" "${kokkos_folder}")
sagmal_download_sources("${SAGMAL_KOKKOS_KERNELS_URL}" "${SAGMAL_KOKKOS_KERNELS_SHA256}"
  "${WORK_DIR}" "${kokkos_kernels_folder}")

if("CUDA" IN_LIST BACKENDS)
  # The installed Kokkos records the path of its compiler and uses it for
  # each later build (kokkos_launch_compiler). Thus the compiler is the copy
  # of nvcc_wrapper in PREFIX, not the one in WORK_DIR, which the script
  # removes.
  file(COPY "${WORK_DIR}/${kokkos_folder}/bin/nvcc_wrapper" DESTINATION "${PREFIX}/bin")
  list(APPEND kokkos_arguments "-DCMAKE_CXX_COMPILER=${PREFIX}/bin/nvcc_wrapper")
  list(APPEND kokkos_kernels_arguments "-DCMAKE_CXX_COMPILER=${PREFIX}/bin/nvcc_wrapper")
endif()

_sagmal_install(Kokkos "${kokkos_folder}" ${kokkos_arguments})
# Kokkos Kernels, built with the Kokkos in PREFIX. The build of the framework
# looks for it in the folder of the installed Kokkos
# (SagmalKokkosKernels.cmake).
_sagmal_install("Kokkos Kernels" "${kokkos_kernels_folder}" "-DKokkos_ROOT=${PREFIX}"
  ${kokkos_kernels_arguments})

file(REMOVE_RECURSE "${WORK_DIR}")
message(NOTICE
  "[OK] Kokkos ${SAGMAL_KOKKOS_VERSION} and Kokkos Kernels ${SAGMAL_KOKKOS_KERNELS_VERSION} "
  "are installed with the backends ${BACKENDS}.")
