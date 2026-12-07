# The one place for the versions, the download addresses and the SHA-256
# hashes of the dependencies (ADR-001, ADR-003), and for the Kokkos and
# Kokkos Kernels options of the framework.
#
# Two kinds of callers include this file:
# - the build of the framework (SagmalKokkos.cmake, SagmalKokkosKernels.cmake,
#   SagmalGoogleTest.cmake);
# - the install script of the course image (install_kokkos.cmake, script mode).
# Thus this file contains no command that needs a project.

include_guard(GLOBAL)

# ADR-001, point 2: one exact version of Kokkos.
set(SAGMAL_KOKKOS_VERSION 5.2.2)
set(SAGMAL_KOKKOS_URL
    "https://github.com/kokkos/kokkos/releases/download/${SAGMAL_KOKKOS_VERSION}/kokkos-${SAGMAL_KOKKOS_VERSION}.tar.gz")
set(SAGMAL_KOKKOS_SHA256 d6557aaef39302282a15f9c770433d1fcdf4e961dfd6d9ed726b9d0d0f546b9f)

# ADR-001, point 4: one exact version of Kokkos Kernels, the release that
# agrees with Kokkos.
set(SAGMAL_KOKKOS_KERNELS_VERSION 5.2.2)
set(SAGMAL_KOKKOS_KERNELS_URL
    "https://github.com/kokkos/kokkos-kernels/releases/download/${SAGMAL_KOKKOS_KERNELS_VERSION}/kokkos-kernels-${SAGMAL_KOKKOS_KERNELS_VERSION}.tar.gz")
set(SAGMAL_KOKKOS_KERNELS_SHA256 4b95ac27319714a393b9a9ddf3a77fb7ffe751fe215a02084dd781856814d55f)

# ADR-003, point 1: one exact version of GoogleTest.
set(SAGMAL_GTEST_VERSION 1.17.0)
set(SAGMAL_GTEST_URL
    "https://github.com/google/googletest/releases/download/v${SAGMAL_GTEST_VERSION}/googletest-${SAGMAL_GTEST_VERSION}.tar.gz")
set(SAGMAL_GTEST_SHA256 65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c)

# The backends of Kokkos that the framework knows (ADR-001, point 3), with the
# names that Kokkos uses in its list Kokkos_DEVICES.
set(SAGMAL_KOKKOS_KNOWN_BACKENDS SERIAL OPENMP CUDA)

# The Kokkos architecture of the GPUs of bwJupyter: NVIDIA L40S, compute
# capability 8.9 (step 1 of docs/plan.md).
set(SAGMAL_DEFAULT_CUDA_ARCH ADA89)

# sagmal_check_kokkos_backends(<error_var> BACKENDS <backend>... [CUDA_ARCH <arch>])
#
# Checks the arguments of sagmal_kokkos_options(). Sets <error_var> to a text
# that names the first wrong argument, or to an empty string. The install
# script of the course image calls this function first, because it stops on a
# wrong argument with the exit code of a wrong use.
function(sagmal_check_kokkos_backends error_var)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "CUDA_ARCH" "BACKENDS")
  set(error "")
  if(arg_UNPARSED_ARGUMENTS)
    set(error "unknown arguments: ${arg_UNPARSED_ARGUMENTS}")
  elseif(NOT "SERIAL" IN_LIST arg_BACKENDS)
    set(error "the backend SERIAL is always on (ADR-001).")
  endif()
  foreach(backend IN LISTS arg_BACKENDS)
    if(error STREQUAL "" AND NOT backend IN_LIST SAGMAL_KOKKOS_KNOWN_BACKENDS)
      set(error "unknown backend '${backend}'. Known backends: ${SAGMAL_KOKKOS_KNOWN_BACKENDS}.")
    endif()
  endforeach()
  # Kokkos writes the names of its architectures in capital letters. It stops
  # on a name that differs only in case.
  if(error STREQUAL "" AND "CUDA" IN_LIST arg_BACKENDS)
    if(NOT arg_CUDA_ARCH)
      set(error "the backend CUDA needs CUDA_ARCH.")
    elseif(NOT arg_CUDA_ARCH MATCHES "^[A-Z][A-Z0-9_]*$")
      set(error "CUDA_ARCH '${arg_CUDA_ARCH}' is not a Kokkos architecture in capital letters, for example ADA89.")
    endif()
  endif()
  set(${error_var} "${error}" PARENT_SCOPE)
endfunction()

# sagmal_kokkos_options(<out_var> BACKENDS <backend>... [CUDA_ARCH <arch>])
#
# Gives the Kokkos options of the framework as a list of NAME=VALUE pairs.
# BACKENDS names the backends to switch on, with the names of
# SAGMAL_KOKKOS_KNOWN_BACKENDS. SERIAL must be in the list (ADR-001, point 3).
# CUDA_ARCH is the Kokkos architecture of the GPU, for example ADA89. It is
# required when CUDA is in the list. A wrong argument stops the configuration.
#
# The download of Kokkos in the build and the install script of the course
# image use this function. Thus the two Kokkos builds get the same options.
function(sagmal_kokkos_options out_var)
  sagmal_check_kokkos_backends(error ${ARGN})
  if(NOT error STREQUAL "")
    message(FATAL_ERROR "[FAIL] sagmal_kokkos_options: ${error}")
  endif()
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "CUDA_ARCH" "BACKENDS")

  set(options "")
  foreach(backend IN LISTS SAGMAL_KOKKOS_KNOWN_BACKENDS)
    if(backend IN_LIST arg_BACKENDS)
      list(APPEND options "Kokkos_ENABLE_${backend}=ON")
    else()
      list(APPEND options "Kokkos_ENABLE_${backend}=OFF")
    endif()
  endforeach()

  if("CUDA" IN_LIST arg_BACKENDS)
    list(APPEND options "Kokkos_ARCH_${arg_CUDA_ARCH}=ON")
  endif()

  set(${out_var} "${options}" PARENT_SCOPE)
endfunction()

# sagmal_kokkos_kernels_options(<out_var>)
#
# Gives the Kokkos Kernels options of the framework as a list of
# NAME:TYPE=VALUE entries, the form of a -D option of CMake. The download of
# Kokkos Kernels in the build and the install script of the course image use
# this function. Thus the two builds get the same options.
#
# - ADR-001, point 6: one third-party library (TPL), LAPACK with BLAS, on the
#   host. The TPLs of CUDA are off; Kokkos Kernels switches them on by
#   default when Kokkos has the backend Cuda.
# - F77_BLAS_MANGLE gives the names of the Fortran functions of BLAS and
#   LAPACK: lower case and one underscore at the end, as in the LAPACK of
#   Ubuntu and of conda-forge. Without it, Kokkos Kernels needs a Fortran
#   compiler to find the names.
# - No explicit template instantiation (ETI). The ETI of Kokkos Kernels knows
#   only the offset types int and size_t, not the offset type int64 of
#   ADR-002. The code of a student instantiates the templates that it uses.
#   The library then contains only the code that is not a template, for
#   example the calls of LAPACK.
# - No supernodal triangular solve. It needs the ETI. Without this option,
#   Kokkos Kernels switches it off itself, with a cache entry in capital
#   letters. Its own option check then stops each later configuration of a
#   build folder with a downloaded Kokkos Kernels (checked on 2026-11-26).
function(sagmal_kokkos_kernels_options out_var)
  set(${out_var}
    "KokkosKernels_ENABLE_TPL_BLAS:BOOL=ON"
    "KokkosKernels_ENABLE_TPL_LAPACK:BOOL=ON"
    "KokkosKernels_ENABLE_TPL_CUBLAS:BOOL=OFF"
    "KokkosKernels_ENABLE_TPL_CUSPARSE:BOOL=OFF"
    "KokkosKernels_ENABLE_TPL_CUSOLVER:BOOL=OFF"
    "KokkosKernels_ADD_DEFAULT_ETI:BOOL=OFF"
    "KokkosKernels_ENABLE_SUPERNODAL_SPTRSV:BOOL=OFF"
    "F77_BLAS_MANGLE:STRING=(name,NAME) name ## _"
    PARENT_SCOPE)
endfunction()
