# How the build gets Kokkos (docs/decisions.md, ADR-001).
#
# One call does two things: FetchContent_Declare with FIND_PACKAGE_ARGS. The
# build uses an installed Kokkos of the exact version if find_package() finds
# it. Else the build downloads the release archive, checks its SHA-256 hash
# and builds Kokkos as a part of this project.
#
# Where find_package() looks: first in a Kokkos root of the caller, the CMake
# variable or the environment variable Kokkos_ROOT (also KOKKOS_ROOT with
# CMake 3.27 or newer). If the caller sets no root: in the environment
# variable SAGMAL_KOKKOS_HOST_ROOT, or in SAGMAL_KOKKOS_CUDA_ROOT if the
# backend Cuda is on. The course image sets these two variables
# (docker/Dockerfile).
#
# The result is the target Kokkos::kokkos and the list SAGMAL_KOKKOS_BACKENDS
# of the backends that the build requested.

include_guard(GLOBAL)

include(FetchContent)
include(SagmalDependencies)
include(SagmalBuildOptions)

option(SAGMAL_ENABLE_OPENMP "Kokkos backend OpenMP for the CPU threads" ON)
option(SAGMAL_ENABLE_CUDA "Kokkos backend Cuda for an NVIDIA GPU" OFF)
set(SAGMAL_CUDA_ARCH "${SAGMAL_DEFAULT_CUDA_ARCH}" CACHE STRING
  "Kokkos architecture of the GPU for a downloaded Kokkos (ADA89: NVIDIA L40S of bwJupyter)")

# ADR-001, point 3: Serial is always on.
set(SAGMAL_KOKKOS_BACKENDS SERIAL)
if(SAGMAL_ENABLE_OPENMP)
  list(APPEND SAGMAL_KOKKOS_BACKENDS OPENMP)
endif()
if(SAGMAL_ENABLE_CUDA)
  list(APPEND SAGMAL_KOKKOS_BACKENDS CUDA)
endif()

# The options of a downloaded Kokkos. An installed Kokkos ignores them, because
# its backends are fixed (ADR-001, point 3).
sagmal_kokkos_options(_sagmal_kokkos_options
  BACKENDS ${SAGMAL_KOKKOS_BACKENDS} CUDA_ARCH ${SAGMAL_CUDA_ARCH})
foreach(_sagmal_option IN LISTS _sagmal_kokkos_options)
  string(REPLACE "=" ";" _sagmal_pair "${_sagmal_option}")
  list(GET _sagmal_pair 0 _sagmal_name)
  list(GET _sagmal_pair 1 _sagmal_value)
  set(${_sagmal_name} ${_sagmal_value} CACHE BOOL
    "Set by the SAGMAL framework from SAGMAL_ENABLE_* (cmake/SagmalKokkos.cmake)" FORCE)
endforeach()

# The cache keeps the GPU architecture of an earlier configuration. If
# SAGMAL_CUDA_ARCH changes, or if Cuda goes off, the old entry must go. Else a
# downloaded Kokkos gets two architectures. The entry goes completely, not to
# OFF, because Kokkos looks at the names of its cache entries and ignores
# their values.
if(SAGMAL_ENABLE_CUDA)
  set(_sagmal_cuda_arch "${SAGMAL_CUDA_ARCH}")
else()
  set(_sagmal_cuda_arch "")
endif()
if(NOT "${_SAGMAL_KOKKOS_APPLIED_CUDA_ARCH}" STREQUAL ""
   AND NOT "${_SAGMAL_KOKKOS_APPLIED_CUDA_ARCH}" STREQUAL "${_sagmal_cuda_arch}")
  unset(Kokkos_ARCH_${_SAGMAL_KOKKOS_APPLIED_CUDA_ARCH} CACHE)
endif()
set(_SAGMAL_KOKKOS_APPLIED_CUDA_ARCH "${_sagmal_cuda_arch}" CACHE INTERNAL
  "The GPU architecture that cmake/SagmalKokkos.cmake set for Kokkos")

# The installed Kokkos of the course image. A Kokkos root of the caller wins.
# find_package() uses the names in upper case from CMake 3.27 on (policy
# CMP0144).
if(SAGMAL_ENABLE_CUDA)
  set(_sagmal_kokkos_root_variable SAGMAL_KOKKOS_CUDA_ROOT)
else()
  set(_sagmal_kokkos_root_variable SAGMAL_KOKKOS_HOST_ROOT)
endif()
set(_sagmal_caller_kokkos_root "${Kokkos_ROOT}$ENV{Kokkos_ROOT}")
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.27)
  string(APPEND _sagmal_caller_kokkos_root "${KOKKOS_ROOT}$ENV{KOKKOS_ROOT}")
endif()
set(_sagmal_kokkos_root_from_environment FALSE)
if(_sagmal_caller_kokkos_root STREQUAL ""
   AND NOT "$ENV{${_sagmal_kokkos_root_variable}}" STREQUAL "")
  set(Kokkos_ROOT "$ENV{${_sagmal_kokkos_root_variable}}")
  set(_sagmal_kokkos_root_from_environment TRUE)
endif()

# find_package() keeps the folder of the Kokkos that it found (Kokkos_DIR) in
# the cache, and looks there first in each later configuration. If the roots
# change, for example when Cuda goes on in the same build folder, it must look
# again. The build remembers only a folder that find_package() found
# (_SAGMAL_KOKKOS_FOUND_DIR). A Kokkos_DIR that the caller set is another
# folder. Thus it stays.
set(_sagmal_kokkos_roots "${Kokkos_ROOT}|$ENV{Kokkos_ROOT}|${KOKKOS_ROOT}|$ENV{KOKKOS_ROOT}")
if(DEFINED _SAGMAL_KOKKOS_ROOTS
   AND NOT "${_SAGMAL_KOKKOS_ROOTS}" STREQUAL "${_sagmal_kokkos_roots}"
   AND "${Kokkos_DIR}" STREQUAL "${_SAGMAL_KOKKOS_FOUND_DIR}")
  unset(Kokkos_DIR CACHE)
endif()
set(_sagmal_caller_kokkos_dir "")
if(Kokkos_DIR AND NOT "${Kokkos_DIR}" STREQUAL "${_SAGMAL_KOKKOS_FOUND_DIR}")
  set(_sagmal_caller_kokkos_dir "${Kokkos_DIR}")
endif()

# FetchContent does not call find_package() in these two cases. Then a root
# of the course image is not searched.
if("${FETCHCONTENT_TRY_FIND_PACKAGE_MODE}" STREQUAL "NEVER" OR FETCHCONTENT_SOURCE_DIR_KOKKOS)
  set(_sagmal_kokkos_searched FALSE)
else()
  set(_sagmal_kokkos_searched TRUE)
endif()

# TLS_VERIFY: CMake before version 3.31 does not check the certificate of the
# server by default (rules/layer-0/resilience.md, part 2). GLOBAL: the targets
# of an installed Kokkos are visible in the whole build, as the targets of a
# downloaded Kokkos are. A student project that adds the framework as a
# subproject (ADR-006) needs this.
FetchContent_Declare(Kokkos
  URL "${SAGMAL_KOKKOS_URL}"
  URL_HASH "SHA256=${SAGMAL_KOKKOS_SHA256}"
  TLS_VERIFY TRUE
  FIND_PACKAGE_ARGS ${SAGMAL_KOKKOS_VERSION} EXACT CONFIG GLOBAL)
FetchContent_MakeAvailable(Kokkos)
set(_SAGMAL_KOKKOS_ROOTS "${_sagmal_kokkos_roots}" CACHE INTERNAL
  "The Kokkos roots of the last configuration (cmake/SagmalKokkos.cmake)")
if(NOT _sagmal_caller_kokkos_dir STREQUAL ""
   AND "${Kokkos_DIR}" STREQUAL "${_sagmal_caller_kokkos_dir}")
  # find_package() used the Kokkos_DIR of the caller.
  set(_SAGMAL_KOKKOS_FOUND_DIR "" CACHE INTERNAL
    "The Kokkos_DIR that find_package() found in the last configuration")
else()
  set(_SAGMAL_KOKKOS_FOUND_DIR "${Kokkos_DIR}" CACHE INTERNAL
    "The Kokkos_DIR that find_package() found in the last configuration")
endif()

get_target_property(_sagmal_kokkos_installed Kokkos::kokkos IMPORTED)
if(_sagmal_kokkos_installed)
  # An installed Kokkos: its configuration file sets Kokkos_DEVICES and
  # Kokkos_ARCH.
  set(_sagmal_kokkos_arch "${Kokkos_ARCH}")
  if(NOT _sagmal_kokkos_arch)
    set(_sagmal_kokkos_arch "none")
  endif()
  message(STATUS
    "[INFO] Kokkos ${SAGMAL_KOKKOS_VERSION}: installed version, "
    "backends ${Kokkos_DEVICES}, architectures ${_sagmal_kokkos_arch}")
  set(_sagmal_kokkos_dir_hint "")
  if(NOT _sagmal_caller_kokkos_dir STREQUAL "")
    set(_sagmal_kokkos_dir_hint
      " The cache variable Kokkos_DIR selects this Kokkos. Remove it (-UKokkos_DIR) to search the roots.")
  endif()
  foreach(_sagmal_backend IN LISTS SAGMAL_KOKKOS_BACKENDS)
    if(NOT _sagmal_backend IN_LIST Kokkos_DEVICES)
      message(FATAL_ERROR
        "[FAIL] The installed Kokkos has no backend ${_sagmal_backend}, "
        "but the build requests it. Its backends are: ${Kokkos_DEVICES}. "
        "Select a Kokkos with this backend (Kokkos_ROOT or "
        "${_sagmal_kokkos_root_variable}), switch the backend off "
        "(SAGMAL_ENABLE_${_sagmal_backend}=OFF), or let the build download "
        "Kokkos (FETCHCONTENT_TRY_FIND_PACKAGE_MODE=NEVER).${_sagmal_kokkos_dir_hint}")
    endif()
  endforeach()
  foreach(_sagmal_backend IN LISTS Kokkos_DEVICES)
    if(NOT _sagmal_backend IN_LIST SAGMAL_KOKKOS_BACKENDS)
      message(WARNING
        "[WARN] The installed Kokkos has the backend ${_sagmal_backend}, which "
        "the build did not request. The programs use this backend.")
    endif()
  endforeach()
else()
  if(_sagmal_kokkos_root_from_environment AND _sagmal_kokkos_searched)
    message(WARNING
      "[WARN] The environment variable ${_sagmal_kokkos_root_variable} is set, "
      "but it names no Kokkos ${SAGMAL_KOKKOS_VERSION}. The build downloads Kokkos.")
  endif()
  message(STATUS
    "[INFO] Kokkos ${SAGMAL_KOKKOS_VERSION}: downloaded and built with this project, "
    "backends ${SAGMAL_KOKKOS_BACKENDS}")
  sagmal_mark_system_includes(Kokkos::kokkos)
endif()
