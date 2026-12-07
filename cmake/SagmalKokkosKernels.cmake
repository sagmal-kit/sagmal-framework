# How the build gets Kokkos Kernels (docs/decisions.md, ADR-001, points 4
# and 6), in the pattern of Kokkos (SagmalKokkos.cmake): FetchContent_Declare
# with FIND_PACKAGE_ARGS. The build uses an installed Kokkos Kernels of the
# exact version if find_package() finds it. Else the build downloads the
# release archive, checks its SHA-256 hash and builds Kokkos Kernels as a part
# of this project, with the Kokkos of this build.
#
# An installed Kokkos Kernels works only with the Kokkos that built it. Thus
# find_package() looks for it only in two cases:
# - the Kokkos of this build is installed. Then find_package() looks only in
#   the install folder of that Kokkos. The install script
#   (install_kokkos.cmake), the course image and CI put the two libraries
#   into one folder;
# - the caller names a Kokkos Kernels: the CMake variable or the environment
#   variable KokkosKernels_ROOT (also KOKKOSKERNELS_ROOT with CMake 3.27 or
#   newer), or the CMake variable KokkosKernels_DIR. Then find_package()
#   searches as usual.
# With a downloaded Kokkos, the build always downloads Kokkos Kernels.
#
# Kokkos Kernels needs LAPACK and BLAS (ADR-001, point 6), also for a
# download. On Ubuntu, the package liblapack-dev has them. Without them, the
# configuration stops with a [FAIL] line that names this package.
#
# The result is the target Kokkos::kokkoskernels. It links Kokkos, LAPACK and
# BLAS.

include_guard(GLOBAL)

include(FetchContent)
include(SagmalDependencies)
include(SagmalBuildOptions)
include(SagmalKokkos)

# The options of a downloaded Kokkos Kernels. An installed Kokkos Kernels
# ignores them.
sagmal_kokkos_kernels_options(_sagmal_kokkos_kernels_options)
foreach(_sagmal_option IN LISTS _sagmal_kokkos_kernels_options)
  if(NOT _sagmal_option MATCHES "^([^:=]+):([A-Z]+)=(.*)$")
    message(FATAL_ERROR "[FAIL] sagmal_kokkos_kernels_options gave the wrong entry '${_sagmal_option}'.")
  endif()
  set(${CMAKE_MATCH_1} "${CMAKE_MATCH_3}" CACHE ${CMAKE_MATCH_2}
    "Set by the SAGMAL framework (cmake/SagmalKokkosKernels.cmake)" FORCE)
endforeach()

# Kokkos Kernels needs LAPACK and BLAS (ADR-001, point 6). Without them, its
# configuration stops with "Could NOT find BLAS". That message does not tell
# a student what to do. Thus the build looks for LAPACK and BLAS first.
# Without a Fortran compiler, the find modules of CMake accept a library only
# if it has the function names of F77_BLAS_MANGLE (SagmalDependencies.cmake),
# for example sgemm_ and cheev_. Thus this search also stops on a LAPACK with
# other names.
#
# The search runs in a function, so its variables (for example BLAS_LIBRARIES)
# do not reach Kokkos Kernels. Kokkos Kernels reads a set BLAS_LIBRARIES as a
# list of library names from the user. With CMake 4.2, it then finds no BLAS
# (checked on 2026-11-26).
function(_sagmal_require_lapack)
  find_package(LAPACK QUIET)
  if(LAPACK_FOUND)
    return()
  endif()
  # The find modules keep their results in the cache, also a failed test of
  # the function names. We remove these entries. Then the next configuration
  # of the same build folder searches again, for example after the student
  # installs LAPACK.
  get_cmake_property(cache_entries CACHE_VARIABLES)
  foreach(entry IN LISTS cache_entries)
    if(entry MATCHES "^(BLAS|LAPACK)_(.+_)?(LIBRARY|WORKS)$")
      unset(${entry} CACHE)
    endif()
  endforeach()
  message(FATAL_ERROR
    "[FAIL] The build found no LAPACK and BLAS with the function names of "
    "gfortran (lower case and one underscore at the end, for example dstev_). "
    "Kokkos Kernels needs them (docs/decisions.md, ADR-001, point 6). Use the "
    "course image, or install the LAPACK package of your system. On Ubuntu: "
    "sudo apt install liblapack-dev")
endfunction()
_sagmal_require_lapack()

get_target_property(_sagmal_kokkos_is_installed Kokkos::kokkos IMPORTED)

# find_package() keeps the folder of the Kokkos Kernels that it found
# (KokkosKernels_DIR) in the cache. If the Kokkos of the build changes, the
# build must look again. A KokkosKernels_DIR that the caller set stays.
if(DEFINED _SAGMAL_KOKKOS_KERNELS_FOR_KOKKOS_DIR
   AND NOT "${_SAGMAL_KOKKOS_KERNELS_FOR_KOKKOS_DIR}" STREQUAL "${Kokkos_DIR}"
   AND "${KokkosKernels_DIR}" STREQUAL "${_SAGMAL_KOKKOS_KERNELS_FOUND_DIR}")
  unset(KokkosKernels_DIR CACHE)
endif()
set(_sagmal_caller_kokkos_kernels "${KokkosKernels_ROOT}$ENV{KokkosKernels_ROOT}")
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.27)
  string(APPEND _sagmal_caller_kokkos_kernels "${KOKKOSKERNELS_ROOT}$ENV{KOKKOSKERNELS_ROOT}")
endif()
if(KokkosKernels_DIR AND NOT "${KokkosKernels_DIR}" STREQUAL "${_SAGMAL_KOKKOS_KERNELS_FOUND_DIR}")
  string(APPEND _sagmal_caller_kokkos_kernels "${KokkosKernels_DIR}")
endif()

set(_sagmal_kokkos_kernels_find_args "")
if(NOT _sagmal_caller_kokkos_kernels STREQUAL "")
  set(_sagmal_kokkos_kernels_find_args
    FIND_PACKAGE_ARGS ${SAGMAL_KOKKOS_KERNELS_VERSION} EXACT CONFIG GLOBAL)
elseif(_sagmal_kokkos_is_installed)
  # Kokkos_DIR is <prefix>/lib/cmake/Kokkos (or lib64 in place of lib).
  cmake_path(GET Kokkos_DIR PARENT_PATH _sagmal_kokkos_prefix)
  cmake_path(GET _sagmal_kokkos_prefix PARENT_PATH _sagmal_kokkos_prefix)
  cmake_path(GET _sagmal_kokkos_prefix PARENT_PATH _sagmal_kokkos_prefix)
  set(_sagmal_kokkos_kernels_find_args
    FIND_PACKAGE_ARGS ${SAGMAL_KOKKOS_KERNELS_VERSION} EXACT CONFIG GLOBAL
    PATHS "${_sagmal_kokkos_prefix}" NO_DEFAULT_PATH)
endif()

# TLS_VERIFY and GLOBAL: as for Kokkos (SagmalKokkos.cmake).
FetchContent_Declare(KokkosKernels
  URL "${SAGMAL_KOKKOS_KERNELS_URL}"
  URL_HASH "SHA256=${SAGMAL_KOKKOS_KERNELS_SHA256}"
  TLS_VERIFY TRUE
  ${_sagmal_kokkos_kernels_find_args})
FetchContent_MakeAvailable(KokkosKernels)

set(_SAGMAL_KOKKOS_KERNELS_FOR_KOKKOS_DIR "${Kokkos_DIR}" CACHE INTERNAL
  "The Kokkos_DIR of the last configuration (cmake/SagmalKokkosKernels.cmake)")
if(KokkosKernels_DIR AND _sagmal_caller_kokkos_kernels STREQUAL "")
  set(_SAGMAL_KOKKOS_KERNELS_FOUND_DIR "${KokkosKernels_DIR}" CACHE INTERNAL
    "The KokkosKernels_DIR that find_package() found in the last configuration")
endif()

if(NOT TARGET Kokkos::kokkoskernels)
  message(FATAL_ERROR "[FAIL] Kokkos Kernels gave no target Kokkos::kokkoskernels.")
endif()
get_target_property(_sagmal_kokkos_kernels_is_installed Kokkos::kokkoskernels IMPORTED)
if(_sagmal_kokkos_kernels_is_installed)
  # The configuration file of an installed Kokkos Kernels sets
  # KokkosKernels_TPLS.
  message(STATUS
    "[INFO] Kokkos Kernels ${SAGMAL_KOKKOS_KERNELS_VERSION}: installed version, "
    "TPLs ${KokkosKernels_TPLS}")
  foreach(_sagmal_tpl IN ITEMS BLAS LAPACK)
    if(NOT _sagmal_tpl IN_LIST KokkosKernels_TPLS)
      message(FATAL_ERROR
        "[FAIL] The installed Kokkos Kernels has no TPL ${_sagmal_tpl} "
        "(docs/decisions.md, ADR-001, point 6). Its TPLs are: ${KokkosKernels_TPLS}. "
        "Install it again with cmake/install_kokkos.cmake, or let the build "
        "download it: remove KokkosKernels_ROOT and KokkosKernels_DIR.")
    endif()
  endforeach()
else()
  if(_sagmal_kokkos_is_installed AND _sagmal_caller_kokkos_kernels STREQUAL "")
    message(STATUS
      "[INFO] The folder of the installed Kokkos has no Kokkos Kernels "
      "${SAGMAL_KOKKOS_KERNELS_VERSION}. The build downloads Kokkos Kernels.")
  endif()
  message(STATUS
    "[INFO] Kokkos Kernels ${SAGMAL_KOKKOS_KERNELS_VERSION}: downloaded and built with "
    "this project, TPLs BLAS and LAPACK")
  sagmal_mark_system_includes(Kokkos::kokkoskernels)
endif()
