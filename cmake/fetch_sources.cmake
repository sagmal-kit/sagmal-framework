# Downloads and unpacks the source archives of the dependencies. CI uses this
# script before the configuration and gives the folders to CMake with
# FETCHCONTENT_SOURCE_DIR_<NAME>. FetchContent makes only one attempt after an
# HTTP error. This script makes up to three (rules/layer-0/resilience.md,
# part 3). It also checks the SHA-256 hash, which FetchContent does not check
# for a source folder of the caller.
#
# Use (CMake script mode):
#
#   cmake -DDEST=<dir> -DPACKAGES="googletest;kokkos" -P cmake/fetch_sources.cmake
#
# DEST      A folder for the sources. The script makes <DEST>/<package> for
#           each package. These folders must not exist.
# PACKAGES  The packages: googletest, kokkos.
#
# Then configure with -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=<DEST>/googletest
# or -DFETCHCONTENT_SOURCE_DIR_KOKKOS=<DEST>/kokkos.
#
# The versions, the addresses and the hashes come from
# SagmalDependencies.cmake, as for the download in the build.
#
# Exit codes: 0 success, 1 failure, 2 wrong use (with CMake 3.29 or newer;
# older versions of CMake give 1).

cmake_minimum_required(VERSION 3.24...4.2)

include("${CMAKE_CURRENT_LIST_DIR}/SagmalDependencies.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/SagmalScripts.cmake")

set(_use "cmake -DDEST=<dir> -DPACKAGES=\"googletest;kokkos\" -P fetch_sources.cmake")

function(_sagmal_usage_error text)
  sagmal_script_usage_error(fetch_sources.cmake "${_use}" "${text}")
endfunction()

# The archive of each package and the folder in it.
set(_googletest_url "${SAGMAL_GTEST_URL}")
set(_googletest_sha256 "${SAGMAL_GTEST_SHA256}")
set(_googletest_folder "googletest-${SAGMAL_GTEST_VERSION}")
set(_kokkos_url "${SAGMAL_KOKKOS_URL}")
set(_kokkos_sha256 "${SAGMAL_KOKKOS_SHA256}")
set(_kokkos_folder "kokkos-${SAGMAL_KOKKOS_VERSION}")

# The arguments. The messages name no absolute path
# (rules/layer-2/sagmal-framework.md).
if(NOT DEST)
  _sagmal_usage_error("DEST is not set.")
endif()
if(NOT PACKAGES)
  _sagmal_usage_error("PACKAGES is not set.")
endif()
cmake_path(ABSOLUTE_PATH DEST BASE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" NORMALIZE)
set(_packages ${PACKAGES})
list(REMOVE_DUPLICATES _packages)
if(NOT "${_packages}" STREQUAL "${PACKAGES}")
  _sagmal_usage_error("PACKAGES names a package twice.")
endif()
foreach(package IN LISTS PACKAGES)
  if(NOT DEFINED _${package}_url)
    _sagmal_usage_error("unknown package '${package}'. Known packages: googletest, kokkos.")
  endif()
  # The script removes <package>.work at the end. Thus it uses only a folder
  # that it made itself.
  if(EXISTS "${DEST}/${package}" OR EXISTS "${DEST}/${package}.work")
    _sagmal_usage_error("DEST has a folder ${package} or ${package}.work. Select a new DEST.")
  endif()
endforeach()

foreach(package IN LISTS PACKAGES)
  set(work "${DEST}/${package}.work")
  set(folder "${_${package}_folder}")
  file(MAKE_DIRECTORY "${work}")
  sagmal_download_sources("${_${package}_url}" "${_${package}_sha256}" "${work}" "${folder}")
  file(RENAME "${work}/${folder}" "${DEST}/${package}")
  file(REMOVE_RECURSE "${work}")
  message(NOTICE "[OK] ${package}: the sources of ${folder} are in DEST/${package}.")
endforeach()
