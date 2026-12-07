# The build data of the framework (docs/architecture.md, 13.12; ADR-004,
# point 3; ADR-006, point 3).
#
# The file has two roles:
# - include(SagmalBuildInfo) in the root CMakeLists.txt makes the custom
#   target sagmal_build_info. It runs at each build and writes
#   ${SAGMAL_BUILD_INFO_SOURCE} only when its text changes. The library
#   sagmal_core compiles that file and depends on the target.
# - cmake -P SagmalBuildInfo.cmake (the command of the target) finds the
#   commit and writes the file.
#
# The commit (docs/architecture.md, 13.12):
# 1. if `git -C <framework source> rev-parse --show-toplevel` is the
#    framework source folder: `git rev-parse HEAD`, plus "-dirty" if
#    `git status --porcelain --untracked-files=no` prints a line;
# 2. else the text of cmake/source_commit.txt, if it is 40 hex digits
#    (`git archive` writes it there through export-subst);
# 3. else "unknown".
# The check of the top folder in (1) prevents the commit of a student
# repository that contains the framework as a plain folder.

if(CMAKE_SCRIPT_MODE_FILE)
  # Script mode. Inputs: SAGMAL_SOURCE_DIR, SAGMAL_OUTPUT, SAGMAL_VERSION,
  # SAGMAL_COMPILER, SAGMAL_BUILD_TYPE, SAGMAL_KOKKOS_VERSION, SAGMAL_GIT.
  foreach(_sagmal_input IN ITEMS SAGMAL_SOURCE_DIR SAGMAL_OUTPUT SAGMAL_VERSION)
    if(NOT DEFINED ${_sagmal_input} OR "${${_sagmal_input}}" STREQUAL "")
      message(FATAL_ERROR "[FAIL] SagmalBuildInfo.cmake: ${_sagmal_input} is not set")
    endif()
  endforeach()

  set(_sagmal_commit "")
  if(SAGMAL_GIT)
    execute_process(
      COMMAND "${SAGMAL_GIT}" -C "${SAGMAL_SOURCE_DIR}" rev-parse --show-toplevel
      RESULT_VARIABLE _sagmal_result
      OUTPUT_VARIABLE _sagmal_top
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET)
    if(_sagmal_result EQUAL 0 AND NOT _sagmal_top STREQUAL "")
      file(REAL_PATH "${_sagmal_top}" _sagmal_top_real)
      file(REAL_PATH "${SAGMAL_SOURCE_DIR}" _sagmal_source_real)
      if(_sagmal_top_real STREQUAL _sagmal_source_real)
        execute_process(
          COMMAND "${SAGMAL_GIT}" -C "${SAGMAL_SOURCE_DIR}" rev-parse HEAD
          RESULT_VARIABLE _sagmal_result
          OUTPUT_VARIABLE _sagmal_head
          OUTPUT_STRIP_TRAILING_WHITESPACE
          ERROR_QUIET)
        if(_sagmal_result EQUAL 0 AND _sagmal_head MATCHES "^[0-9a-f]+$")
          string(LENGTH "${_sagmal_head}" _sagmal_length)
          if(_sagmal_length EQUAL 40)
            set(_sagmal_commit "${_sagmal_head}")
            execute_process(
              COMMAND "${SAGMAL_GIT}" -C "${SAGMAL_SOURCE_DIR}" status --porcelain
                      --untracked-files=no
              RESULT_VARIABLE _sagmal_result
              OUTPUT_VARIABLE _sagmal_status
              ERROR_QUIET)
            if(NOT _sagmal_result EQUAL 0)
              message(WARNING "[WARN] git status failed; the commit has no -dirty mark")
            elseif(NOT _sagmal_status STREQUAL "")
              string(APPEND _sagmal_commit "-dirty")
            endif()
          endif()
        endif()
      endif()
    endif()
  endif()
  if(_sagmal_commit STREQUAL "")
    set(_sagmal_archive_file "${SAGMAL_SOURCE_DIR}/cmake/source_commit.txt")
    if(EXISTS "${_sagmal_archive_file}")
      file(READ "${_sagmal_archive_file}" _sagmal_archive_commit)
      string(STRIP "${_sagmal_archive_commit}" _sagmal_archive_commit)
      if(_sagmal_archive_commit MATCHES "^[0-9a-f]+$")
        string(LENGTH "${_sagmal_archive_commit}" _sagmal_length)
        if(_sagmal_length EQUAL 40)
          set(_sagmal_commit "${_sagmal_archive_commit}")
        endif()
      endif()
    endif()
  endif()
  if(_sagmal_commit STREQUAL "")
    set(_sagmal_commit "unknown")
  endif()

  # The values go into C++ string literals.
  foreach(_sagmal_value IN ITEMS SAGMAL_VERSION SAGMAL_COMPILER SAGMAL_BUILD_TYPE
                                 SAGMAL_KOKKOS_VERSION _sagmal_commit)
    string(REPLACE "\\" "\\\\" ${_sagmal_value} "${${_sagmal_value}}")
    string(REPLACE "\"" "\\\"" ${_sagmal_value} "${${_sagmal_value}}")
  endforeach()

  set(_sagmal_text "// Written by cmake/SagmalBuildInfo.cmake at each build. Do not edit.
// docs/architecture.md, 13.12.

#include \"sagmal/core/internal/build_info.hpp\"

namespace sagmal {

const BuildInfo& build_info() noexcept {
  static const BuildInfo info{\"${SAGMAL_VERSION}\", \"${_sagmal_commit}\",
                              \"${SAGMAL_COMPILER}\", \"${SAGMAL_BUILD_TYPE}\",
                              \"${SAGMAL_KOKKOS_VERSION}\"};
  return info;
}

}  // namespace sagmal
")
  set(_sagmal_old_text "")
  if(EXISTS "${SAGMAL_OUTPUT}")
    file(READ "${SAGMAL_OUTPUT}" _sagmal_old_text)
  endif()
  if(NOT _sagmal_old_text STREQUAL _sagmal_text)
    file(WRITE "${SAGMAL_OUTPUT}" "${_sagmal_text}")
  endif()
else()
  include_guard(GLOBAL)

  find_package(Git QUIET)
  if(NOT GIT_EXECUTABLE)
    set(GIT_EXECUTABLE "")
  endif()

  # The Kokkos version of the CMake configuration. find_package() sets
  # Kokkos_VERSION. A Kokkos that the build downloads has the pinned version
  # of cmake/SagmalDependencies.cmake.
  if(DEFINED Kokkos_VERSION AND NOT Kokkos_VERSION STREQUAL "")
    set(_sagmal_kokkos_version "${Kokkos_VERSION}")
  else()
    set(_sagmal_kokkos_version "${SAGMAL_KOKKOS_VERSION}")
  endif()

  set(SAGMAL_BUILD_INFO_SOURCE "${PROJECT_BINARY_DIR}/generated/build_info_data.cpp")
  add_custom_target(sagmal_build_info
    COMMAND "${CMAKE_COMMAND}"
            "-DSAGMAL_SOURCE_DIR=${PROJECT_SOURCE_DIR}"
            "-DSAGMAL_OUTPUT=${SAGMAL_BUILD_INFO_SOURCE}"
            "-DSAGMAL_VERSION=${PROJECT_VERSION}"
            "-DSAGMAL_COMPILER=${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
            "-DSAGMAL_BUILD_TYPE=${CMAKE_BUILD_TYPE}"
            "-DSAGMAL_KOKKOS_VERSION=${_sagmal_kokkos_version}"
            "-DSAGMAL_GIT=${GIT_EXECUTABLE}"
            -P "${CMAKE_CURRENT_LIST_FILE}"
    BYPRODUCTS "${SAGMAL_BUILD_INFO_SOURCE}"
    COMMENT "Build data of the framework"
    VERBATIM)
endif()
