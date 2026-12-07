# A test of the three commit sources of cmake/SagmalBuildInfo.cmake
# (docs/architecture.md, 13.12): the git checkout (with -dirty),
# cmake/source_commit.txt after git archive, and "unknown". It also tests
# the top-folder check: the framework as a plain folder inside another git
# repository takes its archive file, not the HEAD of the outer repository.
#
# Inputs: SCRIPT (cmake/SagmalBuildInfo.cmake), WORK (an empty folder of
# the build), GIT (the git program, may be empty).

cmake_minimum_required(VERSION 3.24)

foreach(input IN ITEMS SCRIPT WORK)
  if(NOT DEFINED ${input} OR "${${input}}" STREQUAL "")
    message(FATAL_ERROR "[FAIL] build_info_test.cmake: ${input} is not set")
  endif()
endforeach()

set(archive_commit "0123456789abcdef0123456789abcdef01234567")
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")

# The commit that the script writes for the source folder `source`.
function(commit_of source result)
  set(output "${WORK}/build_info.cpp")
  file(REMOVE "${output}")
  execute_process(
    COMMAND "${CMAKE_COMMAND}" -DSAGMAL_SOURCE_DIR=${source} -DSAGMAL_OUTPUT=${output}
            -DSAGMAL_VERSION=0.1.0 -DSAGMAL_COMPILER=test -DSAGMAL_BUILD_TYPE=Debug
            -DSAGMAL_KOKKOS_VERSION=5.2.2 -DSAGMAL_GIT=${GIT} -P "${SCRIPT}"
    RESULT_VARIABLE code
    OUTPUT_QUIET ERROR_VARIABLE errors)
  if(NOT code EQUAL 0)
    message(FATAL_ERROR "[FAIL] SagmalBuildInfo.cmake failed for ${source}: ${errors}")
  endif()
  file(READ "${output}" text)
  if(NOT text MATCHES "BuildInfo info\\{\"0\\.1\\.0\", \"([^\"]*)\"")
    message(FATAL_ERROR "[FAIL] no commit in the output for ${source}")
  endif()
  set(${result} "${CMAKE_MATCH_1}" PARENT_SCOPE)
endfunction()

function(expect source expected)
  commit_of("${source}" commit)
  if(NOT commit STREQUAL expected)
    message(FATAL_ERROR "[FAIL] ${source}: commit '${commit}', expected '${expected}'")
  endif()
  message(STATUS "[OK] ${source}: ${commit}")
endfunction()

function(run_git folder)
  execute_process(
    COMMAND "${GIT}" -C "${folder}" -c user.name=test -c user.email=test@example.invalid
            -c commit.gpgsign=false ${ARGN}
    RESULT_VARIABLE code OUTPUT_VARIABLE out ERROR_VARIABLE errors
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT code EQUAL 0)
    message(FATAL_ERROR "[FAIL] git ${ARGN} in ${folder}: ${errors}")
  endif()
  set(git_output "${out}" PARENT_SCOPE)
endfunction()

# 1. A plain folder with the file of git archive.
file(MAKE_DIRECTORY "${WORK}/archive/cmake")
file(WRITE "${WORK}/archive/cmake/source_commit.txt" "${archive_commit}\n")
expect("${WORK}/archive" "${archive_commit}")

# 2. The file before git archive fills it, and a folder without the file.
file(MAKE_DIRECTORY "${WORK}/unfilled/cmake")
file(WRITE "${WORK}/unfilled/cmake/source_commit.txt" "$Format:%H$\n")
expect("${WORK}/unfilled" "unknown")
file(MAKE_DIRECTORY "${WORK}/empty")
expect("${WORK}/empty" "unknown")

if(GIT STREQUAL "")
  message(STATUS "[SKIP] no git: the checkout and the top-folder check are not tested")
  return()
endif()

# 3. A git checkout: its HEAD, then HEAD-dirty after a change of a tracked file.
file(MAKE_DIRECTORY "${WORK}/checkout")
file(WRITE "${WORK}/checkout/file.txt" "one\n")
run_git("${WORK}/checkout" init -q)
run_git("${WORK}/checkout" add file.txt)
run_git("${WORK}/checkout" commit -q -m first)
run_git("${WORK}/checkout" rev-parse HEAD)
set(head "${git_output}")
expect("${WORK}/checkout" "${head}")
file(WRITE "${WORK}/checkout/file.txt" "two\n")
expect("${WORK}/checkout" "${head}-dirty")

# 4. The framework as a plain folder inside another repository (a student
# repository): the archive file, not the outer HEAD.
file(MAKE_DIRECTORY "${WORK}/outer/framework/cmake")
file(WRITE "${WORK}/outer/top.txt" "top\n")
run_git("${WORK}/outer" init -q)
run_git("${WORK}/outer" add top.txt)
run_git("${WORK}/outer" commit -q -m outer)
file(WRITE "${WORK}/outer/framework/cmake/source_commit.txt" "${archive_commit}\n")
expect("${WORK}/outer/framework" "${archive_commit}")
file(REMOVE "${WORK}/outer/framework/cmake/source_commit.txt")
expect("${WORK}/outer/framework" "unknown")
