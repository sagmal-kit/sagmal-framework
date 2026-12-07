# Test programs of the framework (rules/layer-1/test-discipline.md and
# docs/decisions.md, ADR-003).

# The guard is for each folder: the variables below and the script variable
# of the module GoogleTest are folder variables, and hidden/ (a sibling of
# tests/) includes this file too.
include_guard(DIRECTORY)

include(GoogleTest)
include(SagmalBuildOptions)

# The layer labels of rules/layer-1/test-discipline.md.
set(SAGMAL_TEST_LAYERS unit integration contract)

# The numbers of threads for the tests of Kokkos code: one thread and more
# than one thread (docs/architecture.md, section 8).
set(SAGMAL_TEST_THREAD_COUNTS 1 4)

# sagmal_add_test(<name> LABEL <layer> SOURCES <file>... [LIBRARIES <lib>...]
#                 [KOKKOS] [TEST_DATA] [PREFIX <prefix>])
#
# Makes one GoogleTest program and registers its tests with CTest.
# - LABEL is the layer of the tests: unit, integration or contract.
# - LIBRARIES are the libraries that the tests use.
# - KOKKOS: the tests use Kokkos. The program then gets the main function of
#   tests/kokkos_test_main.cpp, which starts Kokkos one time (ADR-003,
#   point 3). CTest runs each test once for each number of threads in
#   SAGMAL_TEST_THREAD_COUNTS, through the variable KOKKOS_NUM_THREADS. The
#   program also gets the LeakSanitizer suppression of the OBJECT library
#   sagmal_lsan (ADR-011; docs/architecture.md, 13.8).
# - PREFIX: CTest names each test <prefix><Suite>.<Test>. The hidden tests
#   pass "hidden_", so `ctest -E '^hidden_'` runs exactly the public tests
#   (ADR-006, point 1).
# - TEST_DATA: the tests read the files in tests/data. The program gets the
#   folder as the macro SAGMAL_TEST_DATA_DIR (tests/support/test_data.hpp).
#
# CTest finds the tests when it runs them (DISCOVERY_MODE PRE_TEST), not when
# the program is built. Thus a build for a GPU works on a machine without a
# GPU.
#
# NO_PRETTY_VALUES: CMake would put the printed parameter of a
# value-parameterized test into its CTest name. GoogleTest prints a struct
# without PrintTo as raw bytes, and these bytes contain heap addresses. The
# names would then change from build to build, and the CI check of the
# public tree compares the names of two builds. The CTest name keeps the name
# that the test gives to each parameter.
#
# Each test gets exactly one label. A long test also needs the label slow
# (rules/layer-1/test-discipline.md). gtest_discover_tests() of CMake 3.24
# loses a second label (checked on 2026-11-19; CMake 4.2 keeps it). Thus a
# program with slow tests needs another registration, for example add_test()
# for the whole program. The first slow test adds it.
function(sagmal_add_test name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "KOKKOS;TEST_DATA" "LABEL;PREFIX" "SOURCES;LIBRARIES")
  if(arg_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "[FAIL] sagmal_add_test(${name}): unknown arguments: ${arg_UNPARSED_ARGUMENTS}")
  endif()
  if(NOT arg_LABEL IN_LIST SAGMAL_TEST_LAYERS)
    message(FATAL_ERROR
      "[FAIL] sagmal_add_test(${name}): LABEL must be one of ${SAGMAL_TEST_LAYERS}, not '${arg_LABEL}'.")
  endif()
  if(NOT arg_SOURCES)
    message(FATAL_ERROR "[FAIL] sagmal_add_test(${name}): SOURCES is empty.")
  endif()

  if(arg_KOKKOS)
    list(APPEND arg_SOURCES $<TARGET_OBJECTS:sagmal_lsan>)
  endif()
  add_executable(${name} ${arg_SOURCES})
  target_link_libraries(${name} PRIVATE ${arg_LIBRARIES})
  sagmal_apply_build_options(${name})
  if(arg_TEST_DATA)
    target_compile_definitions(${name} PRIVATE
      SAGMAL_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
  endif()

  # TEST_PREFIX only with a value: CMake 3.31 and newer warn about an empty
  # one (policy CMP0174).
  set(prefix_args)
  if(arg_PREFIX)
    list(APPEND prefix_args TEST_PREFIX "${arg_PREFIX}")
  endif()
  if(arg_KOKKOS)
    target_link_libraries(${name} PRIVATE sagmal_kokkos_test_main)
    foreach(threads IN LISTS SAGMAL_TEST_THREAD_COUNTS)
      gtest_discover_tests(${name}
        ${prefix_args}
        TEST_SUFFIX ".threads${threads}"
        NO_PRETTY_VALUES
        DISCOVERY_MODE PRE_TEST
        PROPERTIES LABELS ${arg_LABEL} ENVIRONMENT "KOKKOS_NUM_THREADS=${threads}")
    endforeach()
  else()
    target_link_libraries(${name} PRIVATE GTest::gtest_main)
    gtest_discover_tests(${name}
      ${prefix_args}
      NO_PRETTY_VALUES
      DISCOVERY_MODE PRE_TEST
      PROPERTIES LABELS ${arg_LABEL})
  endif()
endfunction()
