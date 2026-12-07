# The integration tests of the runner: runner programs as processes
# (docs/architecture.md, 13.8 and 13.22).

# The test runner of the public end-to-end tests (test variants of the
# kernels and of cc, without a kernel; ADR-008, point 1). The file
# test_variants.cpp holds the variants of the kernels, and
# test_variants_cc.cpp those of cc. The public version can hold cc back
# (ADR-014); the runner then has only the variants of the kernels.
set(test_variant_sources test_variants.cpp)
if("cc" IN_LIST SAGMAL_PROBLEMS)
  list(APPEND test_variant_sources test_variants_cc.cpp)
endif()
sagmal_add_runner(sagmal_test_runner SOURCES ${test_variant_sources})
# The K2 variant "fixed" is a header of the test support (header only).
target_include_directories(sagmal_test_runner PRIVATE "${PROJECT_SOURCE_DIR}/tests")

# A runner with a fake part "spmv" (fake_part.cpp): it tests the
# supervisor, the worker, the channel and the process adapter as processes.
sagmal_add_runner(runner_fake_program SOURCES fake_part.cpp)
# A runner with two variants of the same name (13.3).
sagmal_add_runner(runner_duplicate_program SOURCES duplicate_variant.cpp)

sagmal_add_test(runner_process_test
  LABEL integration
  SOURCES process_test.cpp
  LIBRARIES sagmal::device sagmal::core sagmal_test_support)
target_compile_definitions(runner_process_test PRIVATE
  SAGMAL_FAKE_RUNNER="$<TARGET_FILE:runner_fake_program>"
  SAGMAL_DUPLICATE_RUNNER="$<TARGET_FILE:runner_duplicate_program>")
add_dependencies(runner_process_test runner_fake_program runner_duplicate_program)

# The end-to-end tests: sagmal_test_runner as a process, on graph inputs and
# on the small cases (docs/architecture.md, 13.8, 13.22 and 13.23).
sagmal_add_test(runner_end_to_end_test
  LABEL integration
  TEST_DATA
  SOURCES end_to_end_test.cpp
  LIBRARIES sagmal::device sagmal::core sagmal_test_support)
target_compile_definitions(runner_end_to_end_test PRIVATE
  SAGMAL_TEST_RUNNER="$<TARGET_FILE:sagmal_test_runner>")
add_dependencies(runner_end_to_end_test sagmal_test_runner)

# The end-to-end tests of cc. Each test name starts with cc_, so the CI check
# of the public tree can leave them out while the public version holds cc
# back (ADR-014).
if("cc" IN_LIST SAGMAL_PROBLEMS)
  sagmal_add_test(runner_end_to_end_cc_test
    LABEL integration
    TEST_DATA
    PREFIX cc_
    SOURCES end_to_end_cc_test.cpp
    LIBRARIES sagmal::device sagmal::core sagmal_test_support)
  target_compile_definitions(runner_end_to_end_cc_test PRIVATE
    SAGMAL_TEST_RUNNER="$<TARGET_FILE:sagmal_test_runner>")
  add_dependencies(runner_end_to_end_cc_test sagmal_test_runner)
endif()
