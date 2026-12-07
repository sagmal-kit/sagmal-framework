# The integration tests of the module kernels: the public small-case files
# of tests/data/cases/spmv and tests/data/cases/spgemm (docs/architecture.md,
# 13.20, 13.21 and 15.6).
sagmal_add_test(kernels_small_cases_files_test
  LABEL integration
  TEST_DATA
  SOURCES small_cases_files_test.cpp
  LIBRARIES sagmal::kernels sagmal::kernels_check sagmal::core sagmal_test_support)

sagmal_add_test(kernels_spgemm_small_cases_files_test
  LABEL integration
  TEST_DATA
  SOURCES spgemm_small_cases_files_test.cpp
  LIBRARIES sagmal::kernels sagmal::kernels_check sagmal::core sagmal_test_support)
