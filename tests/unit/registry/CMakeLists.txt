# The unit tests of the module registry (docs/architecture.md, 13.3, 13.4
# and 13.7). It links the module device only for the declaration of
# KokkosSession in WorkerContext; no test starts Kokkos.
sagmal_add_test(registry_test
  LABEL unit
  SOURCES registry_test.cpp
  LIBRARIES sagmal::registry sagmal::device sagmal::core sagmal_test_support)

# The full-result file of 13.23, shared by the drivers of all parts.
sagmal_add_test(registry_result_file_test
  LABEL unit
  SOURCES result_file_test.cpp
  LIBRARIES sagmal::registry sagmal::core sagmal_test_support)
