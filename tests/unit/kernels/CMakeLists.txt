# The unit tests of the module kernels (docs/architecture.md, 13.14 to
# 13.23 and section 15). No public test calculates a K1 or K2 result: all
# expected data is fixed (ADR-008, point 1).

# The test semirings, the inputs from the seed, the sentinel rule and the
# value words. The semiring header needs the Kokkos headers; no test starts
# Kokkos.
sagmal_add_test(kernels_inputs_test
  LABEL unit
  SOURCES inputs_test.cpp
  LIBRARIES sagmal::kernels_check sagmal::core sagmal::kokkos)

# The check of one K1 run and its skip reasons. No Kokkos.
sagmal_add_test(kernels_spmv_check_test
  LABEL unit
  SOURCES spmv_check_test.cpp
  LIBRARIES sagmal::kernels_check sagmal::core)

# The parts of the check and of the small-case index that K1 and K2 share
# (15.1.3), tested with a part other than spmv. No Kokkos.
sagmal_add_test(kernels_check_shared_test
  LABEL unit
  SOURCES check_shared_test.cpp
  LIBRARIES sagmal::kernels_check sagmal::core sagmal_test_support)

# The small-case reader and the cases of one call, with files in memory.
sagmal_add_test(kernels_small_cases_test
  LABEL unit
  SOURCES small_cases_test.cpp
  LIBRARIES sagmal::kernels sagmal::kernels_check sagmal::registry sagmal::core
            sagmal_test_support)

# The typed driver with the public skeleton and test kernels without a
# product. The main of the program starts Kokkos (flag KOKKOS).
sagmal_add_test(kernels_driver_test
  LABEL unit
  SOURCES driver_test.cpp
  LIBRARIES sagmal::kernels sagmal::kernels_check sagmal::registry sagmal::device sagmal::core
            sagmal_test_support
  KOKKOS)
target_include_directories(kernels_driver_test PRIVATE "${PROJECT_SOURCE_DIR}/skeletons")

# A kernel that states the Kokkos form without its function must stop the
# build with one short message (docs/architecture.md, 13.3). The target is
# not part of the build; the test builds it and expects the failure.
add_library(spmv_missing_kokkos OBJECT EXCLUDE_FROM_ALL
  "${PROJECT_SOURCE_DIR}/tests/compile/spmv_missing_kokkos.cpp")
target_link_libraries(spmv_missing_kokkos PRIVATE sagmal::kernels sagmal::kokkos)
sagmal_apply_build_options(spmv_missing_kokkos)
add_test(NAME kernels_missing_form_compile_test
  COMMAND "${CMAKE_COMMAND}" "-DBUILD_DIR=${CMAKE_BINARY_DIR}" -DTARGET=spmv_missing_kokkos
          "-DEXPECTED=the forms include kokkos" -DMAX_ERRORS=10
          -P "${PROJECT_SOURCE_DIR}/tests/cmake/compile_fails_test.cmake")
# The compile-fails tests build in the same build tree. Two ninja calls at
# the same time break its deps log, so they do not run in parallel.
set_tests_properties(kernels_missing_form_compile_test PROPERTIES LABELS unit RESOURCE_LOCK sagmal_build_tree)

# --- K2 (section 15) ---------------------------------------------------------

# The inputs of K2 from the seed: R, the masks, the product counts. No Kokkos.
sagmal_add_test(kernels_spgemm_inputs_test
  LABEL unit
  SOURCES spgemm_inputs_test.cpp
  LIBRARIES sagmal::kernels_check sagmal::core sagmal_test_support)

# The check of one K2 run. No Kokkos.
sagmal_add_test(kernels_spgemm_check_test
  LABEL unit
  SOURCES spgemm_check_test.cpp
  LIBRARIES sagmal::kernels_check sagmal::core sagmal_test_support)

# The small-case reader of K2 and the cases of one call, with files in
# memory.
sagmal_add_test(kernels_spgemm_small_cases_test
  LABEL unit
  SOURCES spgemm_small_cases_test.cpp
  LIBRARIES sagmal::kernels sagmal::kernels_check sagmal::registry sagmal::core
            sagmal_test_support)

# The typed driver of K2 with the public skeleton and test kernels without a
# product. The main of the program starts Kokkos (flag KOKKOS).
sagmal_add_test(kernels_spgemm_driver_test
  LABEL unit
  SOURCES spgemm_driver_test.cpp
  LIBRARIES sagmal::kernels sagmal::kernels_check sagmal::registry sagmal::device sagmal::core
            sagmal_test_support
  KOKKOS)
target_include_directories(kernels_spgemm_driver_test PRIVATE "${PROJECT_SOURCE_DIR}/skeletons")

# A K2 kernel that states the Kokkos form without kokkos_masked must stop the
# build with one short message (15.2.4).
add_library(spgemm_missing_kokkos OBJECT EXCLUDE_FROM_ALL
  "${PROJECT_SOURCE_DIR}/tests/compile/spgemm_missing_kokkos.cpp")
target_link_libraries(spgemm_missing_kokkos PRIVATE sagmal::kernels sagmal::kokkos)
sagmal_apply_build_options(spgemm_missing_kokkos)
add_test(NAME kernels_spgemm_missing_form_compile_test
  COMMAND "${CMAKE_COMMAND}" "-DBUILD_DIR=${CMAKE_BINARY_DIR}" -DTARGET=spgemm_missing_kokkos
          "-DEXPECTED=the forms include kokkos" -DMAX_ERRORS=10
          -P "${PROJECT_SOURCE_DIR}/tests/cmake/compile_fails_test.cmake")
set_tests_properties(kernels_spgemm_missing_form_compile_test PROPERTIES LABELS unit RESOURCE_LOCK sagmal_build_tree)
