# The unit tests of the module problems (docs/architecture.md, 13.24 to
# 13.26).

# The public version can hold a problem back (ADR-014). Its tests then do
# not exist, and the name of each test of cc starts with cc_, so the CI check
# of the public tree can leave them out.
if("cc" IN_LIST SAGMAL_PROBLEMS)
  # The check of cc: each rule with a negative test, and the positive cases of
  # 13.26. No Kokkos: the check library links only the core.
  sagmal_add_test(problems_cc_check_test
    LABEL unit
    PREFIX cc_
    SOURCES cc_check_test.cpp
    LIBRARIES sagmal::problems_check sagmal::core sagmal_test_support)

  # The typed driver of cc with fakes: rows, columns, the two forms and the
  # full-result file (13.4, 13.7, 13.23, 13.24). The main of the program
  # starts Kokkos.
  sagmal_add_test(problems_cc_driver_test
    LABEL unit
    PREFIX cc_
    SOURCES cc_driver_test.cpp
    LIBRARIES sagmal::problems sagmal::device sagmal::registry sagmal::core sagmal_test_support
    KOKKOS)

  # An algorithm that states the Kokkos form without its function must stop
  # the build with one short message (docs/architecture.md, 13.3).
  add_library(cc_missing_kokkos OBJECT EXCLUDE_FROM_ALL
    "${PROJECT_SOURCE_DIR}/tests/compile/cc_missing_kokkos.cpp")
  target_link_libraries(cc_missing_kokkos PRIVATE sagmal::problems sagmal::kokkos)
  sagmal_apply_build_options(cc_missing_kokkos)
  add_test(NAME cc_missing_form_compile_test
    COMMAND "${CMAKE_COMMAND}" "-DBUILD_DIR=${CMAKE_BINARY_DIR}" -DTARGET=cc_missing_kokkos
            "-DEXPECTED=the forms include kokkos" -DMAX_ERRORS=10
            -P "${PROJECT_SOURCE_DIR}/tests/cmake/compile_fails_test.cmake")
  # The compile-fails tests build in the same build tree. Two ninja calls at
  # the same time break its deps log, so they do not run in parallel.
  set_tests_properties(cc_missing_form_compile_test PROPERTIES LABELS unit RESOURCE_LOCK sagmal_build_tree)
endif()
