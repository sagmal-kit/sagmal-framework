# The tests of the framework (rules/layer-1/test-discipline.md). Each test
# program has the label of its layer.

include(SagmalTesting)

# The main function of each test program that uses Kokkos (ADR-003, point 3).
add_library(sagmal_kokkos_test_main STATIC kokkos_test_main.cpp)
target_link_libraries(sagmal_kokkos_test_main PUBLIC sagmal::kokkos GTest::gtest)
sagmal_apply_build_options(sagmal_kokkos_test_main)

sagmal_add_test(version_test
  LABEL unit
  SOURCES unit/version_test.cpp
  LIBRARIES sagmal::core)

# The shared code of the tests of the core: fakes, temporary folders, the
# fixed seeds and the test-side graph properties.
add_library(sagmal_test_support STATIC
  support/memory_opener.cpp support/temp_dir.cpp support/graph_properties.cpp
  support/process.cpp support/csv_rows.cpp support/fake_result_files.cpp)
target_include_directories(sagmal_test_support PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(sagmal_test_support PUBLIC sagmal::core GTest::gtest)
sagmal_apply_build_options(sagmal_test_support)

# The unit tests of the core. One program for each component.
foreach(component IN ITEMS
    types csr_matrix text names hash random normal_form graph log input
    matrix_market csrbin generators weights graph_reader reference_data csv timer
    verdict fingerprint vector_file build_info)
  sagmal_add_test(core_${component}_test
    LABEL unit
    SOURCES unit/core/${component}_test.cpp
    LIBRARIES sagmal::core sagmal_test_support)
endforeach()

# The integration tests of the core: real files in a temporary folder and in
# tests/data.
foreach(component IN ITEMS matrix_market csrbin graph reference csv case result)
  sagmal_add_test(core_${component}_files_test
    LABEL integration
    SOURCES integration/core/${component}_files_test.cpp
    LIBRARIES sagmal::core sagmal_test_support
    TEST_DATA)
endforeach()

# The commit sources of the build data and the top-folder check
# (docs/architecture.md, 13.12): cmake/SagmalBuildInfo.cmake in script mode.
add_test(NAME core_build_info_script_test
  COMMAND "${CMAKE_COMMAND}" "-DSCRIPT=${PROJECT_SOURCE_DIR}/cmake/SagmalBuildInfo.cmake"
          "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/build_info_script" "-DGIT=${GIT_EXECUTABLE}"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_info_test.cmake")
set_tests_properties(core_build_info_script_test PROPERTIES LABELS integration)

sagmal_add_test(kokkos_smoke_test
  LABEL integration
  SOURCES integration/kokkos_smoke_test.cpp
  KOKKOS)

# Kokkos Kernels and LAPACK in the build (docs/plan.md, sub-step 5.1).
sagmal_add_test(kokkos_kernels_transpose_test
  LABEL integration
  SOURCES integration/kokkos_kernels_transpose_test.cpp
  KOKKOS)

sagmal_add_test(lapack_eigen_test
  LABEL integration
  SOURCES integration/lapack_eigen_test.cpp
  KOKKOS)

# The tests of the modules above the core. Each folder has its own
# CMakeLists.txt.
add_subdirectory(unit/registry)
add_subdirectory(unit/device)
add_subdirectory(unit/kernels)
add_subdirectory(unit/problems)
add_subdirectory(unit/runner)
add_subdirectory(integration/kernels)
add_subdirectory(integration/runner)
add_subdirectory(contract)
# The tools of the graph suite exist only with SAGMAL_BUILD_TOOLS.
if(SAGMAL_BUILD_TOOLS)
  add_subdirectory(unit/tools)
  add_subdirectory(integration/tools)
endif()
