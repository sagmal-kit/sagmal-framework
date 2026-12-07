# The module kernels (docs/architecture.md, section 3; 13.14 to 13.23 and
# 15.1).

# The check library of K1 and K2: the parts that the kernels share (the
# check, the inputs, the small-case index), the test semiring descriptors,
# the inputs from the seed, the checks and the small-case readers. It links
# only the core, so it uses no Kokkos (section 3, rule 2).
add_library(sagmal_kernels_check STATIC
  check/kernel_check.cpp check/kernel_inputs.cpp check/case_index.cpp
  check/test_semirings.cpp check/spmv_inputs.cpp check/spmv_check.cpp check/small_cases.cpp
  check/spgemm_semirings.cpp check/spgemm_inputs.cpp check/spgemm_check.cpp
  check/spgemm_small_cases.cpp)
add_library(sagmal::kernels_check ALIAS sagmal_kernels_check)
target_link_libraries(sagmal_kernels_check PUBLIC sagmal::core)
sagmal_apply_build_options(sagmal_kernels_check)

# The parts spmv and spgemm: their columns and their cases, the inputs of one
# call, and the full-result file. The typed drivers are header templates
# (kernels/internal/spmv_driver.hpp, spgemm_driver.hpp); the program that
# includes them links sagmal::device and sagmal::kokkos.
add_library(sagmal_kernels STATIC
  kernel_prepare.cpp spmv_part.cpp spmv_prepare.cpp spgemm_part.cpp spgemm_prepare.cpp)
add_library(sagmal::kernels ALIAS sagmal_kernels)
target_link_libraries(sagmal_kernels PUBLIC sagmal::kernels_check sagmal::registry)
sagmal_apply_build_options(sagmal_kernels)
