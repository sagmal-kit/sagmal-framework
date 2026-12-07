# The function that builds a runner program (docs/architecture.md, 10.9 and
# 13.8). A student calls it in the CMakeLists.txt of the own repository:
#
#   sagmal_add_runner(runner SOURCES src/kernels.cpp src/fastsv.cpp)
#
# The files of the student are compiled directly into the program, because
# a linker drops the registration objects of a static library (section 6).

include_guard(GLOBAL)

include(SagmalBuildOptions)

# sagmal_add_runner(<name> SOURCES <file>...)
#
# - The program gets main from the OBJECT library sagmal_runner_main, so the
#   static library sagmal_runner has no main.
# - It gets the one LeakSanitizer suppression of the OBJECT library
#   sagmal_lsan (ADR-011). A link through a static library would drop it,
#   because no code refers to it.
# - sagmal::kokkos links Kokkos and Kokkos Kernels with LAPACK and BLAS
#   (ADR-001, points 4 and 6).
function(sagmal_add_runner name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "SOURCES")
  if(arg_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "[FAIL] sagmal_add_runner(${name}): unknown arguments: ${arg_UNPARSED_ARGUMENTS}")
  endif()
  if(NOT arg_SOURCES)
    message(FATAL_ERROR "[FAIL] sagmal_add_runner(${name}): SOURCES is empty.")
  endif()
  add_executable(${name} ${arg_SOURCES}
    $<TARGET_OBJECTS:sagmal_runner_main> $<TARGET_OBJECTS:sagmal_lsan>)
  target_link_libraries(${name} PRIVATE
    sagmal::runner sagmal::kernels sagmal::problems sagmal::registry sagmal::device
    sagmal::kokkos)
  sagmal_apply_build_options(${name})
endfunction()
