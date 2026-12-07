# The module problems: one folder for each problem (docs/architecture.md,
# section 3). The problem cc: docs/architecture.md, 13.24 to 13.26. The root
# CMakeLists.txt lists the problems of this source tree in SAGMAL_PROBLEMS.

set(check_sources)
set(part_sources)
if("cc" IN_LIST SAGMAL_PROBLEMS)
  list(APPEND check_sources cc/check/check.cpp)
  list(APPEND part_sources cc/part.cpp cc/driver.cpp)
endif()
# A public version that holds back each problem (ADR-014) has no source
# here. The two libraries then get one empty source, so the targets of the
# runner do not change.
if(NOT part_sources)
  set(check_sources no_problem.cpp)
  set(part_sources no_problem.cpp)
endif()

# The check library of the problems. It links only the core, so it uses no
# Kokkos (section 3, rule 2).
add_library(sagmal_problems_check STATIC ${check_sources})
add_library(sagmal::problems_check ALIAS sagmal_problems_check)
target_link_libraries(sagmal_problems_check PUBLIC sagmal::core)
sagmal_apply_build_options(sagmal_problems_check)

# The parts of the problems: their columns and their cases. The typed
# drivers are header templates.
add_library(sagmal_problems STATIC ${part_sources})
add_library(sagmal::problems ALIAS sagmal_problems)
target_link_libraries(sagmal_problems PUBLIC sagmal::problems_check sagmal::registry)
sagmal_apply_build_options(sagmal_problems)
