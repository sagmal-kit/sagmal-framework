# The module registry: the registry of variants, the run plan and the rows
# (docs/architecture.md, 13.3, 13.4 and 13.7). No Kokkos: its driver loop is
# a header template.
add_library(sagmal_registry STATIC registry.cpp plan.cpp row.cpp driver.cpp result_file.cpp)
add_library(sagmal::registry ALIAS sagmal_registry)
target_link_libraries(sagmal_registry PUBLIC sagmal::core)
sagmal_apply_build_options(sagmal_registry)
