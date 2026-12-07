# The public tools of the graph suite (docs/architecture.md, section 4;
# docs/plan.md, step 8, DC8-4 and DC8-5). They use the core only, not Kokkos.

# The largest connected component, in a library so that the unit tests can
# use it.
add_library(sagmal_tools STATIC largest_component.cpp)
add_library(sagmal::tools ALIAS sagmal_tools)
target_include_directories(sagmal_tools PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>")
target_link_libraries(sagmal_tools PUBLIC sagmal::core)
sagmal_apply_build_options(sagmal_tools)

# The converter: a Matrix Market file to a .csrbin file of the suite.
add_executable(sagmal_convert convert.cpp)
target_link_libraries(sagmal_convert PRIVATE sagmal::tools sagmal::core)
sagmal_apply_build_options(sagmal_convert)
