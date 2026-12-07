# The module runner (docs/architecture.md, section 3; 13.6 to 13.11). The
# headers of the runner stay in src/runner/.

# The option parser: the parser, the help text and the inverse of the
# parser.
add_library(sagmal_runner_options STATIC options_parser.cpp)
add_library(sagmal::runner_options ALIAS sagmal_runner_options)
target_include_directories(sagmal_runner_options PUBLIC
  "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src>")
target_link_libraries(sagmal_runner_options PUBLIC sagmal::core)
sagmal_apply_build_options(sagmal_runner_options)

# The supervisor, the worker, the process adapter, the channel, the sinks,
# the summary, the repeat line, the host facts and run_main. No main: a unit test that links
# this library keeps the main of GoogleTest.
add_library(sagmal_runner STATIC
  run_main.cpp supervisor.cpp worker.cpp process.cpp channel.cpp sinks.cpp summary.cpp
  repeat.cpp host.cpp)
add_library(sagmal::runner ALIAS sagmal_runner)
target_link_libraries(sagmal_runner PUBLIC
  sagmal::runner_options sagmal::kernels sagmal::problems sagmal::registry sagmal::device
  sagmal::core sagmal::kokkos)
sagmal_apply_build_options(sagmal_runner)

# main of each runner program (sagmal_add_runner, cmake/SagmalRunner.cmake).
# SAGMAL_CASES_DIR is the folder of the small kernel cases (13.20). No
# output prints it (section 7, personal data).
add_library(sagmal_runner_main OBJECT main.cpp)
target_link_libraries(sagmal_runner_main PRIVATE sagmal::runner)
target_compile_definitions(sagmal_runner_main PRIVATE
  SAGMAL_CASES_DIR="${PROJECT_SOURCE_DIR}/tests/data/cases")
sagmal_apply_build_options(sagmal_runner_main)
