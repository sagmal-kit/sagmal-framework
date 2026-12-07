# The unit tests of the runner (docs/architecture.md, 13.6 to 13.11).

# The option parser.
sagmal_add_test(runner_options_parser_test
  LABEL unit
  SOURCES options_parser_test.cpp
  LIBRARIES sagmal::runner_options sagmal::core sagmal_test_support)

# The worker channel (13.6).
sagmal_add_test(runner_channel_test
  LABEL unit
  SOURCES channel_test.cpp
  LIBRARIES sagmal::runner sagmal::core sagmal_test_support)

# The supervisor with a fake launcher (13.8, 13.10). No process starts.
sagmal_add_test(runner_supervisor_test
  LABEL unit
  SOURCES supervisor_test.cpp
  LIBRARIES sagmal::runner sagmal::core sagmal_test_support)

# The worker and its sinks with fakes (13.6, 13.9). No test starts Kokkos.
sagmal_add_test(runner_worker_test
  LABEL unit
  SOURCES worker_test.cpp
  LIBRARIES sagmal::runner sagmal::core sagmal_test_support)

# The CPU share and the thread rule of the worker (plan, step 8, DC8-1).
sagmal_add_test(runner_host_test
  LABEL unit
  SOURCES host_test.cpp
  LIBRARIES sagmal::runner sagmal::core sagmal_test_support)

# The repeat line and the summary (13.10, 13.11).
sagmal_add_test(runner_repeat_test
  LABEL unit
  SOURCES repeat_test.cpp
  LIBRARIES sagmal::runner sagmal::core)
