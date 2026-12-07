# The unit tests of the tools of the graph suite (docs/plan.md, step 8).

sagmal_add_test(tools_largest_component_test
  LABEL unit
  SOURCES largest_component_test.cpp
  LIBRARIES sagmal::tools sagmal::core)
