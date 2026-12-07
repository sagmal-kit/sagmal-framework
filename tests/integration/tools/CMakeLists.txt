# The integration tests of the tools of the graph suite: the converter as a
# process (docs/plan.md, step 8, DC8-5).

sagmal_add_test(tools_convert_test
  LABEL integration
  TEST_DATA
  SOURCES convert_test.cpp
  LIBRARIES sagmal::core sagmal_test_support)
target_compile_definitions(tools_convert_test PRIVATE SAGMAL_CONVERT="$<TARGET_FILE:sagmal_convert>")
add_dependencies(tools_convert_test sagmal_convert)
