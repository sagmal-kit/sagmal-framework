# The public contract tests: each skeleton compiles, registers itself and
# gets a fail row (docs/architecture.md, section 4; ADR-008, point 6).

# The skeleton runner: the student files of skeletons/ with the runner main
# (10.9). Its build is the compile check of the skeletons. The public
# version can hold cc back (ADR-014); the runner then has only the skeletons
# of the kernels.
set(skeleton_sources "${PROJECT_SOURCE_DIR}/skeletons/kernels.cpp")
if("cc" IN_LIST SAGMAL_PROBLEMS)
  list(APPEND skeleton_sources
    "${PROJECT_SOURCE_DIR}/skeletons/fastsv.cpp"
    "${PROJECT_SOURCE_DIR}/skeletons/sv.cpp")
endif()
sagmal_add_runner(sagmal_skeleton_runner SOURCES ${skeleton_sources})

# One program of contract tests. ARGN can give the PREFIX of
# sagmal_add_test.
function(sagmal_add_contract_test name)
  sagmal_add_test(${name}
    LABEL contract
    TEST_DATA
    ${ARGN}
    SOURCES ${name}.cpp
    LIBRARIES sagmal::core sagmal_test_support)
  target_compile_definitions(${name} PRIVATE
    SAGMAL_SKELETON_RUNNER="$<TARGET_FILE:sagmal_skeleton_runner>")
  add_dependencies(${name} sagmal_skeleton_runner)
endfunction()

sagmal_add_contract_test(skeleton_contract_test)
# The tests of the skeletons of cc. Each test name starts with cc_, so the CI
# check of the public tree can leave them out while the public version holds
# cc back (ADR-014).
if("cc" IN_LIST SAGMAL_PROBLEMS)
  sagmal_add_contract_test(skeleton_contract_cc_test PREFIX cc_)
endif()
