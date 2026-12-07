# Builds a target that must not compile, and checks the compiler output
# (docs/architecture.md, 13.3): it contains EXPECTED, and it has at most
# MAX_ERRORS lines with "error". Inputs: BUILD_DIR, TARGET, EXPECTED,
# MAX_ERRORS.

cmake_minimum_required(VERSION 3.24)

foreach(input IN ITEMS BUILD_DIR TARGET EXPECTED MAX_ERRORS)
  if(NOT DEFINED ${input} OR "${${input}}" STREQUAL "")
    message(FATAL_ERROR "[FAIL] compile_fails_test.cmake: ${input} is not set")
  endif()
endforeach()

execute_process(
  COMMAND "${CMAKE_COMMAND}" --build "${BUILD_DIR}" --target "${TARGET}"
  RESULT_VARIABLE code
  OUTPUT_VARIABLE out
  ERROR_VARIABLE err)
set(text "${out}${err}")
if(code EQUAL 0)
  message(FATAL_ERROR "[FAIL] the target ${TARGET} compiled, but it must not")
endif()
string(FIND "${text}" "${EXPECTED}" where)
if(where EQUAL -1)
  message(FATAL_ERROR "[FAIL] the output of ${TARGET} does not contain '${EXPECTED}':\n${text}")
endif()
string(REGEX MATCHALL "[^\n]*error[^\n]*" errors "${text}")
list(LENGTH errors count)
if(count GREATER MAX_ERRORS)
  message(FATAL_ERROR "[FAIL] ${count} error lines for ${TARGET}, at most ${MAX_ERRORS}:\n${text}")
endif()
message(STATUS "[OK] ${TARGET} stops with the expected message (${count} error lines)")
