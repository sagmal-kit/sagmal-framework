# Build options for the targets of the framework:
# - the supported compilers (ADR-007, point 2);
# - the warnings (ADR-007, point 4);
# - the sanitizers (ADR-009, point 8, and ADR-011);
# - line coverage and clang-tidy for CI.
#
# The options apply only to the targets that call sagmal_apply_build_options().
# Kokkos and GoogleTest do not get them.

include_guard(GLOBAL)

option(SAGMAL_WARNINGS_AS_ERRORS
  "Make each compiler warning in the framework code an error (CI sets this)" OFF)
set(SAGMAL_SANITIZERS "" CACHE STRING
  "Sanitizers for the framework code: a list of address and undefined (empty: none)")
option(SAGMAL_COVERAGE "Instrument the framework code for line coverage with gcov" OFF)
option(SAGMAL_CLANG_TIDY "Run clang-tidy on the framework code during the build" OFF)

# ADR-007, point 2: GCC 10.4 or Clang 14 as the minimum.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 10.4)
    message(FATAL_ERROR
      "[FAIL] GCC ${CMAKE_CXX_COMPILER_VERSION} is too old. "
      "The framework needs GCC 10.4 or newer (docs/decisions.md, ADR-007).")
  endif()
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 14)
    message(FATAL_ERROR
      "[FAIL] Clang ${CMAKE_CXX_COMPILER_VERSION} is too old. "
      "The framework needs Clang 14 or newer (docs/decisions.md, ADR-007).")
  endif()
else()
  message(WARNING
    "[WARN] The compiler ${CMAKE_CXX_COMPILER_ID} is not tested. "
    "The framework supports GCC and Clang (docs/decisions.md, ADR-007).")
endif()

set(_sagmal_known_sanitizers address undefined)
foreach(_sagmal_sanitizer IN LISTS SAGMAL_SANITIZERS)
  if(NOT _sagmal_sanitizer IN_LIST _sagmal_known_sanitizers)
    message(FATAL_ERROR
      "[FAIL] SAGMAL_SANITIZERS: unknown sanitizer '${_sagmal_sanitizer}'. "
      "Known sanitizers: ${_sagmal_known_sanitizers}.")
  endif()
endforeach()

# The flags go into one interface target. A target of the framework links it
# privately, so the flags do not reach the targets that use it.
add_library(sagmal_build_options INTERFACE)

set(_sagmal_warning_flags
  -Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor -Woverloaded-virtual
  -Wimplicit-fallthrough -Wformat=2)
if(SAGMAL_WARNINGS_AS_ERRORS)
  list(APPEND _sagmal_warning_flags -Werror)
endif()
target_compile_options(sagmal_build_options INTERFACE
  "$<$<CXX_COMPILER_ID:GNU,Clang>:${_sagmal_warning_flags}>")

if(SAGMAL_SANITIZERS)
  list(JOIN SAGMAL_SANITIZERS "," _sagmal_sanitizer_list)
  # -fno-sanitize-recover=all: each report of a sanitizer stops the program,
  # so a test with undefined behaviour fails.
  target_compile_options(sagmal_build_options INTERFACE
    "-fsanitize=${_sagmal_sanitizer_list}" -fno-omit-frame-pointer -fno-sanitize-recover=all)
  target_link_options(sagmal_build_options INTERFACE "-fsanitize=${_sagmal_sanitizer_list}")
endif()

if(SAGMAL_COVERAGE)
  target_compile_options(sagmal_build_options INTERFACE --coverage)
  target_link_options(sagmal_build_options INTERFACE --coverage)
endif()

if(SAGMAL_CLANG_TIDY)
  # The configuration in .clang-tidy is written for clang-tidy 18.
  find_program(SAGMAL_CLANG_TIDY_EXECUTABLE NAMES clang-tidy-18 clang-tidy REQUIRED)
endif()

# sagmal_apply_build_options(<target>)
#
# Gives a target of the framework the warnings, the sanitizers, the coverage
# flags and clang-tidy, as the options above select them. The function reads
# only cache variables, so it works from each directory of the build.
function(sagmal_apply_build_options target)
  target_link_libraries(${target} PRIVATE sagmal_build_options)
  if(SAGMAL_CLANG_TIDY)
    set(_command "${SAGMAL_CLANG_TIDY_EXECUTABLE}")
    if(SAGMAL_WARNINGS_AS_ERRORS)
      list(APPEND _command "--warnings-as-errors=*")
    endif()
    set_target_properties(${target} PROPERTIES CXX_CLANG_TIDY "${_command}")
  endif()
endfunction()

# sagmal_mark_system_includes(<target>)
#
# Makes the include directories of a dependency that the build downloaded
# (Kokkos, GoogleTest) system include directories. Then the warnings of the
# framework do not apply to the headers of the dependency. CMake 3.25 has the
# option SYSTEM of FetchContent_Declare for this; the minimum version 3.24
# (ADR-007) does not. An installed dependency is an imported target, and CMake
# already treats its include directories as system directories.
function(sagmal_mark_system_includes target)
  get_target_property(_aliased ${target} ALIASED_TARGET)
  if(_aliased)
    set(target ${_aliased})
  endif()
  get_target_property(_imported ${target} IMPORTED)
  get_property(_visited GLOBAL PROPERTY _SAGMAL_SYSTEM_INCLUDE_TARGETS)
  if(_imported OR target IN_LIST _visited)
    return()
  endif()
  set_property(GLOBAL APPEND PROPERTY _SAGMAL_SYSTEM_INCLUDE_TARGETS ${target})

  get_target_property(_dirs ${target} INTERFACE_INCLUDE_DIRECTORIES)
  if(_dirs)
    set_property(TARGET ${target} APPEND PROPERTY INTERFACE_SYSTEM_INCLUDE_DIRECTORIES ${_dirs})
  endif()
  get_target_property(_dependencies ${target} INTERFACE_LINK_LIBRARIES)
  if(_dependencies)
    foreach(_dependency IN LISTS _dependencies)
      if(TARGET ${_dependency})
        sagmal_mark_system_includes(${_dependency})
      endif()
    endforeach()
  endif()
endfunction()
