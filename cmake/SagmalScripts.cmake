# Helpers for the CMake scripts of the framework in script mode: the install
# script of Kokkos and Kokkos Kernels (install_kokkos.cmake) and the download
# script of the sources (fetch_sources.cmake). One place for the download with
# new attempts (rules/layer-0/resilience.md, part 3) and for the stop on a
# wrong use (rules/layer-0/terminal-output.md, exit code 2).
#
# This file contains no command that needs a project.

include_guard(GLOBAL)

# sagmal_script_usage_error(<script> <use> <text>)
#
# Prints <text> as a failure and <use> as information. Then it stops the
# script with exit code 2. CMake before version 3.29 has no
# cmake_language(EXIT); there the exit code is 1.
function(sagmal_script_usage_error script use text)
  message(NOTICE "[FAIL] ${script}: ${text}")
  message(NOTICE "[INFO] Use: ${use}")
  if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.29)
    cmake_language(EXIT 2)
  endif()
  message(FATAL_ERROR "[FAIL] ${script}: wrong use")
endfunction()

# sagmal_download(<url> <file> <sha256>)
#
# Downloads <url> to <file> and checks its SHA-256 hash: at most 3 attempts
# with a growing delay, and no new attempt after HTTP 400, 401, 403 or 404.
# The certificate of the server is always checked.
function(sagmal_download url file expected_sha256)
  set(delay 5)
  foreach(attempt RANGE 1 3)
    file(DOWNLOAD "${url}" "${file}"
      STATUS status LOG log TLS_VERIFY ON INACTIVITY_TIMEOUT 60 TIMEOUT 900)
    list(GET status 0 code)
    list(GET status 1 text)
    if(code EQUAL 0)
      file(SHA256 "${file}" actual_sha256)
      if(NOT actual_sha256 STREQUAL expected_sha256)
        message(FATAL_ERROR
          "[FAIL] ${url}: the SHA-256 hash is ${actual_sha256}, expected ${expected_sha256}.")
      endif()
      return()
    endif()
    if(log MATCHES "HTTP/[0-9.]+ (400|401|403|404)")
      message(FATAL_ERROR "[FAIL] ${url}: HTTP ${CMAKE_MATCH_1}. No new attempt.")
    endif()
    if(attempt LESS 3)
      message(NOTICE
        "[WARN] ${url}: attempt ${attempt} of 3 failed (${text}). Next attempt in ${delay} s.")
      execute_process(COMMAND "${CMAKE_COMMAND}" -E sleep ${delay})
      math(EXPR delay "${delay} * 2")
    endif()
  endforeach()
  message(FATAL_ERROR "[FAIL] ${url}: 3 attempts failed. Last error: ${text}.")
endfunction()

# sagmal_download_sources(<url> <sha256> <dir> <folder>)
#
# Downloads the source archive <url> to <dir>/<folder>.tar.gz with
# sagmal_download() and unpacks it into <dir>. The archive must contain the
# folder <folder> with a CMakeLists.txt. The archive file stays in <dir>.
function(sagmal_download_sources url expected_sha256 dir folder)
  sagmal_download("${url}" "${dir}/${folder}.tar.gz" "${expected_sha256}")
  file(ARCHIVE_EXTRACT INPUT "${dir}/${folder}.tar.gz" DESTINATION "${dir}")
  if(NOT EXISTS "${dir}/${folder}/CMakeLists.txt")
    message(FATAL_ERROR "[FAIL] ${url}: the archive has no folder ${folder}.")
  endif()
endfunction()
