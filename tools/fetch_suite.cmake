# Makes the folder of the graph suite (docs/decisions.md, ADR-012;
# docs/plan.md, step 8, DC8-4 and DC8-6): it downloads the ten graphs of the
# SuiteSparse Matrix Collection, checks their SHA-256 hashes, and converts
# each one with sagmal_convert (largest connected component, pattern only).
# The course team runs it one time and uploads the folder DEST into the
# shared folder of the course profile on bwJupyter. The students read the
# files there and download nothing. The script records the addresses and the
# hashes, so the same files can be made on another computer.
#
# Use (CMake script mode):
#
#   cmake -DDEST=<suite> -DWORK=<downloads> -DCONVERT=<sagmal_convert>
#         [-DGRAPHS="roadNet-CA;delaunay_n20"] -P tools/fetch_suite.cmake
#
# DEST     The folder of the suite. The script writes DEST/medium/<name>.csrbin,
#          DEST/large/<name>.csrbin and, at the end, DEST/SHA256SUMS over all
#          files in DEST/medium and DEST/large (also .ref files that are there).
# WORK     A folder for the archives and the unpacked .mtx files. It is not
#          part of the suite. An archive that is already there with the
#          correct hash is not downloaded again.
# CONVERT  The program sagmal_convert of a build of the framework.
# GRAPHS   Optional: only these graphs (names of the table below).
#
# A graph whose .csrbin file exists is not converted again. Thus a second
# call continues after a stop, and it writes SHA256SUMS again.
#
# Exit codes: 0 success, 1 failure, 2 wrong use (with CMake 3.29 or newer;
# older versions of CMake give 1).

cmake_minimum_required(VERSION 3.24...4.2)

include("${CMAKE_CURRENT_LIST_DIR}/../cmake/SagmalScripts.cmake")

set(_use "cmake -DDEST=<suite> -DWORK=<downloads> -DCONVERT=<sagmal_convert> [-DGRAPHS=...] \
-P fetch_suite.cmake")

function(_sagmal_usage_error text)
  sagmal_script_usage_error(fetch_suite.cmake "${_use}" "${text}")
endfunction()

# The graphs: group, collection group, name, SHA-256 of the archive. The
# hashes are those of our first download on 2026-12-02 (kron_g500-logn16:
# 2026-12-03); SuiteSparse publishes no hashes. The sizes are in ADR-012.
# The two Kronecker graphs follow the note of 2026-12-03 in ADR-012.
set(_suite
  "medium|SNAP|roadNet-CA|bef16f62a5d6b7cdbf34e869c99ae32a56b3070c0bfe3a8d554435b27dd634f6"
  "medium|DIMACS10|delaunay_n20|83fcb5eb09427fc8970930fd5acd4f2e449053d13f05daa2231564de44f582eb"
  "medium|DIMACS10|rgg_n_2_20_s0|8831e034623c108e21ff7a52dddf36d48246342707a57ab5625f804a7942d313"
  "medium|DIMACS10|coPapersDBLP|9375e69411cbee501d5d4f6eb8f6e0cb799a1b2bd5b43cea02f233abb1c0f97d"
  "medium|DIMACS10|kron_g500-logn16|06a2f4667d01b3fab79179985073da7eb6d062adde5653aa90e3608cb6d504c5"
  "large|DIMACS10|italy_osm|c16e799a0d9b7e498bf8f44abf02d18171291950f30c0e6794ea632ff711e070"
  "large|DIMACS10|delaunay_n22|8a145dafa5862dd8163d5c9b18cd1f160735f445028b3e6b0160a6eb28f55593"
  "large|DIMACS10|rgg_n_2_22_s0|9cb57f4f9dd521ff7f2b617257f1ba2fa50f4e42fb8232f889e0b7e45899b6f2"
  "large|SNAP|com-LiveJournal|0c4ba24bd3c77461e8a7961cecca02e38f90a8be022d0f4ddc6629c3732b676b"
  "large|DIMACS10|kron_g500-logn18|50e7d62c33277c408266ab16784c47d44baed688a4f3ce8a7df01c5179b9abed")
set(_address "https://sparse.tamu.edu/MM")

# The arguments. The messages name no absolute path
# (rules/layer-2/sagmal-framework.md).
foreach(variable IN ITEMS DEST WORK CONVERT)
  if(NOT ${variable})
    _sagmal_usage_error("${variable} is not set.")
  endif()
  cmake_path(ABSOLUTE_PATH ${variable} BASE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" NORMALIZE)
endforeach()
if(NOT EXISTS "${CONVERT}" OR IS_DIRECTORY "${CONVERT}")
  _sagmal_usage_error("CONVERT is not a program file.")
endif()
cmake_path(COMPARE "${DEST}" EQUAL "${WORK}" same_folder)
if(same_folder)
  _sagmal_usage_error("DEST and WORK must be different folders.")
endif()

set(_names "")
foreach(entry IN LISTS _suite)
  string(REPLACE "|" ";" fields "${entry}")
  list(GET fields 2 name)
  list(APPEND _names "${name}")
endforeach()
if(GRAPHS)
  foreach(name IN LISTS GRAPHS)
    if(NOT name IN_LIST _names)
      list(JOIN _names ", " known)
      _sagmal_usage_error("unknown graph '${name}'. Known graphs: ${known}.")
    endif()
  endforeach()
endif()

file(MAKE_DIRECTORY "${DEST}/medium" "${DEST}/large" "${WORK}")

foreach(entry IN LISTS _suite)
  string(REPLACE "|" ";" fields "${entry}")
  list(GET fields 0 group)
  list(GET fields 1 collection)
  list(GET fields 2 name)
  list(GET fields 3 sha256)
  if(GRAPHS AND NOT name IN_LIST GRAPHS)
    continue()
  endif()
  set(target "${DEST}/${group}/${name}.csrbin")
  if(EXISTS "${target}")
    message(NOTICE "[SKIP] ${group}/${name}.csrbin exists.")
    continue()
  endif()

  # The archive, with the hash check. The download is untrusted data until
  # the hash agrees.
  set(archive "${WORK}/${name}.tar.gz")
  set(have_archive FALSE)
  if(EXISTS "${archive}")
    file(SHA256 "${archive}" actual)
    if(actual STREQUAL sha256)
      set(have_archive TRUE)
    endif()
  endif()
  if(NOT have_archive)
    message(NOTICE "[INFO] ${name}: download from ${_address}/${collection}/${name}.tar.gz")
    sagmal_download("${_address}/${collection}/${name}.tar.gz" "${archive}" "${sha256}")
  endif()

  # Only the matrix file of the archive, into a new folder.
  set(unpack "${WORK}/${name}.unpack")
  file(REMOVE_RECURSE "${unpack}")
  file(MAKE_DIRECTORY "${unpack}")
  file(ARCHIVE_EXTRACT INPUT "${archive}" DESTINATION "${unpack}" PATTERNS "${name}/${name}.mtx")
  if(NOT EXISTS "${unpack}/${name}/${name}.mtx")
    message(FATAL_ERROR "[FAIL] ${name}: the archive has no file ${name}/${name}.mtx.")
  endif()

  execute_process(
    COMMAND "${CONVERT}" "${unpack}/${name}/${name}.mtx" "${target}"
    RESULT_VARIABLE code)
  if(NOT code EQUAL 0)
    message(FATAL_ERROR "[FAIL] ${name}: sagmal_convert gave exit code ${code}.")
  endif()
  file(REMOVE_RECURSE "${unpack}")
endforeach()

# SHA256SUMS over all files of the suite, in the format of sha256sum, with
# paths relative to DEST. A student checks a copy with
# "sha256sum --check SHA256SUMS" in DEST.
file(GLOB_RECURSE files LIST_DIRECTORIES FALSE RELATIVE "${DEST}"
  "${DEST}/medium/*" "${DEST}/large/*")
list(SORT files)
set(sums "")
foreach(file IN LISTS files)
  if(file MATCHES "\\.part$")
    message(FATAL_ERROR "[FAIL] ${file}: a file of a stopped write. Remove it and run again.")
  endif()
  file(SHA256 "${DEST}/${file}" hash)
  string(APPEND sums "${hash}  ${file}\n")
endforeach()
file(WRITE "${DEST}/SHA256SUMS.part" "${sums}")
file(RENAME "${DEST}/SHA256SUMS.part" "${DEST}/SHA256SUMS")
list(LENGTH files count)
message(NOTICE "[OK] The suite folder has ${count} files; SHA256SUMS is written.")
