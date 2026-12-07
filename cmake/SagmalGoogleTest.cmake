# How the build gets GoogleTest (docs/decisions.md, ADR-003): in the same way
# as Kokkos (ADR-001). The build uses an installed GoogleTest of the exact
# version, or it downloads the release archive and checks its SHA-256 hash.
#
# The result is the targets GTest::gtest and GTest::gtest_main.

include_guard(GLOBAL)

include(FetchContent)
include(SagmalDependencies)
include(SagmalBuildOptions)

# A downloaded GoogleTest is only for the tests. It is not installed.
set(INSTALL_GTEST OFF CACHE BOOL "Set by the SAGMAL framework (cmake/SagmalGoogleTest.cmake)" FORCE)

# TLS_VERIFY: CMake before version 3.31 does not check the certificate of the
# server by default (rules/layer-0/resilience.md, part 2). GLOBAL: the targets
# of an installed GoogleTest are visible in the whole build, as for Kokkos
# (SagmalKokkos.cmake).
FetchContent_Declare(googletest
  URL "${SAGMAL_GTEST_URL}"
  URL_HASH "SHA256=${SAGMAL_GTEST_SHA256}"
  TLS_VERIFY TRUE
  FIND_PACKAGE_ARGS ${SAGMAL_GTEST_VERSION} EXACT GLOBAL NAMES GTest)
FetchContent_MakeAvailable(googletest)

get_target_property(_sagmal_gtest_installed GTest::gtest IMPORTED)
if(_sagmal_gtest_installed)
  message(STATUS "[INFO] GoogleTest ${SAGMAL_GTEST_VERSION}: installed version")
else()
  message(STATUS "[INFO] GoogleTest ${SAGMAL_GTEST_VERSION}: downloaded and built with this project")
  sagmal_mark_system_includes(GTest::gtest)
  sagmal_mark_system_includes(GTest::gtest_main)
endif()
