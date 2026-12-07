// The main function of each test program that uses Kokkos
// (docs/decisions.md, ADR-003, point 3). It starts Kokkos one time, runs the
// tests and stops Kokkos. The LeakSanitizer suppression of these programs is
// in the OBJECT library sagmal_lsan (src/device/lsan_suppressions.cpp), which
// sagmal_add_test adds to each program with the flag KOKKOS.

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>
#include <cstdlib>  // setenv (POSIX, from the C library of Linux)
#include <iostream>

int main(int argc, char* argv[]) {
  // Kokkos asks for OMP_PROC_BIND=false in unit tests (Kokkos_OpenMP.cpp).
  // A value that the caller set stays. No thread exists yet.
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  if (setenv("OMP_PROC_BIND", "false", /*overwrite=*/0) != 0) {
    std::cerr << "[WARN] cannot set OMP_PROC_BIND=false\n";
  }
  ::testing::InitGoogleTest(&argc, argv);
  const Kokkos::ScopeGuard kokkos(argc, argv);
  return RUN_ALL_TESTS();
}
