// Smoke test of the build skeleton (docs/plan.md, step 5): Kokkos starts, and
// each backend of the build calculates a parallel reduction. CTest runs the
// tests with one thread and with more threads (cmake/SagmalTesting.cmake).

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace {

constexpr std::int64_t count = 100'000;
constexpr std::int64_t sum_of_first_integers = count * (count - 1) / 2;

// The sum 0 + 1 + ... + (n - 1), calculated by a parallel reduction in the
// execution space Space. A free function, because a lambda for a GPU cannot
// be in a private member function such as the body of a test.
template <class Space>
std::int64_t parallel_sum_of_first_integers(std::int64_t n) {
  std::int64_t sum = 0;
  Kokkos::parallel_reduce(
      "sagmal::smoke_test::sum", Kokkos::RangePolicy<Space>(0, n),
      KOKKOS_LAMBDA(const std::int64_t i, std::int64_t& partial) { partial += i; }, sum);
  return sum;
}

TEST(KokkosSmoke, SerialCalculatesAReduction) {
  EXPECT_EQ(parallel_sum_of_first_integers<Kokkos::Serial>(count), sum_of_first_integers);
}

#ifdef KOKKOS_ENABLE_OPENMP
TEST(KokkosSmoke, OpenMPCalculatesAReduction) {
  EXPECT_EQ(parallel_sum_of_first_integers<Kokkos::OpenMP>(count), sum_of_first_integers);
}

// CTest sets KOKKOS_NUM_THREADS for each run (cmake/SagmalTesting.cmake).
// This test shows that the tests really run with that number of threads. A
// run without CTest must set the variable.
TEST(KokkosSmoke, OpenMPUsesTheRequestedNumberOfThreads) {
  // NOLINTNEXTLINE(concurrency-mt-unsafe): the test reads, no thread writes.
  const char* requested = std::getenv("KOKKOS_NUM_THREADS");
  ASSERT_NE(requested, nullptr) << "KOKKOS_NUM_THREADS is not set";
  EXPECT_EQ(Kokkos::OpenMP().concurrency(), std::stoi(requested));
}
#endif

#ifdef KOKKOS_ENABLE_CUDA
TEST(KokkosSmoke, CudaCalculatesAReduction) {
  EXPECT_EQ(parallel_sum_of_first_integers<Kokkos::Cuda>(count), sum_of_first_integers);
}
#endif

}  // namespace
