// The variants of the program sagmal_test_runner (docs/architecture.md,
// 13.8 and 13.22; ADR-008, point 1): test variants of the kernels K1 and K2
// that calculate no product. The end-to-end tests of the runner use them
// (tests/integration/runner/end_to_end_test.cpp). The test variants of cc
// are in test_variants_cc.cpp.
//
// K1: each variant does one thing and returns without a result, so the
// sentinel of 13.17 stays in y. K2: the variant "fixed" returns the stored
// results of the small input one-entry (tests/support/spgemm_fixed.hpp).

#include <Kokkos_Core.hpp>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>

#include "sagmal/kernels/spgemm.hpp"
#include "sagmal/kernels/spmv.hpp"
#include "support/spgemm_fixed.hpp"

namespace {

// What a K1 test variant does inside its kernel functions.
enum class Act : std::uint8_t { nothing, throw_error, throw_int, segv, abort, hang, exit, print };

template <Act A>
void act() {
  if constexpr (A == Act::throw_error) {
    throw std::runtime_error("a test variant throws on purpose");
  } else if constexpr (A == Act::throw_int) {
    throw 42;  // NOLINT(hicpp-exception-baseclass): a throw of a non-standard type
  } else if constexpr (A == Act::segv) {
    static_cast<void>(std::raise(SIGSEGV));
  } else if constexpr (A == Act::abort) {
    std::abort();
  } else if constexpr (A == Act::hang) {
    for (;;) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
  } else if constexpr (A == Act::exit) {
    std::exit(0);  // NOLINT(concurrency-mt-unsafe): a test of the crash rows
  } else if constexpr (A == Act::print) {
    std::cout << "a print of a test variant\n" << std::flush;
  }
}

// A K1 variant that calls act<A>() in each form, after its timer line if
// Timer is true. It writes no entry of y.
template <Act A, bool Timer = true>
struct ActingSpmv {
  static constexpr sagmal::Forms forms = sagmal::seq_and_kokkos;

  template <sagmal::Semiring S>
  static void seq(sagmal::CsrView<typename S::a_type> /*A*/,
                  std::span<const typename S::x_type> /*x*/,
                  std::span<typename S::value_type> /*y*/,
                  std::span<const sagmal::mask_t> /*mask*/) {
    if constexpr (Timer) {
      const sagmal::KernelTimer timer;
      act<A>();
    } else {
      act<A>();
    }
  }

  template <sagmal::Semiring S, class Space>
  static void kokkos(const Space& exec, sagmal::DeviceCsr<typename S::a_type, Space> /*A*/,
                     Kokkos::View<const typename S::x_type*, Space> /*x*/,
                     Kokkos::View<typename S::value_type*, Space> /*y*/,
                     Kokkos::View<const sagmal::mask_t*, Space> /*mask*/) {
    if constexpr (Timer) {
      const sagmal::DeviceKernelTimer<Space> timer(exec);
      act<A>();
    } else {
      act<A>();
    }
  }
};

struct Throws : ActingSpmv<Act::throw_error> {
  static constexpr std::string_view variant = "throws";
};
struct ThrowsInt : ActingSpmv<Act::throw_int> {
  static constexpr std::string_view variant = "throws-int";
};
struct Segv : ActingSpmv<Act::segv> {
  static constexpr std::string_view variant = "segv";
};
struct Aborts : ActingSpmv<Act::abort> {
  static constexpr std::string_view variant = "aborts";
};
struct Hangs : ActingSpmv<Act::hang> {
  static constexpr std::string_view variant = "hangs";
};
struct Exits : ActingSpmv<Act::exit> {
  static constexpr std::string_view variant = "exits";
};
struct Prints : ActingSpmv<Act::print> {
  static constexpr std::string_view variant = "prints";
};
struct NoTimer : ActingSpmv<Act::nothing, false> {
  static constexpr std::string_view variant = "no-timer";
};
struct SeqOnly : ActingSpmv<Act::nothing> {
  static constexpr std::string_view variant = "seq-only";
  static constexpr sagmal::Forms forms = sagmal::seq_only;
};

using FixedSpgemm = sagmal::testing::FixedSpgemm;

}  // namespace

SAGMAL_REGISTER_SPMV(Throws);
SAGMAL_REGISTER_SPMV(ThrowsInt);
SAGMAL_REGISTER_SPMV(Segv);
SAGMAL_REGISTER_SPMV(Aborts);
SAGMAL_REGISTER_SPMV(Hangs);
SAGMAL_REGISTER_SPMV(Exits);
SAGMAL_REGISTER_SPMV(Prints);
SAGMAL_REGISTER_SPMV(NoTimer);
SAGMAL_REGISTER_SPMV(SeqOnly);
SAGMAL_REGISTER_SPGEMM(FixedSpgemm);
