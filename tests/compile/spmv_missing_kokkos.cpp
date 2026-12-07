// This file must not compile (docs/architecture.md, 13.3): the kernel states
// the Kokkos form but has no function kokkos. The test
// kernels_missing_form_compile_test expects the one message of
// sagmal::spmv::entry and no long template trace.

#include <span>
#include <string_view>

#include "sagmal/kernels/spmv.hpp"

struct MissingKokkos {
  static constexpr std::string_view variant = "missing-kokkos";
  static constexpr sagmal::Forms forms = sagmal::seq_and_kokkos;

  template <sagmal::Semiring S>
  static void seq(sagmal::CsrView<typename S::a_type> /*a*/,
                  std::span<const typename S::x_type> /*x*/,
                  std::span<typename S::value_type> /*y*/,
                  std::span<const sagmal::mask_t> /*mask*/) {
    const sagmal::KernelTimer timer;
  }
};

SAGMAL_REGISTER_SPMV(MissingKokkos);
