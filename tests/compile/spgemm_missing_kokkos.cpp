// This file must not compile (docs/architecture.md, 15.2.4): the kernel
// states the Kokkos form but has no function kokkos_masked. The test
// kernels_spgemm_missing_form_compile_test expects the one message of
// sagmal::spgemm::entry and no long template trace.

#include <span>
#include <string_view>

#include "sagmal/kernels/spgemm.hpp"

struct MissingKokkos {
  static constexpr std::string_view variant = "missing-kokkos";
  static constexpr sagmal::Forms forms = sagmal::seq_and_kokkos;

  template <sagmal::Semiring S>
  static sagmal::CsrResult<typename S::value_type> seq(sagmal::CsrView<typename S::a_type> /*A*/,
                                                       sagmal::CsrView<typename S::x_type> /*B*/) {
    const sagmal::KernelTimer timer;
    return {};
  }

  template <sagmal::Semiring S>
  static void seq_masked(sagmal::CsrView<typename S::a_type> /*A*/,
                         sagmal::CsrView<typename S::x_type> /*B*/,
                         sagmal::CsrView<sagmal::pattern_t> /*M*/,
                         std::span<typename S::value_type> /*c_values*/) {
    const sagmal::KernelTimer timer;
  }
};

SAGMAL_REGISTER_SPGEMM(MissingKokkos);
