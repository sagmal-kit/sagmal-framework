// The interface of the kernel K2 (SpGEMM with a mask) and its registration
// macro (docs/architecture.md, 10.5, 10.9, 13.3 and 15.2.4). The kernel
// files of a student include this one framework header.

#pragma once

#include <Kokkos_Core.hpp>
#include <concepts>
#include <span>
#include <string_view>

#include "sagmal/core/csr_view.hpp"
#include "sagmal/core/run_context.hpp"
#include "sagmal/core/timer.hpp"
#include "sagmal/core/types.hpp"
#include "sagmal/device/device.hpp"
#include "sagmal/kernels/internal/spgemm_driver.hpp"
#include "sagmal/kernels/internal/spgemm_part.hpp"
#include "sagmal/kernels/semiring.hpp"
#include "sagmal/registry/forms.hpp"
#include "sagmal/registry/internal/registry.hpp"

namespace sagmal::spgemm {

// The first check of a registered kernel: its name and its forms (13.3). The
// function templates are checked when the macro instantiates them.
template <class K>
concept Kernel = requires {
  { K::variant } -> std::convertible_to<std::string_view>;
  { K::forms } -> std::convertible_to<Forms>;
};

namespace detail {

// The function names of 10.5, checked with one semiring and the host space
// before the driver instantiates them (15.2.4). The function without a mask
// must also return CsrResult<double>.
template <class K>
inline constexpr bool has_seq_function = requires(CsrView<double> a, CsrView<double> b) {
  { K::template seq<PlusTimes<double>>(a, b) } -> std::same_as<CsrResult<double>>;
};

template <class K>
inline constexpr bool has_seq_masked_function =
    requires(CsrView<double> a, CsrView<double> b, CsrView<pattern_t> m, std::span<double> c) {
      K::template seq_masked<PlusTimes<double>>(a, b, m, c);
    };

template <class K>
inline constexpr bool has_kokkos_masked_function = requires(
    const Kokkos::DefaultHostExecutionSpace& exec,
    DeviceCsr<double, Kokkos::DefaultHostExecutionSpace> a,
    DeviceCsr<double, Kokkos::DefaultHostExecutionSpace> b,
    DeviceCsr<pattern_t, Kokkos::DefaultHostExecutionSpace> m,
    Kokkos::View<double*, Kokkos::DefaultHostExecutionSpace> c) {
  K::template kokkos_masked<PlusTimes<double>, Kokkos::DefaultHostExecutionSpace>(exec, a, b, m, c);
};

}  // namespace detail

// The registry entry of the kernel K. It instantiates each stated form with
// each test semiring and each backend of the build (10.9; ADR-010, point 3).
// A missing function of a stated form stops the build with one short
// message; the driver is then not instantiated, so no template trace follows.
template <class K>
[[nodiscard]] VariantEntry entry() {
  static_assert(Kernel<K>,
                "a K2 kernel needs 'static constexpr std::string_view variant' and "
                "'static constexpr sagmal::Forms forms'");
  constexpr bool seq_ok = !has_seq(K::forms) || detail::has_seq_function<K>;
  constexpr bool seq_masked_ok = !has_seq(K::forms) || detail::has_seq_masked_function<K>;
  constexpr bool kokkos_ok = !has_kokkos(K::forms) || detail::has_kokkos_masked_function<K>;
  static_assert(seq_ok,
                "the forms include seq: write template <sagmal::Semiring S> static "
                "sagmal::CsrResult<typename S::value_type> "
                "seq(sagmal::CsrView<typename S::a_type>, sagmal::CsrView<typename S::x_type>) "
                "(10.5)");
  static_assert(seq_masked_ok,
                "the forms include seq: write template <sagmal::Semiring S> static void "
                "seq_masked(sagmal::CsrView<typename S::a_type>, "
                "sagmal::CsrView<typename S::x_type>, sagmal::CsrView<sagmal::pattern_t>, "
                "std::span<typename S::value_type>) (10.5)");
  static_assert(kokkos_ok,
                "the forms include kokkos: write template <sagmal::Semiring S, class Space> "
                "static void kokkos_masked(const Space&, "
                "sagmal::DeviceCsr<typename S::a_type, Space>, "
                "sagmal::DeviceCsr<typename S::x_type, Space>, "
                "sagmal::DeviceCsr<sagmal::pattern_t, Space>, "
                "Kokkos::View<typename S::value_type*, Space>) (10.5)");
  if constexpr (seq_ok && seq_masked_ok && kokkos_ok) {
    return VariantEntry{&part_info(), K::variant, K::forms, &run_spgemm<K>};
  } else {
    return VariantEntry{&part_info(), K::variant, K::forms, nullptr};  // a static_assert failed
  }
}

}  // namespace sagmal::spgemm

#define SAGMAL_REGISTER_SPGEMM(K)                                          \
  static const ::sagmal::Registration SAGMAL_UNIQUE_NAME(sagmal_spgemm_) { \
    ::sagmal::spgemm::entry<K>()                                           \
  }
