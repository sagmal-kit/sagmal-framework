// The interface of the kernel K1 (SpMV) and its registration macro
// (docs/architecture.md, 10.4, 10.9 and 13.3). The kernel files of a student
// include this one framework header.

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
#include "sagmal/kernels/internal/spmv_driver.hpp"
#include "sagmal/kernels/internal/spmv_part.hpp"
#include "sagmal/kernels/semiring.hpp"
#include "sagmal/registry/forms.hpp"
#include "sagmal/registry/internal/registry.hpp"

namespace sagmal::spmv {

// The first check of a registered kernel: its name and its forms (13.3). The
// function templates are checked when the macro instantiates them.
template <class K>
concept Kernel = requires {
  { K::variant } -> std::convertible_to<std::string_view>;
  { K::forms } -> std::convertible_to<Forms>;
};

namespace detail {

// The function names of 10.4, checked with one semiring and the host
// space before the driver instantiates them (13.3).
template <class K>
inline constexpr bool has_seq_function =
    requires(CsrView<double> a, std::span<const double> x, std::span<double> y,
             std::span<const mask_t> mask) { K::template seq<PlusTimes<double>>(a, x, y, mask); };

template <class K>
inline constexpr bool has_kokkos_function =
    requires(const Kokkos::DefaultHostExecutionSpace& exec,
             DeviceCsr<double, Kokkos::DefaultHostExecutionSpace> a,
             Kokkos::View<const double*, Kokkos::DefaultHostExecutionSpace> x,
             Kokkos::View<double*, Kokkos::DefaultHostExecutionSpace> y,
             Kokkos::View<const mask_t*, Kokkos::DefaultHostExecutionSpace> mask) {
      K::template kokkos<PlusTimes<double>, Kokkos::DefaultHostExecutionSpace>(exec, a, x, y, mask);
    };

}  // namespace detail

// The registry entry of the kernel K. It instantiates each stated form with
// each test semiring and each backend of the build (10.9; ADR-010, point 3).
// A missing function of a stated form stops the build with one short
// message; the driver is then not instantiated, so no template trace follows.
template <class K>
[[nodiscard]] VariantEntry entry() {
  static_assert(Kernel<K>,
                "a K1 kernel needs 'static constexpr std::string_view variant' and "
                "'static constexpr sagmal::Forms forms'");
  constexpr bool seq_ok = !has_seq(K::forms) || detail::has_seq_function<K>;
  constexpr bool kokkos_ok = !has_kokkos(K::forms) || detail::has_kokkos_function<K>;
  static_assert(seq_ok,
                "the forms include seq: write template <sagmal::Semiring S> static void "
                "seq(sagmal::CsrView<typename S::a_type>, std::span<const typename S::x_type>, "
                "std::span<typename S::value_type>, std::span<const sagmal::mask_t>) (10.4)");
  static_assert(kokkos_ok,
                "the forms include kokkos: write template <sagmal::Semiring S, class Space> "
                "static void kokkos(const Space&, sagmal::DeviceCsr<typename S::a_type, Space>, "
                "Kokkos::View<const typename S::x_type*, Space>, "
                "Kokkos::View<typename S::value_type*, Space>, "
                "Kokkos::View<const sagmal::mask_t*, Space>) (10.4)");
  if constexpr (seq_ok && kokkos_ok) {
    return VariantEntry{&part_info(), K::variant, K::forms, &run_spmv<K>};
  } else {
    return VariantEntry{&part_info(), K::variant, K::forms, nullptr};  // a static_assert failed
  }
}

}  // namespace sagmal::spmv

#define SAGMAL_REGISTER_SPMV(K)                                          \
  static const ::sagmal::Registration SAGMAL_UNIQUE_NAME(sagmal_spmv_) { \
    ::sagmal::spmv::entry<K>()                                           \
  }
