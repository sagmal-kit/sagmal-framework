// The kernel K1 (SpMV) of the student: y = A (+.*) x with an optional mask,
// over a semiring S. See the student guide for the contract of K1.
//
// The framework instantiates each function with five test semirings and each
// backend of the build. The first line of each function is the timer line.
// Do not remove it.

#pragma once

#include <span>
#include <string_view>

#include "sagmal/kernels/spmv.hpp"

struct MySpmv {
  static constexpr std::string_view variant = "main";
  static constexpr sagmal::Forms forms = sagmal::seq_and_kokkos;

  // Sequential form. For each row i with mask(i) != 0 (each row if the mask
  // is empty): y(i) = add over the entries k of row i of mul(A.value(k),
  // x(A.col_idx[k])); a row without an entry gets S::zero(). Rows with
  // mask(i) == 0 stay unchanged.
  template <sagmal::Semiring S>
  static void seq([[maybe_unused]] sagmal::CsrView<typename S::a_type> A,
                  [[maybe_unused]] std::span<const typename S::x_type> x,
                  [[maybe_unused]] std::span<typename S::value_type> y,
                  [[maybe_unused]] std::span<const sagmal::mask_t> mask) {
    const sagmal::KernelTimer timer;  // the timer line
    // the student writes the kernel here
  }

  // Kokkos form: one source for the CPU threads and the GPU. Use `exec` in
  // each parallel loop.
  template <sagmal::Semiring S, class Space>
  static void kokkos([[maybe_unused]] const Space& exec,
                     [[maybe_unused]] sagmal::DeviceCsr<typename S::a_type, Space> A,
                     [[maybe_unused]] Kokkos::View<const typename S::x_type*, Space> x,
                     [[maybe_unused]] Kokkos::View<typename S::value_type*, Space> y,
                     [[maybe_unused]] Kokkos::View<const sagmal::mask_t*, Space> mask) {
    const sagmal::DeviceKernelTimer<Space> timer(exec);  // the timer line
    // the student writes the kernel here
  }
};
