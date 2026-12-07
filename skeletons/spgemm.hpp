// The kernel K2 (SpGEMM) of the student: C = A (x) B over a semiring S,
// without a mask or with the mask M. See the student guide for the contract
// of K2.
//
// Without a mask, the kernel builds C and returns it as a CsrResult: rows =
// the rows of A, cols = the columns of B, and the three arrays row_ptr,
// col_idx and values. An entry of C exists only where one product or more
// goes. The columns of a row can be in any order, but no column comes two
// times. With the mask M, the result has the pattern of M: c_values(k) is
// the value of C at the position of entry k of M, and S::zero() if no
// product goes there. The framework allocates c_values. The inputs A, B and
// M can share their arrays; a kernel never writes them. The Kokkos form
// makes the column order of B itself, inside the kernel.
//
// On a graph, the masked cases calculate A (x) A with the mask A; the cases
// without a mask calculate R (x) A, with one row of R for each group of four
// vertices. On a graph of the group large, the sequential form runs only the
// cases without a mask.
//
// The framework instantiates each function with three test semirings and
// each backend of the build. The first line of each function is the timer
// line. Do not remove it.

#pragma once

#include <span>
#include <string_view>

#include "sagmal/kernels/spgemm.hpp"

struct MySpgemm {
  static constexpr std::string_view variant = "main";
  static constexpr sagmal::Forms forms = sagmal::seq_and_kokkos;

  // Sequential form without a mask: C(i, j) = add over the inner indices l
  // with A(i, l) and B(l, j) of mul(A(i, l), B(l, j)).
  template <sagmal::Semiring S>
  static sagmal::CsrResult<typename S::value_type> seq(
      [[maybe_unused]] sagmal::CsrView<typename S::a_type> A,
      [[maybe_unused]] sagmal::CsrView<typename S::x_type> B) {
    const sagmal::KernelTimer timer;  // the timer line
    // the student writes the kernel here
    return {};
  }

  // Sequential form with the mask M: c_values(k) for each entry k of M.
  template <sagmal::Semiring S>
  static void seq_masked([[maybe_unused]] sagmal::CsrView<typename S::a_type> A,
                         [[maybe_unused]] sagmal::CsrView<typename S::x_type> B,
                         [[maybe_unused]] sagmal::CsrView<sagmal::pattern_t> M,
                         [[maybe_unused]] std::span<typename S::value_type> c_values) {
    const sagmal::KernelTimer timer;  // the timer line
    // the student writes the kernel here
  }

  // Kokkos form with the mask M: one source for the CPU threads and the GPU.
  // Use `exec` in each parallel loop.
  template <sagmal::Semiring S, class Space>
  static void kokkos_masked(
      [[maybe_unused]] const Space& exec,
      [[maybe_unused]] sagmal::DeviceCsr<typename S::a_type, Space> A,
      [[maybe_unused]] sagmal::DeviceCsr<typename S::x_type, Space> B,
      [[maybe_unused]] sagmal::DeviceCsr<sagmal::pattern_t, Space> M,
      [[maybe_unused]] Kokkos::View<typename S::value_type*, Space> c_values) {
    const sagmal::DeviceKernelTimer<Space> timer(exec);  // the timer line
    // the student writes the kernel here
  }
};
