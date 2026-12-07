// The public K2 test variant "fixed" (docs/architecture.md, 15.6.1; DC-F2 of
// step 7): it returns the stored results of the small input one-entry and
// calculates no product (ADR-008, point 1). It knows the input by the hash of
// 12.6 of the patterns of A and B. For any other input its result fails the
// check: with a mask it writes no value, so each entry keeps the sentinel
// (K2.3); without a mask it returns an empty CsrResult (K2.1).
//
// The unit test of the driver and the program sagmal_test_runner include this
// header. Header only; the including target links Kokkos.

#pragma once

#include <Kokkos_Core.hpp>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "sagmal/core/csr_view.hpp"
#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "sagmal/core/types.hpp"
#include "sagmal/kernels/spgemm.hpp"

namespace sagmal::testing {

// The small input one-entry (tests/data/cases/spgemm/one-entry/): A is 5 x 5
// with the one entry A(1, 3) = 6, B is 5 x 5 with the one entry B(3, 2) = 7.
// Thus C = A (x) B has the one entry C(1, 2).
namespace one_entry {

inline constexpr index_t size = 5;
inline constexpr index_t row = 1;    // the row of the entry of A and of C
inline constexpr index_t inner = 3;  // the column of A and the row of B
inline constexpr index_t col = 2;    // the column of the entry of B and of C

// The stored value of C(1, 2) for each test semiring of K2 (15.2.3): 6 * 7,
// one product, and the value of B. Stored, not calculated.
template <class S>
[[nodiscard]] typename S::value_type value() {
  if constexpr (std::is_same_v<S, PlusTimes<double>>) {
    return 42.0;
  } else if constexpr (std::is_same_v<S, PlusPair<std::int64_t>>) {
    return 1;
  } else {
    static_assert(std::is_same_v<S, PlusSecond<double>>, "a test semiring of K2 (15.2.3)");
    return 7.0;
  }
}

// The hash of 12.6 of a pattern (no values).
[[nodiscard]] inline std::uint64_t pattern_hash(CsrView<pattern_t> m) {
  const CsrMatrix<pattern_t> structure(m.rows, m.cols,
                                       std::vector<offset_t>(m.row_ptr.begin(), m.row_ptr.end()),
                                       std::vector<index_t>(m.col_idx.begin(), m.col_idx.end()));
  return graph_hash(structure, {});
}

// The hash of the pattern of a 5 x 5 matrix with the one entry (i, j).
[[nodiscard]] inline std::uint64_t single_entry_hash(index_t i, index_t j) {
  std::vector<offset_t> row_ptr(static_cast<std::size_t>(size) + 1, 0);
  for (auto r = static_cast<std::size_t>(i) + 1; r < row_ptr.size(); ++r) {
    row_ptr[r] = 1;
  }
  const CsrMatrix<pattern_t> structure(size, size, std::move(row_ptr), std::vector<index_t>{j});
  return graph_hash(structure, {});
}

// True if A and B are the inputs of one-entry.
[[nodiscard]] inline bool matches(CsrView<pattern_t> a, CsrView<pattern_t> b) {
  static const std::uint64_t a_hash = single_entry_hash(row, inner);
  static const std::uint64_t b_hash = single_entry_hash(inner, col);
  return pattern_hash(a) == a_hash && pattern_hash(b) == b_hash;
}

// The stored masked result: for each entry k of M, the stored value of C at
// its position, else zero() (10.5).
template <class S>
void fill_masked(CsrView<pattern_t> m, std::span<typename S::value_type> c) {
  for (index_t i = 0; i < m.rows; ++i) {
    for (auto k = m.row_ptr[static_cast<std::size_t>(i)];
         k < m.row_ptr[static_cast<std::size_t>(i) + 1]; ++k) {
      const auto at = static_cast<std::size_t>(k);
      c[at] = (i == row && m.col_idx[at] == col) ? value<S>() : S::zero();
    }
  }
}

// A host copy of the pattern of a device matrix.
template <class V, class Space>
struct HostPattern {
  explicit HostPattern(const DeviceCsr<V, Space>& m) : rows(m.rows), cols(m.cols) {
    const auto p = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m.row_ptr);
    const auto c = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), m.col_idx);
    row_ptr.assign(p.data(), p.data() + p.extent(0));
    col_idx.assign(c.data(), c.data() + c.extent(0));
  }

  [[nodiscard]] CsrView<pattern_t> view() const {
    return CsrView<pattern_t>{rows, cols, row_ptr, col_idx};
  }

  index_t rows;
  index_t cols;
  std::vector<offset_t> row_ptr;
  std::vector<index_t> col_idx;
};

}  // namespace one_entry

struct FixedSpgemm {
  static constexpr std::string_view variant = "fixed";
  static constexpr Forms forms = seq_and_kokkos;

  template <Semiring S>
  static CsrResult<typename S::value_type> seq(CsrView<typename S::a_type> A,
                                               CsrView<typename S::x_type> B) {
    const KernelTimer timer;
    if (!one_entry::matches(pattern_view(A), pattern_view(B))) {
      return {};
    }
    std::vector<offset_t> row_ptr(static_cast<std::size_t>(one_entry::size) + 1, 1);
    row_ptr[0] = 0;
    row_ptr[1] = 0;
    return {one_entry::size, one_entry::size, std::move(row_ptr),
            std::vector<index_t>{one_entry::col},
            std::vector<typename S::value_type>{one_entry::value<S>()}};
  }

  template <Semiring S>
  static void seq_masked(CsrView<typename S::a_type> A, CsrView<typename S::x_type> B,
                         CsrView<pattern_t> M, std::span<typename S::value_type> c_values) {
    const KernelTimer timer;
    if (one_entry::matches(pattern_view(A), pattern_view(B))) {
      one_entry::fill_masked<S>(M, c_values);
    }
  }

  template <Semiring S, class Space>
  static void kokkos_masked(const Space& exec, DeviceCsr<typename S::a_type, Space> A,
                            DeviceCsr<typename S::x_type, Space> B, DeviceCsr<pattern_t, Space> M,
                            Kokkos::View<typename S::value_type*, Space> c_values) {
    const DeviceKernelTimer<Space> timer(exec);
    const one_entry::HostPattern<typename S::a_type, Space> a(A);
    const one_entry::HostPattern<typename S::x_type, Space> b(B);
    if (!one_entry::matches(a.view(), b.view())) {
      return;
    }
    const one_entry::HostPattern<pattern_t, Space> m(M);
    const auto host = Kokkos::create_mirror_view(c_values);
    one_entry::fill_masked<S>(m.view(),
                              std::span<typename S::value_type>(host.data(), host.extent(0)));
    Kokkos::deep_copy(exec, c_values, host);
    exec.fence("sagmal::testing::FixedSpgemm");
  }
};

}  // namespace sagmal::testing
