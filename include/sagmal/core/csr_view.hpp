// The host view of a CSR matrix (docs/architecture.md, 10.2) and the result
// that a K2 kernel builds (10.5, 15.2.2). Student code uses them.

#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "sagmal/core/types.hpp"

namespace sagmal {

// A host view of a CSR matrix. It does not own the arrays.
template <class V>
struct CsrView {
  index_t rows = 0;
  index_t cols = 0;
  std::span<const offset_t> row_ptr;  // rows + 1 entries
  std::span<const index_t> col_idx;
  std::span<const V> values;

  [[nodiscard]] offset_t entries() const noexcept { return static_cast<offset_t>(col_idx.size()); }
  // Precondition: 0 <= k < entries(). No check, because kernels call it in
  // the inner loop.
  [[nodiscard]] const V& value(offset_t k) const noexcept {
    return values[static_cast<std::size_t>(k)];
  }
};

// The view of a matrix without values. It has no array `values`.
template <>
struct CsrView<pattern_t> {
  index_t rows = 0;
  index_t cols = 0;
  std::span<const offset_t> row_ptr;  // rows + 1 entries
  std::span<const index_t> col_idx;

  [[nodiscard]] offset_t entries() const noexcept { return static_cast<offset_t>(col_idx.size()); }
  // NOLINTNEXTLINE(readability-convert-member-functions-to-static): same call form as CsrView<V>
  [[nodiscard]] pattern_t value(offset_t /*k*/) const noexcept { return {}; }
};

// A CSR result that the kernel builds on the host (10.5; ADR-002, point 7;
// architecture 15.2.2). A plain aggregate without member functions: a kernel
// returns {rows, cols, std::move(rp), std::move(ci), std::move(v)}. A default
// CsrResult has an empty row_ptr, so the check K2.1 refuses it.
template <class V>
struct CsrResult {
  index_t rows = 0;               // the rows of A
  index_t cols = 0;               // the columns of B
  std::vector<offset_t> row_ptr;  // rows + 1 entries, from 0
  std::vector<index_t> col_idx;   // the columns of a row in any order, no column two times
  std::vector<V> values;          // one value for each entry
};

// The view of a matrix without its values (15.2.2). It copies no data: a
// kernel with a semiring that reads no matrix value gets the pattern of a
// weighted matrix this way.
template <class V>
[[nodiscard]] CsrView<pattern_t> pattern_view(const CsrView<V>& m) noexcept {
  return CsrView<pattern_t>{m.rows, m.cols, m.row_ptr, m.col_idx};
}

}  // namespace sagmal
