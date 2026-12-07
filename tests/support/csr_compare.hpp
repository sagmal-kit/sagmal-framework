// Comparison of CSR matrices in tests. pattern_t has no operator==
// (docs/architecture.md, 10.2), so the tests compare the arrays.

#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <span>
#include <type_traits>

#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal::testing {

template <class T>
bool same_array(std::span<const T> a, std::span<const T> b) {
  return std::equal(a.begin(), a.end(), b.begin(), b.end());
}

// Equal dimensions, row_ptr, col_idx and values.
template <class V>
::testing::AssertionResult same_csr(const CsrMatrix<V>& a, const CsrMatrix<V>& b) {
  if (a.rows() != b.rows() || a.cols() != b.cols()) {
    return ::testing::AssertionFailure() << "dimensions differ: " << a.rows() << "x" << a.cols()
                                         << " and " << b.rows() << "x" << b.cols();
  }
  if (!same_array(a.row_ptr(), b.row_ptr())) {
    return ::testing::AssertionFailure() << "row_ptr differs";
  }
  if (!same_array(a.col_idx(), b.col_idx())) {
    return ::testing::AssertionFailure() << "col_idx differs";
  }
  if constexpr (!std::is_same_v<V, pattern_t>) {
    if (!same_array(a.values(), b.values())) {
      return ::testing::AssertionFailure() << "values differ";
    }
  }
  return ::testing::AssertionSuccess();
}

// Equal structure and values of two normal forms.
inline ::testing::AssertionResult same_form(const NormalForm& a, const NormalForm& b) {
  auto result = same_csr(a.structure, b.structure);
  if (!result) {
    return result;
  }
  if (!same_array<weight_t>(a.values, b.values)) {
    return ::testing::AssertionFailure() << "values differ";
  }
  return ::testing::AssertionSuccess();
}

}  // namespace sagmal::testing
