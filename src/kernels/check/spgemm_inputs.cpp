// The inputs of the K2 cases (docs/architecture.md, 15.3.1, 15.3.6 and
// 15.6.1). Each function reads inputs and forms no product, so it is no
// kernel (ADR-008, point 1).

#include "sagmal/kernels/internal/spgemm_inputs.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/random.hpp"
#include "sagmal/core/internal/text.hpp"

namespace sagmal::spgemm {

namespace {

// The entries of row i of a view.
std::span<const index_t> row_of(CsrView<pattern_t> a, index_t i) {
  const auto begin = static_cast<std::size_t>(a.row_ptr[static_cast<std::size_t>(i)]);
  const auto end = static_cast<std::size_t>(a.row_ptr[static_cast<std::size_t>(i) + 1]);
  return a.col_idx.subspan(begin, end - begin);
}

// The positions of the grid rows x cols that the predicate keeps, in CSR
// order.
template <class Keep>
CsrMatrix<pattern_t> grid_mask(index_t rows, index_t cols, Keep keep) {
  std::vector<offset_t> row_ptr{0};
  row_ptr.reserve(static_cast<std::size_t>(rows) + 1);
  std::vector<index_t> col_idx;
  for (index_t i = 0; i < rows; ++i) {
    for (index_t j = 0; j < cols; ++j) {
      if (keep(i, j)) {
        col_idx.push_back(j);
      }
    }
    row_ptr.push_back(static_cast<offset_t>(col_idx.size()));
  }
  return {rows, cols, std::move(row_ptr), std::move(col_idx)};
}

}  // namespace

CsrMatrix<pattern_t> group_matrix(index_t n) {
  if (n < 0) {
    throw std::invalid_argument("group_matrix: n " + text::format_int(n) + " is negative");
  }
  // ceil(n / 4) in 64 bits: n + 3 overflows index_t near 2^31.
  const auto groups = static_cast<index_t>((std::int64_t{n} + group_size - 1) / group_size);
  std::vector<offset_t> row_ptr(static_cast<std::size_t>(groups) + 1);
  for (index_t g = 0; g <= groups; ++g) {
    row_ptr[static_cast<std::size_t>(g)] = std::min<offset_t>(offset_t{g} * group_size, n);
  }
  std::vector<index_t> col_idx(static_cast<std::size_t>(n));
  for (index_t v = 0; v < n; ++v) {
    col_idx[static_cast<std::size_t>(v)] = v;
  }
  return {groups, n, std::move(row_ptr), std::move(col_idx)};
}

CsrMatrix<pattern_t> spgemm_mask(std::string_view mask_key, CsrView<pattern_t> a, index_t cols,
                                 std::uint64_t seed) {
  if (cols < 0) {
    throw std::invalid_argument("spgemm_mask: cols " + text::format_int(cols) + " is negative");
  }
  if (a.rows < 0) {
    throw std::invalid_argument("spgemm_mask: rows " + text::format_int(a.rows) + " is negative");
  }
  if (mask_key == "zeros") {
    return grid_mask(a.rows, cols, [](index_t, index_t) { return false; });
  }
  if (mask_key == "ones") {
    return grid_mask(a.rows, cols, [](index_t, index_t) { return true; });
  }
  if (mask_key == "random") {
    const std::uint64_t sm = derive_seed(seed, stream::spgemm_mask);
    return grid_mask(a.rows, cols, [sm](index_t i, index_t j) {
      return (hash_pair(sm, static_cast<std::uint64_t>(i), static_cast<std::uint64_t>(j)) >> 63U) !=
             0;
    });
  }
  if (mask_key == "a") {
    if (cols != a.cols) {
      throw std::invalid_argument("spgemm_mask: the mask 'a' needs " + text::format_int(a.cols) +
                                  " columns, the columns of A; asked for " +
                                  text::format_int(cols));
    }
    require_csr_rows(a, "view", "spgemm_mask");
    return {a.rows, a.cols, std::vector<offset_t>(a.row_ptr.begin(), a.row_ptr.end()),
            std::vector<index_t>(a.col_idx.begin(), a.col_idx.end())};
  }
  // "none" has no mask matrix, and each other key is unknown.
  throw std::invalid_argument("spgemm_mask: no mask matrix for the mask " + text::quoted(mask_key));
}

offset_t unmasked_products(CsrView<pattern_t> a, std::span<const offset_t> b_row_ptr) {
  require_csr_rows(a, "view", "unmasked_products");
  if (b_row_ptr.size() != static_cast<std::size_t>(a.cols) + 1) {
    throw std::invalid_argument("unmasked_products: B needs " + text::format_int(a.cols) +
                                " rows, the columns of A; row_ptr has " +
                                std::to_string(b_row_ptr.size()) + " entries");
  }
  offset_t products = 0;
  for (const index_t l : a.col_idx) {
    if (l < 0 || l >= a.cols) {
      throw std::invalid_argument("unmasked_products: the column " + text::format_int(l) +
                                  " of A is outside 0 to " + text::format_int(a.cols - 1));
    }
    const auto row = static_cast<std::size_t>(l);
    products += b_row_ptr[row + 1] - b_row_ptr[row];
  }
  return products;
}

offset_t symmetric_masked_products(CsrView<pattern_t> a) {
  require_csr_rows(a, "view", "symmetric_masked_products");
  if (a.rows != a.cols) {
    throw std::invalid_argument("symmetric_masked_products: the matrix is not square");
  }
  // The out-list of a vertex: its neighbours with a higher number. The rows
  // are sorted (normal form), so it is the end of the row.
  const auto out_list = [a](index_t u) {
    const std::span<const index_t> row = row_of(a, u);
    const auto first = std::upper_bound(row.begin(), row.end(), u);
    return row.subspan(static_cast<std::size_t>(first - row.begin()));
  };
  // Each triangle u < v < w: the edge u -> v, and w in both out-lists. The
  // entries of out(u) up to v cannot be in out(v), so the merge starts after
  // v.
  offset_t triangles = 0;
  for (index_t u = 0; u < a.rows; ++u) {
    const std::span<const index_t> out_u = out_list(u);
    for (auto next = out_u.begin(); next != out_u.end(); ++next) {
      const index_t v = *next;
      if (v >= a.rows) {
        throw std::invalid_argument("symmetric_masked_products: the column " + text::format_int(v) +
                                    " is outside the matrix");
      }
      const std::span<const index_t> out_v = out_list(v);
      auto p = next + 1;
      auto q = out_v.begin();
      while (p != out_u.end() && q != out_v.end()) {
        if (*p < *q) {
          ++p;
        } else if (*q < *p) {
          ++q;
        } else {
          ++triangles;
          ++p;
          ++q;
        }
      }
    }
  }
  // Each triangle gives one product to each of its six mask entries (15.3.6).
  return 6 * triangles;
}

void require_csr_rows(CsrView<pattern_t> view, std::string_view what, std::string_view function) {
  if (view.rows < 0 || view.cols < 0 ||
      view.row_ptr.size() != static_cast<std::size_t>(view.rows) + 1 || view.row_ptr.front() != 0 ||
      view.row_ptr.back() != view.entries() ||
      !std::is_sorted(view.row_ptr.begin(), view.row_ptr.end())) {
    throw std::invalid_argument(std::string(function) + ": the " + std::string(what) +
                                " has no valid row_ptr for its rows and entries");
  }
}

}  // namespace sagmal::spgemm
