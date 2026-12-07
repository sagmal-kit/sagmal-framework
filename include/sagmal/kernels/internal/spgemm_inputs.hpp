// The inputs of the K2 cases (docs/architecture.md, 15.3.1, 15.3.6 and
// 15.6.1): the group matrix R, the masks of the small cases, and the counts
// of the products. The worker and the tool that makes the reference data call
// the same functions. They read inputs and form no product, so they are no
// kernel (ADR-008, point 1). No Kokkos.

#pragma once

#include <cstdint>
#include <span>
#include <string_view>

#include "sagmal/core/csr_view.hpp"
#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal::spgemm {

// The size of a group of vertices: one row of R for each group of four
// vertices (11.4, k = 4; 15.3.1).
inline constexpr index_t group_size = 4;

// R for n vertices: ceil(n / 4) rows and n columns; row g has the columns
// 4g to min(4g + 3, n - 1). n = 0 gives 0 rows and row_ptr = {0}. Golden
// value: n = 10 gives row_ptr = {0, 4, 8, 10}. std::invalid_argument for
// n < 0.
[[nodiscard]] CsrMatrix<pattern_t> group_matrix(index_t n);

// The mask of a small case on the rows(A) x cols grid (15.6.1): "random" has
// the position (i, j) if hash_pair(sm, i, j) >> 63 is 1, with sm =
// derive_seed(seed, "spgemm/mask"); "zeros" no position; "ones" each
// position; "a" the pattern of A (then cols must be a.cols).
// std::invalid_argument for "none", another key, cols < 0, or "a" with
// another number of columns.
[[nodiscard]] CsrMatrix<pattern_t> spgemm_mask(std::string_view mask_key, CsrView<pattern_t> a,
                                               index_t cols, std::uint64_t seed);

// The products of A times B without a mask (11.9): the sum over the entries
// (i, l) of A of the length of row l of B. It reads only row lengths.
// std::invalid_argument if b_row_ptr does not have a.cols + 1 entries.
[[nodiscard]] offset_t unmasked_products(CsrView<pattern_t> a, std::span<const offset_t> b_row_ptr);

// The largest number of entries of a graph whose masked products the worker
// counts without reference data (the limit of TR.1; 15.3.6, DC9.1-1).
inline constexpr offset_t max_counted_entries = 10000000;

// The products of A times A with the mask A on a symmetric matrix without a
// diagonal entry: 6 times the triangles (15.3.6). A simple sequential count
// in the order of the vertex numbers: each edge goes from the lower to the
// higher vertex number, and the sorted out-lists of its two ends are merged.
// No degree order (that is the idea of the task algorithm G8; ADR-008,
// point 1). Precondition: symmetric, no diagonal entry.
[[nodiscard]] offset_t symmetric_masked_products(CsrView<pattern_t> a);

// The structure of a view that a function of the K2 checks walks row by
// row: rows >= 0, cols >= 0, and rows + 1 entries of row_ptr from 0, not
// decreasing, that end with the entries. Otherwise std::invalid_argument
// "<function>: the <what> has no valid row_ptr for its rows and entries", so
// a broken view gives an exception, not a read outside an array.
void require_csr_rows(CsrView<pattern_t> view, std::string_view what, std::string_view function);

}  // namespace sagmal::spgemm
