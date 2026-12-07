// Graph properties that the tests calculate on their own: the components by
// a test-side BFS and the triangles over vertex triples (ADR-008, point 3.3).
// They are not task algorithms and are not fast.

#pragma once

#include <cstdint>
#include <vector>

#include "sagmal/core/csr_view.hpp"
#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal::testing {

// The component labels of a test-side BFS: each vertex gets the smallest
// vertex of its component. Precondition: a symmetric pattern. The test of
// the cc check compares its expected labels with them.
[[nodiscard]] std::vector<index_t> component_labels(CsrView<pattern_t> graph);
// The number of connected components. Precondition: a symmetric pattern.
[[nodiscard]] index_t count_components(const CsrMatrix<pattern_t>& graph);
// The number of triangles {i, j, k}. Precondition: a symmetric pattern. It
// costs O(n^3 log d); use it for small graphs only.
[[nodiscard]] std::int64_t count_triangles(const CsrMatrix<pattern_t>& graph);
// The number of entries of each row.
[[nodiscard]] std::vector<offset_t> degrees(const CsrMatrix<pattern_t>& graph);
// The largest degree, 0 for a graph without vertices.
[[nodiscard]] offset_t max_degree(const CsrMatrix<pattern_t>& graph);
// True if the entry (i, j) exists.
[[nodiscard]] bool has_entry(const CsrMatrix<pattern_t>& graph, index_t i, index_t j);

}  // namespace sagmal::testing
