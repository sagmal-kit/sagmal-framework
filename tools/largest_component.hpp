// The largest connected component of an undirected graph, for the converter
// of the graph suite (docs/plan.md, step 8, DC8-5; ADR-012, point 2).

#pragma once

#include "sagmal/core/internal/normal_form.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal::tools {

struct ComponentResult {
  NormalForm form;               // the largest component; the vertices keep their order
  index_t components = 0;        // components of the input; 0 for a graph without vertices
  index_t removed_vertices = 0;  // vertices outside the largest component
  offset_t removed_entries = 0;  // stored entries outside the largest component
};

// Keeps the largest connected component and gives its vertices the numbers
// 0, 1, ... in their old order. If two components have the same size, the
// component with the smallest vertex stays. A plain sequential breadth-first
// search finds the components. std::invalid_argument if the matrix is not
// square or not symmetric.
[[nodiscard]] ComponentResult keep_largest_component(const NormalForm& form);

}  // namespace sagmal::tools
