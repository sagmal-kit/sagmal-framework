#include "support/graph_properties.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "sagmal/core/csr_view.hpp"
#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal::testing {

std::vector<index_t> component_labels(CsrView<pattern_t> graph) {
  const auto n = static_cast<std::size_t>(graph.rows);
  std::vector<index_t> label(n, -1);
  std::vector<std::size_t> queue;
  for (std::size_t start = 0; start < n; ++start) {
    if (label[start] >= 0) {
      continue;
    }
    // The BFS visits the vertices of a component after `start`, so `start`
    // is the smallest vertex of its component.
    label[start] = static_cast<index_t>(start);
    queue.assign(1, start);
    for (std::size_t head = 0; head < queue.size(); ++head) {
      const std::size_t u = queue[head];
      for (auto k = static_cast<std::size_t>(graph.row_ptr[u]);
           k < static_cast<std::size_t>(graph.row_ptr[u + 1]); ++k) {
        const auto v = static_cast<std::size_t>(graph.col_idx[k]);
        if (label[v] < 0) {
          label[v] = static_cast<index_t>(start);
          queue.push_back(v);
        }
      }
    }
  }
  return label;
}

index_t count_components(const CsrMatrix<pattern_t>& graph) {
  const std::vector<index_t> label = component_labels(graph.view());
  index_t components = 0;
  for (std::size_t v = 0; v < label.size(); ++v) {
    if (label[v] == static_cast<index_t>(v)) {
      ++components;
    }
  }
  return components;
}

bool has_entry(const CsrMatrix<pattern_t>& graph, index_t i, index_t j) {
  const auto row_ptr = graph.row_ptr();
  const auto col_idx = graph.col_idx();
  const auto first = col_idx.begin() + row_ptr[static_cast<std::size_t>(i)];
  const auto last = col_idx.begin() + row_ptr[static_cast<std::size_t>(i) + 1];
  return std::binary_search(first, last, j);
}

std::int64_t count_triangles(const CsrMatrix<pattern_t>& graph) {
  const index_t n = graph.rows();
  std::int64_t triangles = 0;
  for (index_t i = 0; i < n; ++i) {
    for (index_t j = i + 1; j < n; ++j) {
      if (!has_entry(graph, i, j)) {
        continue;
      }
      for (index_t k = j + 1; k < n; ++k) {
        if (has_entry(graph, i, k) && has_entry(graph, j, k)) {
          ++triangles;
        }
      }
    }
  }
  return triangles;
}

std::vector<offset_t> degrees(const CsrMatrix<pattern_t>& graph) {
  const auto row_ptr = graph.row_ptr();
  std::vector<offset_t> result(static_cast<std::size_t>(graph.rows()));
  for (std::size_t i = 0; i < result.size(); ++i) {
    result[i] = row_ptr[i + 1] - row_ptr[i];
  }
  return result;
}

offset_t max_degree(const CsrMatrix<pattern_t>& graph) {
  const std::vector<offset_t> all = degrees(graph);
  return all.empty() ? 0 : *std::max_element(all.begin(), all.end());
}

}  // namespace sagmal::testing
