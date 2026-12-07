// The largest connected component of an undirected graph (docs/plan.md,
// step 8, DC8-5).

#include "largest_component.hpp"

#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal::tools {

namespace {

constexpr index_t no_component = -1;

std::size_t at(index_t i) { return static_cast<std::size_t>(i); }
std::size_t at(offset_t k) { return static_cast<std::size_t>(k); }

// The component of each vertex, the number of components and the largest
// component.
struct Labels {
  std::vector<index_t> component;
  index_t count = 0;
  index_t best = no_component;
  index_t best_size = 0;
};

// One breadth-first search from each vertex that has no component yet. The
// start vertex is the smallest vertex of its component, so a later
// component of the same size does not win.
Labels label_components(std::span<const offset_t> row_ptr, std::span<const index_t> col_idx,
                        index_t n) {
  Labels labels;
  labels.component.assign(at(n), no_component);
  std::vector<index_t> queue;
  queue.reserve(at(n));
  for (index_t start = 0; start < n; ++start) {
    if (labels.component[at(start)] != no_component) {
      continue;
    }
    const index_t id = labels.count++;
    queue.clear();
    queue.push_back(start);
    labels.component[at(start)] = id;
    for (std::size_t head = 0; head < queue.size(); ++head) {
      const index_t v = queue[head];
      for (offset_t k = row_ptr[at(v)]; k < row_ptr[at(v) + 1]; ++k) {
        const index_t w = col_idx[at(k)];
        if (labels.component[at(w)] == no_component) {
          labels.component[at(w)] = id;
          queue.push_back(w);
        }
      }
    }
    const auto size = static_cast<index_t>(queue.size());
    if (size > labels.best_size) {
      labels.best = id;
      labels.best_size = size;
    }
  }
  return labels;
}

// The rows of the largest component. The new numbers keep the old order, so
// each row stays sorted.
NormalForm extract(const NormalForm& form, const Labels& labels) {
  const std::span<const offset_t> row_ptr = form.structure.row_ptr();
  const std::span<const index_t> col_idx = form.structure.col_idx();
  const index_t n = form.structure.rows();
  std::vector<index_t> new_id(at(n), no_component);
  index_t next = 0;
  for (index_t v = 0; v < n; ++v) {
    if (labels.component[at(v)] == labels.best) {
      new_id[at(v)] = next++;
    }
  }
  const bool has_values = !form.values.empty();
  std::vector<offset_t> new_row_ptr;
  new_row_ptr.reserve(at(labels.best_size) + 1);
  new_row_ptr.push_back(0);
  std::vector<index_t> new_col_idx;
  std::vector<weight_t> new_values;
  for (index_t v = 0; v < n; ++v) {
    if (labels.component[at(v)] != labels.best) {
      continue;
    }
    for (offset_t k = row_ptr[at(v)]; k < row_ptr[at(v) + 1]; ++k) {
      new_col_idx.push_back(new_id[at(col_idx[at(k)])]);
      if (has_values) {
        new_values.push_back(form.values[at(k)]);
      }
    }
    new_row_ptr.push_back(static_cast<offset_t>(new_col_idx.size()));
  }
  NormalForm out;
  out.structure = CsrMatrix<pattern_t>(labels.best_size, labels.best_size, std::move(new_row_ptr),
                                       std::move(new_col_idx));
  out.values = std::move(new_values);
  return out;
}

}  // namespace

ComponentResult keep_largest_component(const NormalForm& form) {
  const CsrMatrix<pattern_t>& a = form.structure;
  if (a.rows() != a.cols()) {
    throw std::invalid_argument("keep_largest_component: the matrix is not square");
  }
  if (!is_symmetric(a, form.values)) {
    throw std::invalid_argument("keep_largest_component: the graph is not symmetric");
  }
  ComponentResult result;
  if (a.rows() == 0) {
    result.form = form;
    return result;
  }
  const Labels labels = label_components(a.row_ptr(), a.col_idx(), a.rows());
  result.form = extract(form, labels);
  result.components = labels.count;
  result.removed_vertices = a.rows() - labels.best_size;
  result.removed_entries = a.entries() - result.form.structure.entries();
  return result;
}

}  // namespace sagmal::tools
