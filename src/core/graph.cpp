#include "sagmal/core/internal/graph.hpp"

#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sagmal/core/csr_view.hpp"
#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "sagmal/core/internal/text.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal {

namespace {

// The invariants of a graph beyond the CSR rules: square, no diagonal entry,
// no weight or one weight > 0 for each entry.
void check_graph(const CsrMatrix<pattern_t>& structure, std::span<const weight_t> weights) {
  if (structure.rows() != structure.cols()) {
    throw std::invalid_argument("a graph must be square: " + std::to_string(structure.rows()) +
                                " rows, " + std::to_string(structure.cols()) + " columns");
  }
  const auto row_ptr = structure.row_ptr();
  const auto col_idx = structure.col_idx();
  for (std::size_t i = 0; i + 1 < row_ptr.size(); ++i) {
    for (auto k = static_cast<std::size_t>(row_ptr[i]);
         k < static_cast<std::size_t>(row_ptr[i + 1]); ++k) {
      if (static_cast<std::size_t>(col_idx[k]) == i) {
        throw std::invalid_argument("row " + std::to_string(i) + " has the self-loop (" +
                                    std::to_string(i) + ", " + std::to_string(i) + ")");
      }
    }
  }
  if (!weights.empty() && weights.size() != col_idx.size()) {
    throw std::invalid_argument(
        "a graph with weights needs one weight for each entry: " + std::to_string(col_idx.size()) +
        " entries, " + std::to_string(weights.size()) + " weights");
  }
  for (std::size_t k = 0; k < weights.size(); ++k) {
    if (!std::isfinite(weights[k])) {
      throw std::invalid_argument("weight " + std::to_string(k) + " is not a finite number");
    }
    if (weights[k] <= 0.0) {
      throw std::invalid_argument("weight " + text::format_real(weights[k]) +
                                  " is not larger than zero");
    }
  }
}

}  // namespace

Graph::Graph() = default;

Graph::Graph(CsrMatrix<pattern_t> structure, std::vector<weight_t> weights)
    : structure_(std::move(structure)), weights_(std::move(weights)) {
  check_graph(structure_, weights_);
  symmetric_ = is_symmetric(structure_, weights_);
}

Graph::Graph(CsrMatrix<pattern_t> structure, std::vector<weight_t> weights, KnownSymmetry known)
    : structure_(std::move(structure)), weights_(std::move(weights)), symmetric_(known.symmetric) {
  check_graph(structure_, weights_);
#ifndef NDEBUG
  if (symmetric_ != is_symmetric(structure_, weights_)) {
    throw std::logic_error("Graph: the given symmetry value is wrong");
  }
#endif
}

index_t Graph::vertices() const noexcept { return structure_.rows(); }

offset_t Graph::entries() const noexcept { return structure_.entries(); }

bool Graph::symmetric() const noexcept { return symmetric_; }

bool Graph::has_weights() const noexcept { return !weights_.empty(); }

const CsrMatrix<pattern_t>& Graph::structure() const noexcept { return structure_; }

std::span<const weight_t> Graph::weights() const noexcept { return weights_; }

CsrView<pattern_t> Graph::pattern() const noexcept { return structure_.view(); }

CsrView<weight_t> Graph::weighted() const {
  if (weights_.empty()) {
    throw std::logic_error("Graph::weighted: the graph has no weights");
  }
  return CsrView<weight_t>{structure_.rows(), structure_.cols(), structure_.row_ptr(),
                           structure_.col_idx(), weights_};
}

}  // namespace sagmal
