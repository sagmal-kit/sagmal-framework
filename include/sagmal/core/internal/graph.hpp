// A graph in normal form (docs/decisions.md, ADR-002, point 6).

#pragma once

#include <span>
#include <vector>

#include "sagmal/core/csr_view.hpp"
#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal {

// The value of symmetric() when the caller already knows it.
struct KnownSymmetry {
  bool symmetric = false;
};

// A graph in normal form. It does not change after construction.
class Graph {
 public:
  // 0 vertices. This is a valid graph.
  Graph();
  // std::invalid_argument: the matrix is not square, it has a diagonal
  // entry, the weight count is not 0 and not entries(), or a weight is not
  // finite or not larger than 0. Calculates symmetric().
  Graph(CsrMatrix<pattern_t> structure, std::vector<weight_t> weights);
  // The same checks, but symmetric() is the given value. The graph reader
  // uses it, so that a load checks the symmetry only once. A debug build
  // (no NDEBUG) calculates the value again and throws std::logic_error if
  // it differs.
  Graph(CsrMatrix<pattern_t> structure, std::vector<weight_t> weights, KnownSymmetry known);

  [[nodiscard]] index_t vertices() const noexcept;
  [[nodiscard]] offset_t entries() const noexcept;
  [[nodiscard]] bool symmetric() const noexcept;
  [[nodiscard]] bool has_weights() const noexcept;
  [[nodiscard]] const CsrMatrix<pattern_t>& structure() const noexcept;
  [[nodiscard]] std::span<const weight_t> weights() const noexcept;
  [[nodiscard]] CsrView<pattern_t> pattern() const noexcept;
  // std::logic_error if the graph has no weights.
  [[nodiscard]] CsrView<weight_t> weighted() const;

 private:
  CsrMatrix<pattern_t> structure_;
  std::vector<weight_t> weights_;
  bool symmetric_ = true;
};

}  // namespace sagmal
