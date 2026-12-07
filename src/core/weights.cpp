// Weights from the seed of the run (docs/architecture.md, 12.6).

#include "sagmal/core/internal/weights.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/graph.hpp"
#include "sagmal/core/internal/hash.hpp"
#include "sagmal/core/internal/random.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal {

weight_t seed_weight(std::uint64_t weight_stream, index_t u, index_t v) noexcept {
  const auto low = static_cast<std::uint64_t>(std::min(u, v));
  const auto high = static_cast<std::uint64_t>(std::max(u, v));
  const std::uint64_t bits = hash_pair(weight_stream, low, high) >> (64 - seed_weight_bits);
  return static_cast<weight_t>(1 + bits);
}

std::vector<weight_t> seed_weights(const CsrMatrix<pattern_t>& structure, std::uint64_t run_seed) {
  const std::uint64_t stream_seed = derive_seed(run_seed, stream::weights);
  const auto row_ptr = structure.row_ptr();
  const auto col_idx = structure.col_idx();
  std::vector<weight_t> weights(col_idx.size());
  for (index_t row = 0; row < structure.rows(); ++row) {
    const auto first = static_cast<std::size_t>(row_ptr[static_cast<std::size_t>(row)]);
    const auto last = static_cast<std::size_t>(row_ptr[static_cast<std::size_t>(row) + 1]);
    for (std::size_t k = first; k < last; ++k) {
      weights[k] = seed_weight(stream_seed, row, col_idx[k]);
    }
  }
  return weights;
}

Graph with_seed_weights(const Graph& graph, std::uint64_t run_seed) {
  return {graph.structure(), seed_weights(graph.structure(), run_seed)};
}

}  // namespace sagmal
