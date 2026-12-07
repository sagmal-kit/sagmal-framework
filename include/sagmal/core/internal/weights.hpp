// Weights from the seed of the run (docs/decisions.md, ADR-005, point 5, and
// ADR-012, point 2).

#pragma once

#include <cstdint>
#include <vector>

#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/graph.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal {

// The weights are integers 1 .. 2^seed_weight_bits, the same range as the
// weights of a file (max_weight).
inline constexpr int seed_weight_bits = weight_bits;

// The weight of the edge {u, v} in the weight stream. Both arcs of an edge
// get the same weight.
[[nodiscard]] weight_t seed_weight(std::uint64_t weight_stream, index_t u, index_t v) noexcept;
// One weight for each entry of the matrix.
[[nodiscard]] std::vector<weight_t> seed_weights(const CsrMatrix<pattern_t>& structure,
                                                 std::uint64_t run_seed);
// The same structure with the seed weights.
[[nodiscard]] Graph with_seed_weights(const Graph& graph, std::uint64_t run_seed);

}  // namespace sagmal
