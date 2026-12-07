// The inputs that the kernels K1 and K2 share (docs/architecture.md, 13.15
// and 15.3.1): the request of the graph, and the values of the column
// p_input. The worker and the tool that makes the reference data call the
// same functions. No Kokkos.

#pragma once

#include <cstdint>
#include <string_view>

#include "sagmal/core/internal/graph_reader.hpp"
#include "sagmal/core/internal/graph_source.hpp"

namespace sagmal::kernels {

// GraphRequest{source, Direction::as_stored, Weights::file_or_seed, seed}
// (13.15). K1 and K2 read the same matrix (15.3.1).
[[nodiscard]] GraphRequest graph_request(const GraphSource& source, std::uint64_t seed);

// The value of p_input: "graph" or "small" (13.7). The full-result file of a
// small case also uses "small" as its <input> (13.23).
inline constexpr std::string_view input_graph = "graph";
inline constexpr std::string_view input_small = "small";

}  // namespace sagmal::kernels
