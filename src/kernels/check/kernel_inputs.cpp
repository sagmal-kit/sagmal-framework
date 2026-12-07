// The inputs that K1 and K2 share (docs/architecture.md, 13.15 and 15.3.1).

#include "sagmal/kernels/internal/kernel_inputs.hpp"

#include <cstdint>

namespace sagmal::kernels {

GraphRequest graph_request(const GraphSource& source, std::uint64_t seed) {
  return GraphRequest{source, Direction::as_stored, Weights::file_or_seed, seed};
}

}  // namespace sagmal::kernels
