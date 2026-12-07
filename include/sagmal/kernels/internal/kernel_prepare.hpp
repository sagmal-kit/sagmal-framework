// The preparation code that the kernels K1 and K2 share
// (docs/architecture.md, 13.16 and 15.1.1). It needs WorkerContext, so it is
// in the library sagmal_kernels, not in the check library. No Kokkos.

#pragma once

#include <cstdint>
#include <optional>

#include "sagmal/core/internal/graph_source.hpp"
#include "sagmal/core/internal/reference_data.hpp"
#include "sagmal/registry/internal/driver.hpp"

namespace sagmal::kernels {

// The reference data of a graph call (11.6, 12.2, 13.16): --reference, or
// the file next to a graph file. A generated graph has one only with
// --reference. No value: no file. Throws the errors of the reader, which
// refuses data of another graph hash.
[[nodiscard]] std::optional<ReferenceData> read_reference(const WorkerContext& context,
                                                          const GraphSource& graph,
                                                          std::uint64_t hash);

}  // namespace sagmal::kernels
