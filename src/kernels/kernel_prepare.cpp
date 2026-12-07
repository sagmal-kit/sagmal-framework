// The preparation code that K1 and K2 share (docs/architecture.md, 13.16).

#include "sagmal/kernels/internal/kernel_prepare.hpp"

#include <cstdint>
#include <optional>

#include "sagmal/core/internal/reference_data.hpp"

namespace sagmal::kernels {

std::optional<ReferenceData> read_reference(const WorkerContext& context, const GraphSource& graph,
                                            std::uint64_t hash) {
  if (context.options.reference.has_value()) {
    return context.references.read(*context.options.reference, hash);
  }
  if (graph.kind != SourceKind::file) {
    return std::nullopt;
  }
  return context.references.read_if_exists(reference_path_for(graph.file), hash);
}

}  // namespace sagmal::kernels
