// The basic types of the framework (docs/decisions.md, ADR-002, and
// docs/architecture.md, 10.2). Student code uses them.

#pragma once

#include <cstdint>

namespace sagmal {

// Vertex numbers, and the row and column indices of a matrix.
using index_t = std::int32_t;
// Row offsets, numbers of entries and other large counts.
using offset_t = std::int64_t;
// Weights and all real results.
using weight_t = double;
// One flag of a mask of K1.
using mask_t = std::uint8_t;
// The value type of a matrix without values.
struct pattern_t {};

}  // namespace sagmal
