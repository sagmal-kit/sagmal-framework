// The normal form of a graph and the graph hash (docs/decisions.md, ADR-002,
// point 6, and ADR-005, point 4).

#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal {

// The weights of a graph file and the weights from the seed are integers
// from 1 to max_weight (docs/decisions.md, ADR-005, point 5). Then the sums
// of the kernels are exact, and the results are deterministic.
inline constexpr int weight_bits = 10;
inline constexpr std::int64_t max_weight = std::int64_t{1} << weight_bits;

// The check of the values of an input. finite: a part without weights
// removes the values, so each finite value is accepted. weight: a part that
// keeps the weights needs integers from 1 to max_weight.
enum class ValueCheck : std::uint8_t { finite, weight };

// The message for a value that is not an integer from 1 to max_weight, for
// example "weight 2.5 is not an integer from 1 to 1024". Empty for a valid
// weight.
[[nodiscard]] std::string weight_error(double value);

// The 0-based entries of a square matrix, after the reader checked the
// ranges.
struct EntryList {
  index_t vertices = 0;
  bool lower_triangle = false;  // true for a Matrix Market file with symmetry "symmetric"
  std::vector<index_t> rows;
  std::vector<index_t> cols;
  std::vector<weight_t> values;  // empty: no values; else one finite value for each entry
};

// The base form: square, sorted, no duplicates, no self-loops. It is the
// input of graph_hash.
struct NormalForm {
  CsrMatrix<pattern_t> structure;
  std::vector<weight_t> values;  // empty, or one finite value for each entry (any sign)
};

// The corrections of a conversion. Counts in arcs (stored entries).
struct Corrections {
  offset_t self_loops = 0;  // diagonal entries removed
  offset_t merged = 0;      // entries removed by the merge of multiple arcs
  offset_t added = 0;       // reverse arcs added by make_undirected
  offset_t unequal = 0;     // edges {u, v} whose two arcs had different values
  friend bool operator==(const Corrections& lhs, const Corrections& rhs) = default;
};

struct NormalizeResult {
  NormalForm form;
  Corrections corrections;
};

// Removes self-loops, mirrors a lower triangle, sorts, and merges multiple
// arcs with the largest value. std::invalid_argument if the list breaks a
// precondition: vertices < 0, rows and cols of different sizes, a values
// size that is not 0 and not the entry count, an index outside
// [0, vertices), a value that is not finite, or an entry with i < j in a
// lower triangle.
[[nodiscard]] NormalizeResult normalize(EntryList list);

// Adds each missing reverse arc. Two arcs of one edge with different values
// both get the larger value. A symmetric input does not change.
[[nodiscard]] NormalizeResult make_undirected(const NormalForm& form);

// True if the matrix is square and each entry (i, j) has the entry (j, i)
// with an equal value. std::invalid_argument if the values size is not 0
// and not the entry count.
[[nodiscard]] bool is_symmetric(const CsrMatrix<pattern_t>& structure,
                                std::span<const weight_t> values);

// The 64-bit hash of a matrix and its values. It is defined on values, not
// on memory bytes, so it is the same on each computer.
[[nodiscard]] std::uint64_t graph_hash(const CsrMatrix<pattern_t>& structure,
                                       std::span<const weight_t> values) noexcept;

// The graph hash of a matrix with its values (12.6). The rows of a small
// kernel case name their matrix with it (13.22; architecture 15.6.4).
[[nodiscard]] std::uint64_t matrix_hash(const CsrMatrix<weight_t>& matrix);

}  // namespace sagmal
