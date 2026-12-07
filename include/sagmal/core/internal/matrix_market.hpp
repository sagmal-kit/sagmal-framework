// The reader of Matrix Market files (docs/decisions.md, ADR-005, point 1).

#pragma once

#include <istream>
#include <string_view>

#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "sagmal/core/types.hpp"

namespace sagmal {

// Reads the subset of Matrix Market that the framework accepts: "matrix
// coordinate", the fields pattern, integer and real, the symmetry general
// and symmetric. Throws InputError(source, line, reason).
[[nodiscard]] EntryList read_matrix_market(std::istream& in, std::string_view source,
                                           ValueCheck check);

// Reads the matrix of a small kernel case (docs/architecture.md, 13.21). It
// shares the grammar and the weight rule of 12.3, with three differences:
// rows and columns can differ (also 0); a diagonal entry stays; an entry
// that occurs two times is refused. "symmetric" needs rows equal to
// columns, and the reader adds the mirror of each entry off the diagonal.
// The result has values, so the reader also refuses the field "pattern".
// Throws InputError(source, line, reason).
[[nodiscard]] CsrMatrix<weight_t> read_matrix_market_matrix(std::istream& in,
                                                            std::string_view source);

}  // namespace sagmal
