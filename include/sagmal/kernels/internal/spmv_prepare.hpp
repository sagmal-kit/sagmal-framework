// The inputs of one K1 call, made once before the runs (docs/architecture.md,
// 13.4, 13.9, 13.15, 13.18 and 13.22): the cases of the plan, the matrix of
// each case, x, the mask and the resolved Expected. The typed driver uses it.
// No Kokkos.

#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "sagmal/core/csr_view.hpp"
#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/graph.hpp"
#include "sagmal/core/internal/normal_form.hpp"
#include "sagmal/core/types.hpp"
#include "sagmal/kernels/internal/spmv_check.hpp"
#include "sagmal/kernels/internal/test_semirings.hpp"
#include "sagmal/registry/internal/driver.hpp"
#include "sagmal/registry/internal/plan.hpp"
#include "sagmal/registry/internal/row.hpp"

namespace sagmal::spmv {

// The master copy of one case. Each run makes fresh inputs from it (13.4).
struct PreparedCase {
  const TestSemiringInfo* semiring = nullptr;
  std::size_t semiring_index = 0;    // the position in test_semirings()
  CsrView<weight_t> matrix;          // a view of PreparedInput::graph or ::matrices
  std::span<const std::uint64_t> x;  // x_kind_of(*semiring) words for each column
  std::span<const mask_t> mask;      // empty: no mask
  Expected expected;
  std::optional<InputIdentity> input;  // a small case: the identity of its matrix (13.22)
  std::string result_input;            // the <input> of the result file name (13.23)
};

struct PreparedInput {
  InputIdentity identity;  // what the driver sends with sink.identity
  bool small_cases = false;
  std::uint64_t seed = 0;              // the seed of the rows and the inputs
  std::vector<PlannedCase> cases;      // the plan cases; the runs point into this vector
  std::vector<PreparedCase> prepared;  // one for each case, same order
  std::unique_ptr<Graph> graph;        // a graph call
  std::vector<std::unique_ptr<CsrMatrix<weight_t>>> matrices;  // the small-case matrices
  // The words of x and the masks that the cases view. A graph call keeps one
  // x for each semiring and one mask for each mask key (13.15), not one for
  // each case. A deque keeps its elements in place when it grows or moves.
  std::deque<std::vector<std::uint64_t>> x_words;
  std::deque<std::vector<mask_t>> masks;
};

// Reads the graph (spmv_graph_request) or the small cases, reads the
// reference data and resolves the Expected of each case (13.9, step 2;
// 13.18). Throws InputError and IoError of the readers; UsageError of the
// cases function.
[[nodiscard]] PreparedInput prepare_spmv(const WorkerContext& context);

// The 64-bit hash of 12.6 of a matrix with its values (13.22): the core
// function, next to graph_hash (architecture 15.1.3, DC9.1-8).
using ::sagmal::matrix_hash;

}  // namespace sagmal::spmv
