// The inputs of one K2 call, made once before the runs (docs/architecture.md,
// 15.5.1): the cases and the plan of the mode, the matrices of each case, the
// flags of the shared inputs, the resolved Expected and q_products. The typed
// driver uses it. No Kokkos.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "sagmal/core/csr_view.hpp"
#include "sagmal/core/internal/csr_matrix.hpp"
#include "sagmal/core/internal/graph.hpp"
#include "sagmal/core/types.hpp"
#include "sagmal/kernels/internal/kernel_check.hpp"
#include "sagmal/kernels/internal/spgemm_semirings.hpp"
#include "sagmal/registry/internal/driver.hpp"
#include "sagmal/registry/internal/plan.hpp"
#include "sagmal/registry/internal/row.hpp"

namespace sagmal::spgemm {

// The master copy of one case (15.5.1). Each run makes fresh outputs from it.
struct PreparedCase {
  const TestSemiringInfo* semiring = nullptr;
  std::size_t semiring_index = 0;          // the position in test_semirings() and TestSemiringTypes
  CsrView<weight_t> a;                     // A; a matrix without values (R) has empty values
  CsrView<weight_t> b;                     // B
  std::optional<CsrView<pattern_t>> mask;  // no value: no mask
  bool b_is_a = false;                     // B has the arrays of A (15.5.3)
  bool mask_is_a = false;                  // the mask has the arrays of A
  kernels::Expected expected;              // resolved once before the runs (15.4.1)
  std::optional<offset_t> products;        // q_products (15.3.6); no value: an empty field
  std::optional<InputIdentity> input;      // a small case: the identity of its A (15.6.4)
  std::string result_input;                // the <input> of the result file name (13.23)
};

struct PreparedInput {
  InputIdentity identity;  // what the driver sends with sink.identity
  bool small_cases = false;
  std::uint64_t seed = 0;              // the seed of the rows and the inputs
  std::vector<PlannedCase> cases;      // the cases of PartInfo::cases; the runs point into it
  std::vector<PlannedRun> plan;        // the plan of the mode of the worker (15.3.5)
  std::vector<PreparedCase> prepared;  // one for each case, same order
  std::unique_ptr<Graph> graph;        // a graph call
  std::unique_ptr<CsrMatrix<pattern_t>> groups;                // R, if a planned case needs it
  std::vector<std::unique_ptr<CsrMatrix<weight_t>>> matrices;  // the small-case matrices
  std::vector<std::unique_ptr<CsrMatrix<pattern_t>>> masks;    // the small-case masks
};

// Reads the graph (kernels::graph_request) or the small cases, reads the
// reference data (kernels::read_reference), and resolves the Expected and
// q_products of each case (15.5.1). Throws InputError and IoError of the
// readers, and UsageError of the cases function.
[[nodiscard]] PreparedInput prepare_spgemm(const WorkerContext& context);

}  // namespace sagmal::spgemm
