// The part "spmv": its columns and the cases of one call
// (docs/architecture.md, 13.3, 13.7, 13.16 and 13.22). No Kokkos.

#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/options.hpp"
#include "sagmal/kernels/internal/kernel_inputs.hpp"
#include "sagmal/registry/internal/plan.hpp"

namespace sagmal::spmv {

// The one PartInfo of "spmv": a function-local static that the registration
// macro refers to (13.3).
[[nodiscard]] const PartInfo& part_info();

// The cases of one call (PartInfo::cases): the 10 keys of 13.16 on a graph,
// or the lines of the small-case index in cases_dir / "spmv" without a graph
// (13.21); then the cases that --case selects (13.22).
[[nodiscard]] std::vector<PlannedCase> spmv_cases(const RunOptions& options,
                                                  const InputOpener& files,
                                                  const std::filesystem::path& cases_dir);

// The key of a case on a graph: "<p_semiring>/<p_mask>" (13.16).
[[nodiscard]] std::string graph_case_key(std::string_view semiring, std::string_view mask);

// The value of p_input: "graph" or "small" (13.7). Shared with K2
// (kernel_inputs.hpp; architecture 15.1.3, DC9.1-8).
using kernels::input_graph;
using kernels::input_small;

}  // namespace sagmal::spmv
