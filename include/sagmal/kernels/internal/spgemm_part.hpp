// The part "spgemm": its columns and the cases of one call, with the forms
// of each case (docs/architecture.md, 13.3, 15.3.2, 15.3.5, 15.3.6 and
// 15.6.4; DC9.1-2, DC9.1-15). No Kokkos.

#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/options.hpp"
#include "sagmal/registry/internal/plan.hpp"

namespace sagmal::spgemm {

// The one PartInfo of "spgemm": a function-local static that the
// registration macro refers to (13.3). Columns: p_semiring, p_mask, p_input,
// q_products, q_result_entries, extra (15.3.6).
[[nodiscard]] const PartInfo& part_info();

// The cases of one call (PartInfo::cases): the four keys of 15.3.2 on a
// graph, or the lines of the small-case index in cases_dir / "spgemm"
// without a graph; then the cases that --case selects (13.22). Each case
// gets its forms (15.3.5): seq_only without a mask; kokkos_only with a mask
// on a graph whose suite_group is large; else seq_and_kokkos. UsageError
// for --mode seq with only masked cases on a large graph (15.3.5).
[[nodiscard]] std::vector<PlannedCase> spgemm_cases(const RunOptions& options,
                                                    const InputOpener& files,
                                                    const std::filesystem::path& cases_dir);

// The key of a case on a graph: "<p_semiring>/<p_mask>" (15.3.2).
[[nodiscard]] std::string graph_case_key(std::string_view semiring, std::string_view mask);

}  // namespace sagmal::spgemm
