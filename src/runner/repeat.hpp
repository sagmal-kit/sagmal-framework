// The repeat line of a failed run (docs/architecture.md, 13.11).

#pragma once

#include <string>
#include <string_view>

#include "sagmal/core/internal/defaults.hpp"
#include "sagmal/core/internal/options.hpp"
#include "sagmal/registry/internal/plan.hpp"

namespace sagmal {

// "runner --part spmv --variant main --mode kokkos --backend OpenMP ...": the
// options of to_arguments for one variant, one form and one case, each path
// replaced by its display_name, without --csv, --result-dir and --timeout.
// A graph call always shows --seed. program is argv[0]; the line shows its
// file name without its folder. with_case false leaves out --case, for a
// part whose plan has one case (13.22: --case is a usage error there).
[[nodiscard]] std::string repeat_arguments(const RunOptions& options, std::string_view variant,
                                           Mode mode, const PlannedCase& the_case,
                                           std::string_view program, bool with_case = true);

}  // namespace sagmal
