// The parts and the run plan (docs/architecture.md, 13.3). The supervisor
// and the worker compute the same plan from the options, so the supervisor
// knows each run that a worker must report. No Kokkos.

#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "sagmal/core/internal/csv.hpp"
#include "sagmal/core/internal/defaults.hpp"
#include "sagmal/core/internal/graph_reader.hpp"
#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/options.hpp"
#include "sagmal/registry/forms.hpp"

namespace sagmal {

struct PlannedCase {
  std::string key;
  std::vector<CsvField> params;  // p_ values, column order
  // Only for a small case: the graph columns of its matrix (name
  // "<input>.mtx", SourceKind::file, empty params, hash 0 = empty field). The
  // supervisor puts them into its own rows (13.7), so each row names the
  // matrix of its case.
  std::optional<GraphIdentity> input;
  // The forms that run this case (architecture 15.3.5; DC9.1-2). K1 and cc
  // keep the default; the cases of spgemm without a mask are seq_only.
  Forms forms = Forms::seq_and_kokkos;
};

struct PlannedRun {
  std::size_t index;  // 0 .. plan size - 1
  const PlannedCase* the_case;
  int repetition;  // 0 .. repetitions - 1
};

// One constant object for each part. The registration macro of an interface
// refers to it, so the parts of a program are the parts of its registered
// variants.
struct PartInfo {
  std::string_view name;                      // "spmv", "fastsv", "sv"
  std::span<const std::string_view> columns;  // part columns; "extra" is last
  bool small_cases;                           // true: a call without a graph is valid (13.22)
  // The cases of one call. Pure: it reads only the options and the small-case
  // index in cases_dir through the opener. UsageError for an unknown --case key.
  // The cases function of spgemm also reads the group of --graph (suite_group);
  // for a relative path, this reads the current folder too (15.3.5).
  std::vector<PlannedCase> (*cases)(const RunOptions&, const InputOpener&,
                                    const std::filesystem::path& cases_dir);
};

// cases x repetitions, in this order (each case, then its repetitions). Only
// the cases whose forms include `mode`: each form has its own plan, and the
// supervisor and the worker filter the same list, so the run indices agree
// (architecture 15.3.5; DC9.1-2). std::invalid_argument for repetitions < 1,
// and for a mode other than Mode::seq and Mode::kokkos.
[[nodiscard]] std::vector<PlannedRun> plan_runs(std::span<const PlannedCase> cases, int repetitions,
                                                Mode mode);

// True if the forms include the mode (Mode::seq or Mode::kokkos).
[[nodiscard]] bool forms_include(Forms forms, Mode mode) noexcept;

// True if `key` is `selector` or starts with `selector` + "/" (13.22).
[[nodiscard]] bool case_key_selects(std::string_view selector, std::string_view key) noexcept;

// The cases that --case selects, in their order; all cases without --case.
// UsageError if the selector selects no case; the message lists the first
// parts of the keys (13.22).
[[nodiscard]] std::vector<PlannedCase> select_cases(std::vector<PlannedCase> cases,
                                                    const std::optional<std::string>& selector);

}  // namespace sagmal
