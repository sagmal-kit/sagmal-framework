// The failed cases, the summary and the exit code of a call of the runner
// (docs/architecture.md, 13.10). The supervisor and the direct mode of the
// worker (13.6) use it.

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

#include "sagmal/core/internal/defaults.hpp"
#include "sagmal/core/internal/log.hpp"
#include "sagmal/core/internal/options.hpp"
#include "sagmal/core/internal/verdict.hpp"
#include "sagmal/registry/internal/plan.hpp"

namespace sagmal {

// One run as the summary sees it.
struct RowVerdict {
  std::string_view variant;
  Mode mode;        // seq or kokkos
  Backend backend;  // a real backend; ignored for seq
  const PlannedCase* the_case;
  Status status;
  Failure failure;
  std::string_view message;
};

class RunSummary {
 public:
  // options: the options of the call (the repeat line takes them, 13.11);
  // program: argv[0]; with_case: the repeat line shows --case (false for a
  // part whose plan has one case).
  RunSummary(Log& log, RunOptions options, std::string program, bool with_case = true);

  // Counts the row. For the first failed run of each (variant, form, case),
  // it prints "[FAIL] <part> <variant> <mode>[ <backend>] <case>: <message>"
  // and the repeat line, at most limits::max_failed_cases_shown pairs, then
  // once "[INFO] more failed cases are in the CSV rows" (13.10, DC 18).
  void add(const RowVerdict& row);

  // Keeps the error lines of the failed cases and the skip warnings in the
  // log, then prints the summary block with "Runs:" and "Duration:".
  void print(std::ostream& out, std::chrono::nanoseconds duration);

  [[nodiscard]] const RunTotals& totals() const noexcept;

 private:
  struct Group {  // one (variant, form, case, message)
    std::string label;
    std::string message;
    std::int64_t repetitions = 0;
  };

  Log* log_;
  RunOptions options_;
  std::string program_;
  bool with_case_;
  RunTotals totals_;
  std::vector<std::string> shown_cases_;  // (variant, form, case) with a printed [FAIL]
  std::size_t shown_pairs_ = 0;
  bool more_printed_ = false;
  std::vector<Group> groups_;                                // in the order of the first failed run
  std::vector<std::pair<std::string, std::int64_t>> skips_;  // reason, count
};

// "<part> <variant> <mode>[ <backend>] <case>" (13.10).
[[nodiscard]] std::string case_label(std::string_view part, std::string_view variant, Mode mode,
                                     Backend backend, std::string_view key);

}  // namespace sagmal
