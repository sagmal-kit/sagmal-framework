// The supervisor (docs/architecture.md, 13.8; ADR-009, points 1 to 5;
// section 5). It starts one worker for each variant and form, writes the
// rows and prints the summary.

#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

#include "runner/process.hpp"
#include "runner/sinks.hpp"
#include "sagmal/core/internal/build_info.hpp"
#include "sagmal/core/internal/clock.hpp"
#include "sagmal/core/internal/csv.hpp"
#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/log.hpp"
#include "sagmal/core/internal/options.hpp"
#include "sagmal/registry/internal/registry.hpp"

namespace sagmal {

class Supervisor {
 public:
  // err: the stream of the summary (stderr in the program).
  Supervisor(const Registry& registry, ProcessLauncher& launcher, ResultWriterFactory& writers,
             const InputOpener& files, const Clock& clock, Log& log, const BuildInfo& build,
             std::filesystem::path cases_dir, std::ostream& err);
  // Returns the exit code: 0, 1, 2 (UsageError) or 3 (13.8, 13.10). A
  // UsageError prints one [FAIL] line and no summary.
  int run(const RunOptions& options, std::string_view program);

 private:
  int run_checked(const RunOptions& given, std::string_view program);

  const Registry* registry_;
  ProcessLauncher* launcher_;
  ResultWriterFactory* writers_;
  const InputOpener* files_;
  const Clock* clock_;
  Log* log_;
  const BuildInfo* build_;
  std::filesystem::path cases_dir_;
  std::ostream* err_;
};

}  // namespace sagmal
