// The worker (docs/architecture.md, 13.9; section 5; ADR-009, points 1 and
// 6): one variant in one form.

#pragma once

#include <filesystem>

#include "runner/sinks.hpp"
#include "sagmal/core/internal/build_info.hpp"
#include "sagmal/core/internal/clock.hpp"
#include "sagmal/core/internal/graph_reader.hpp"
#include "sagmal/core/internal/input.hpp"
#include "sagmal/core/internal/log.hpp"
#include "sagmal/core/internal/options.hpp"
#include "sagmal/core/internal/reference_data.hpp"
#include "sagmal/core/internal/result_files.hpp"
#include "sagmal/registry/internal/driver.hpp"
#include "sagmal/registry/internal/registry.hpp"

namespace sagmal {

class Worker {
 public:
  Worker(const Registry& registry, const GraphReader& graphs, const ReferenceDataReader& references,
         const InputOpener& files, ResultFiles& result_files, const Clock& clock, Log& log,
         WorkerSink& sink, const BuildInfo& build, std::filesystem::path cases_dir);
  // Returns the exit code: 0 after `end`, 1 after stop input, 2 for a
  // wrong use in the direct mode, 3 after stop environment. Another
  // exception leaves the function (13.9: main logs it).
  int run(const RunOptions& options);

 private:
  const Registry* registry_;
  const GraphReader* graphs_;
  const ReferenceDataReader* references_;
  const InputOpener* files_;
  ResultFiles* result_files_;
  const Clock* clock_;
  Log* log_;
  WorkerSink* sink_;
  const BuildInfo* build_;
  std::filesystem::path cases_dir_;
};

}  // namespace sagmal
